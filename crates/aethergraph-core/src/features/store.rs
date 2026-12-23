//! Memory-mapped feature store for billion-scale GNN training.
//!
//! Stores node features (embeddings) in a contiguous memory-mapped array for
//! zero-copy, TB-scale feature access.
//!
//! # File Format
//! ```text
//! [8 bytes] Magic: "AETHFEAT"
//! [8 bytes] num_nodes (u64 little-endian)
//! [8 bytes] feature_dim (u64 little-endian)
//! [8 bytes] data_offset (u64 little-endian, > 32; written files use 512)
//! [N bytes] Raw f32 feature data (num_nodes * feature_dim * 4)
//! ```
//!
//! # Design
//! - Single mmap'd file (not millions of tiny files)
//! - Zero-copy access via bytemuck slice casting
//! - Extensible header with explicit payload offset
//! - Batch-optimized: vectorized loads for sampled nodes
//!
//! # Performance
//! - 1B nodes × 768 dims × 4 bytes = 3TB → handled via mmap
//! - Random access: ~100ns (L3 cache) to ~10μs (NVMe)
//! - Batch of 1000 nodes: ~1-10ms depending on cache hits

use super::header::{
    FeatureHeader, HEADER_PREFIX_LEN, RowDecoder, encode_feature_header, parse_feature_header_bytes,
};
use super::rows::RowIds;
use crate::FeatureDtype;
use crate::graph::NodeId;
use anyhow::{Context, Result};
use half::f16;
use memmap2::{Mmap, MmapOptions};
use std::convert::Infallible;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::mem::MaybeUninit;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tracing::{debug, trace};

/// Feature data builder for incremental construction.
///
/// Use this to build features node-by-node, then save to disk.
#[derive(Debug, Clone)]
pub struct FeatureData {
    /// Number of nodes
    pub num_nodes: u64,

    /// Feature dimension per node
    pub feature_dim: u64,

    /// Flat feature array: [node0_f0, node0_f1, ..., node1_f0, ...]
    /// Row-major layout for cache-friendly access
    pub features: Vec<f32>,
}

impl FeatureData {
    /// Create new feature data with zeros.
    ///
    /// Panics if `num_nodes * feature_dim` overflows `usize` (this constructor
    /// has no error channel; the overflow would otherwise wrap silently).
    pub fn new(num_nodes: usize, feature_dim: usize) -> Self {
        let len = num_nodes
            .checked_mul(feature_dim)
            .expect("num_nodes * feature_dim overflows usize");
        Self {
            num_nodes: num_nodes as u64,
            feature_dim: feature_dim as u64,
            features: vec![0.0; len],
        }
    }

    /// Create from existing features
    pub fn from_features(features: Vec<f32>, num_nodes: usize, feature_dim: usize) -> Result<Self> {
        let expected = num_nodes
            .checked_mul(feature_dim)
            .ok_or_else(|| anyhow::anyhow!("num_nodes * feature_dim overflows usize"))?;
        anyhow::ensure!(
            features.len() == expected,
            "feature array size mismatch: expected {}, got {}",
            expected,
            features.len()
        );

        Ok(Self {
            num_nodes: num_nodes as u64,
            feature_dim: feature_dim as u64,
            features,
        })
    }

    /// Get features for a node
    #[inline(always)]
    pub fn get(&self, node: NodeId) -> Option<&[f32]> {
        let node_idx = node as usize;
        if node_idx >= self.num_nodes as usize {
            return None;
        }

        let feature_dim = self.feature_dim as usize;
        let start = node_idx * feature_dim;
        let end = start + feature_dim;

        Some(&self.features[start..end])
    }

    /// Get mutable features for a node
    #[inline(always)]
    pub fn get_mut(&mut self, node: NodeId) -> Option<&mut [f32]> {
        let node_idx = node as usize;
        if node_idx >= self.num_nodes as usize {
            return None;
        }

        let feature_dim = self.feature_dim as usize;
        let start = node_idx * feature_dim;
        let end = start + feature_dim;

        Some(&mut self.features[start..end])
    }
}

/// Telemetry for feature loading operations.
///
/// Tracks performance metrics for profiling and optimization.
#[derive(Debug, Default, Clone)]
pub struct FeatureLoadTelemetry {
    /// Number of single-node get() calls
    pub single_gets: u64,
    /// Number of batch get_batch() calls
    pub batch_gets: u64,
    /// Total nodes loaded (across all operations)
    pub total_nodes_loaded: u64,
    /// Total features loaded (nodes × feature_dim)
    pub total_features_loaded: u64,
    /// Total bytes returned, as decoded `f32`s
    pub total_bytes_loaded: u64,
    /// Total time spent in get() operations (nanoseconds)
    pub get_time_ns: u64,
    /// Total time spent in get_batch() operations (nanoseconds)
    pub batch_time_ns: u64,
}

/// A `AtomicU64` padded to its own 64-byte cache line.
///
/// Concurrent loaders bump several of these counters at once; without padding
/// they would share cache lines and ping-pong them between cores (false
/// sharing). `Deref` keeps the `.fetch_add()` / `.load()` call sites unchanged.
#[repr(align(64))]
#[derive(Debug, Default)]
pub(crate) struct PaddedAtomicU64(pub(crate) AtomicU64);

impl std::ops::Deref for PaddedAtomicU64 {
    type Target = AtomicU64;
    #[inline(always)]
    fn deref(&self) -> &AtomicU64 {
        &self.0
    }
}

/// Atomic counters behind [`FeatureLoadTelemetry`].
///
/// The read paths bump these with relaxed atomics so enabling telemetry
/// does not put a lock on the per-node hot path; `snapshot()` assembles
/// the public summary struct. Each counter is cache-line padded to avoid
/// false sharing between concurrent loaders.
#[derive(Debug, Default)]
pub(crate) struct TelemetryCells {
    pub(crate) single_gets: PaddedAtomicU64,
    pub(crate) batch_gets: PaddedAtomicU64,
    pub(crate) total_nodes_loaded: PaddedAtomicU64,
    pub(crate) total_features_loaded: PaddedAtomicU64,
    pub(crate) total_bytes_loaded: PaddedAtomicU64,
    pub(crate) get_time_ns: PaddedAtomicU64,
    pub(crate) batch_time_ns: PaddedAtomicU64,
}

impl TelemetryCells {
    fn count(&self, clock: &AtomicU64, started: Instant, rows: usize, feature_dim: usize) {
        let values = (rows * feature_dim) as u64;
        self.total_nodes_loaded
            .fetch_add(rows as u64, Ordering::Relaxed);
        self.total_features_loaded
            .fetch_add(values, Ordering::Relaxed);
        self.total_bytes_loaded
            .fetch_add(values * size_of::<f32>() as u64, Ordering::Relaxed);
        clock.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    pub(crate) fn snapshot(&self) -> FeatureLoadTelemetry {
        FeatureLoadTelemetry {
            single_gets: self.single_gets.load(Ordering::Relaxed),
            batch_gets: self.batch_gets.load(Ordering::Relaxed),
            total_nodes_loaded: self.total_nodes_loaded.load(Ordering::Relaxed),
            total_features_loaded: self.total_features_loaded.load(Ordering::Relaxed),
            total_bytes_loaded: self.total_bytes_loaded.load(Ordering::Relaxed),
            get_time_ns: self.get_time_ns.load(Ordering::Relaxed),
            batch_time_ns: self.batch_time_ns.load(Ordering::Relaxed),
        }
    }
}

/// Times one load when telemetry is on. Off, it costs a branch rather than
/// two clock reads.
#[must_use]
pub(crate) struct LoadTimer<'a>(Option<(&'a TelemetryCells, Instant)>);

impl<'a> LoadTimer<'a> {
    pub(crate) fn start(cells: &'a Option<Arc<TelemetryCells>>) -> Self {
        Self(cells.as_deref().map(|cells| (cells, Instant::now())))
    }

    /// Count a completed single-row load.
    pub(crate) fn finish_single(self, feature_dim: usize) {
        if let Some((cells, started)) = self.0 {
            cells.single_gets.fetch_add(1, Ordering::Relaxed);
            cells.count(&cells.get_time_ns, started, 1, feature_dim);
        }
    }

    /// Count a completed batch load.
    pub(crate) fn finish_batch(self, rows: usize, feature_dim: usize) {
        if let Some((cells, started)) = self.0 {
            cells.batch_gets.fetch_add(1, Ordering::Relaxed);
            cells.count(&cells.batch_time_ns, started, rows, feature_dim);
        }
    }
}

impl FeatureLoadTelemetry {
    /// Get total time in seconds
    #[inline]
    pub fn total_time_secs(&self) -> f64 {
        (self.get_time_ns + self.batch_time_ns) as f64 / 1e9
    }

    /// Get throughput in features/second
    #[inline]
    pub fn throughput_features_per_sec(&self) -> f64 {
        let total_time = self.total_time_secs();
        if total_time > 0.0 {
            self.total_features_loaded as f64 / total_time
        } else {
            0.0
        }
    }

    /// Get throughput in GB/second
    #[inline]
    pub fn throughput_gb_per_sec(&self) -> f64 {
        let total_time = self.total_time_secs();
        if total_time > 0.0 {
            (self.total_bytes_loaded as f64 / 1e9) / total_time
        } else {
            0.0
        }
    }

    /// Get average batch size (nodes per batch)
    #[inline]
    pub fn avg_batch_size(&self) -> f64 {
        if self.batch_gets > 0 {
            // saturating_sub: counters are bumped independently, so a snapshot
            // taken mid-update can momentarily show single_gets > total.
            self.total_nodes_loaded.saturating_sub(self.single_gets) as f64 / self.batch_gets as f64
        } else {
            0.0
        }
    }

    /// Print summary statistics
    pub fn print_summary(&self) {
        let total_ops = self.single_gets + self.batch_gets;
        if total_ops == 0 {
            debug!("No feature loads yet");
            return;
        }

        debug!("Feature Load Telemetry:");
        debug!(
            "  Operations:   {} total ({} single, {} batch)",
            total_ops, self.single_gets, self.batch_gets
        );
        debug!("  Nodes loaded: {}", self.total_nodes_loaded);
        debug!("  Features:     {}", self.total_features_loaded);
        debug!(
            "  Data:         {:.2} MB",
            self.total_bytes_loaded as f64 / 1e6
        );
        debug!("  Time:         {:.4}s", self.total_time_secs());
        debug!(
            "  Throughput:   {:.2} M features/sec",
            self.throughput_features_per_sec() / 1e6
        );
        debug!("  Throughput:   {:.2} GB/sec", self.throughput_gb_per_sec());
        if self.batch_gets > 0 {
            debug!("  Avg batch:    {:.1} nodes/batch", self.avg_batch_size());
        }
    }
}

/// Memory-mapped feature store with zero-copy access.
///
/// # File Format
/// Simple binary format with 32-byte header and explicit payload offset.
/// See module-level docs for format details.
///
/// # Optimization Notes
/// - Data stored in native little-endian format (no byte swapping on x86)
/// - Features accessed directly via mmap without deserialization
/// - bytemuck used for safe zero-copy slice casting
#[derive(Clone)]
pub struct FeatureStore {
    backing: StoreBacking,
    header: FeatureHeader,
    /// Row size and prefetch distance, resolved once from the header.
    gather: GatherPlan,
    /// Optional telemetry collector
    telemetry: Option<Arc<TelemetryCells>>,
}

/// How far ahead a batch gather prefetches, resolved once per store.
///
/// Every line of a prefetched row is touched: rows land at random offsets,
/// so the hardware streamer never locks onto them and each line is a
/// separate demand miss. What must scale with row size is the *distance*.
/// The quantity that has to stay bounded is the prefetch window in bytes,
/// not in rows: a fixed row distance spans `rows_ahead * row_bytes`, which
/// grows without bound as feature dimension rises, and once the window
/// outruns the cache the prefetched lines are evicted before the copy
/// reaches them — turning each one into a wasted fetch plus the demand
/// miss it was meant to hide.
///
/// `benches/feature_gather.rs` sweeps distance against feature dimension.
/// A window near [`GatherPlan::WINDOW_BYTES`] sits at or within noise of
/// the per-dimension optimum from 32 to 1024 dims, while a window 8x wider
/// costs 5-6x at the large end.
#[derive(Clone, Copy, Debug)]
struct GatherPlan {
    /// Bytes per feature row in the on-disk dtype.
    row_bytes: usize,
    /// Rows ahead of the copy cursor to prefetch.
    rows_ahead: usize,
}

impl GatherPlan {
    /// Target span of the prefetch window.
    const WINDOW_BYTES: usize = 8 << 10;
    /// Cap for narrow rows, where the quotient below would otherwise run
    /// the prefetch cursor far past anything the copy will reach soon.
    const MAX_ROWS_AHEAD: usize = 16;
    const LINE: usize = 64;

    /// Cached batches at least this large split across threads: below it,
    /// starting the threads costs about what they save.
    const SPLIT_BYTES: usize = 16 << 20;
    /// Threads a split uses, the caller included. Past the core count on
    /// purpose: a thread waiting on a fault uses no core.
    const THREADS: usize = 16;
    /// Rows copied before the clock is first read. Steps double from here.
    const FIRST_STEP: usize = 8;
    /// Limits on a step, so a cold stretch is noticed soon after it starts
    /// and copying a whole step of cached rows stays well under
    /// [`Self::STALL`].
    const MAX_STEP: usize = 256;
    const STEP_BYTES: usize = 512 << 10;
    /// A step slower than this waited on page faults.
    const STALL: Duration = Duration::from_micros(250);

    fn new(row_bytes: NonZeroUsize) -> Self {
        Self {
            row_bytes: row_bytes.get(),
            rows_ahead: (Self::WINDOW_BYTES / row_bytes).clamp(1, Self::MAX_ROWS_AHEAD),
        }
    }
}

/// Memory a gather decodes rows into: a caller's buffer, or one allocated
/// for the result and not yet initialized.
trait RowSlot: Send + Sized {
    /// Decode one row, initializing all of `dst`.
    fn decode(decoder: RowDecoder, row: &[u8], dst: &mut [Self]);
}

impl RowSlot for f32 {
    #[inline(always)]
    fn decode(decoder: RowDecoder, row: &[u8], dst: &mut [Self]) {
        decoder.decode_row(row, dst);
    }
}

impl RowSlot for MaybeUninit<f32> {
    #[inline(always)]
    fn decode(decoder: RowDecoder, row: &[u8], dst: &mut [Self]) {
        if decoder.is_f32_passthrough() {
            dst.write_copy_of_slice(bytemuck::cast_slice(row));
        } else {
            dst.fill(MaybeUninit::new(0.0));
            // SAFETY: every element was just written.
            decoder.decode_row(row, unsafe { dst.assume_init_mut() });
        }
    }
}

// No hand-written `unsafe impl Send/Sync`: every field (`StoreBacking`,
// counters, plain data) is already Send + Sync, so the compiler derives
// both. Writing the impls by hand would silently suppress that checking
// if a non-thread-safe field were ever added.

/// Where a store's bytes live. Every variant presents the whole file as
/// one flat byte span, so every reader above this enum is identical: the
/// difference is who decides residency — the kernel for a mapping, the
/// caller's budget and weights for a paged region, nobody for a sealed copy.
#[derive(Clone)]
enum StoreBacking {
    /// Page-cache-backed mapping; the kernel owns residency.
    Mapped(Arc<Mmap>),
    /// Demand-paged region with a caller-set residency budget.
    #[cfg(all(target_os = "linux", feature = "uffd"))]
    Paged(Arc<crate::internal::uffd::PagedRegion>),
    /// Copy of the file in sealed shared memory.
    #[cfg(all(target_os = "linux", feature = "shm"))]
    Shared(Arc<crate::internal::shm::SharedRegion>),
}

impl StoreBacking {
    #[inline(always)]
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Mapped(m) => m,
            #[cfg(all(target_os = "linux", feature = "uffd"))]
            Self::Paged(r) => r.as_slice(),
            #[cfg(all(target_os = "linux", feature = "shm"))]
            Self::Shared(r) => r.as_slice(),
        }
    }

    /// Whether a pager of ours, rather than the kernel, serves the faults.
    #[inline(always)]
    fn is_paged(&self) -> bool {
        #[cfg(all(target_os = "linux", feature = "uffd"))]
        if let Self::Paged(_) = self {
            return true;
        }
        false
    }

    /// Whether `bytes()` reads the store's contents. A paged region can
    /// fail (its pager then serves zero pages) or be a forked copy; see
    /// [`PagedRegion::check`](crate::internal::uffd::PagedRegion::check).
    /// Copying readers check before touching the bytes and again after.
    #[inline(always)]
    fn check(&self) -> Result<()> {
        #[cfg(all(target_os = "linux", feature = "uffd"))]
        if let Self::Paged(r) = self {
            return r.check();
        }
        Ok(())
    }

    /// Whether `bytes()` may be lent past [`Self::check`]. Reads of a paged
    /// region can fail after the check, with no one left to notice.
    #[inline(always)]
    fn check_lendable(&self) -> Result<()> {
        anyhow::ensure!(
            !self.is_paged(),
            "a paged store lends no slices; copy rows out with get_batch() or get_into()"
        );
        Ok(())
    }

    /// Start fetching the rows at file offsets `starts` that a paged region
    /// does not hold. A mapping is left to the kernel.
    #[inline(always)]
    fn prefetch_rows(&self, _starts: impl Iterator<Item = usize>, _row_bytes: usize) {
        #[cfg(all(target_os = "linux", feature = "uffd"))]
        if let Self::Paged(r) = self {
            r.prefetch(_starts.map(|start| (start, _row_bytes)));
        }
    }
}

impl FeatureStore {
    /// Load features from memory-mapped file.
    ///
    /// # Performance
    /// - O(1) load time (just mmaps + validates header)
    /// - Zero-copy access to features
    /// - OS handles paging from NVMe as needed
    #[tracing::instrument(skip(path), fields(path = %path.as_ref().display()))]
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        debug!("Loading feature store from {}", path.display());

        let file = File::open(path).context("failed to open feature file")?;
        Self::map(&file)
    }

    /// Map an open feature file.
    pub(crate) fn map(file: &File) -> Result<Self> {
        // SAFETY: mmap requires the backing file to stay immutable for the
        // mapping's lifetime. The descriptor may close once the mapping is
        // established (the kernel keeps the mapping valid regardless), so the
        // real contract is on the caller: the file must not be truncated or
        // modified while this store is alive. We never write to the mapped
        // region.
        let mmap = Arc::new(unsafe {
            MmapOptions::new()
                .map(file)
                .context("failed to mmap feature file")?
        });

        let header = Self::parse_header(&mmap)?;
        let store = Self::from_parts(StoreBacking::Mapped(mmap), header);
        // Batch gathers touch rows at random: readahead would fault 128 KiB
        // per useful row. No huge-page hint: on a file mapping it overrides
        // this one, and every cold fault then reads 2 MiB.
        let payload = store.payload();
        crate::internal::hint::advise_mmap_random(payload.as_ptr(), payload.len());
        Ok(store)
    }

    /// The header of a feature file held in memory. The bytes are the whole
    /// file, so their length is what bounds the payload.
    fn parse_header(file: &[u8]) -> Result<FeatureHeader> {
        parse_feature_header_bytes(
            &file[..file.len().min(HEADER_PREFIX_LEN)],
            file.len() as u64,
        )
    }

    /// `backing` must hold the file `header` was parsed from.
    fn from_parts(backing: StoreBacking, header: FeatureHeader) -> Self {
        debug!(
            "Feature store loaded: {} nodes, {} dims, dtype={:?}, offset={}, {:.2} GB",
            header.num_nodes,
            header.feature_dim,
            header.dtype,
            header.features_start_offset,
            header.payload_bytes as f64 / 1e9
        );
        Self {
            backing,
            gather: GatherPlan::new(header.row_bytes()),
            header,
            telemetry: None,
        }
    }

    /// A store over a sealed shared copy of a feature file.
    #[cfg(all(target_os = "linux", feature = "shm"))]
    pub(super) fn from_shared(region: Arc<crate::internal::shm::SharedRegion>) -> Result<Self> {
        let header = Self::parse_header(region.as_slice())?;
        Ok(Self::from_parts(StoreBacking::Shared(region), header))
    }

    /// Load a store whose payload is demand-paged from the file rather
    /// than mapped, holding at most `budget_pages` pages resident.
    ///
    /// This is the out-of-core path: the region presents as one flat span
    /// the gather code indexes exactly like a mapping, but residency is
    /// bounded by the caller instead of by kernel policy, and eviction
    /// follows `weights` — pass node degrees (see
    /// [`PageWeights::from_node_degrees`](crate::PageWeights::from_node_degrees)) so a hot hub node's pages
    /// outlive a cold leaf's.
    ///
    /// Rows are copied out: [`get_batch`](Self::get_batch),
    /// [`get_batch_into`](Self::get_batch_into) and
    /// [`get_into`](Self::get_into) report a failed page, while
    /// [`get`](Self::get) and [`features`](Self::features), which lend the
    /// bytes, return an error.
    ///
    /// Returns an error where the kernel withholds userfaultfd (before Linux
    /// 5.11, without `vm.unprivileged_userfaultfd=1` or `CAP_SYS_PTRACE`),
    /// and the caller falls back to [`FeatureStore::load`].
    #[cfg(all(target_os = "linux", feature = "uffd"))]
    pub fn load_paged(
        path: impl AsRef<Path>,
        budget_pages: usize,
        weights: Arc<crate::internal::uffd::PageWeights>,
    ) -> Result<Self> {
        use crate::internal::uffd::{FileSource, PagedRegion};

        let path = path.as_ref();
        debug!(
            "Loading paged feature store from {} ({} page budget)",
            path.display(),
            budget_pages
        );

        let file = File::open(path).context("failed to open feature file")?;
        let header = super::header::parse_feature_header(&file)?;
        // The region covers the file through its payload, so a region offset
        // is a file offset — same arithmetic as the mapped path.
        let end = header.payload_end();
        let region = PagedRegion::new(
            end,
            budget_pages,
            Arc::new(FileSource::new(file, end as u64)),
            weights,
        )?;
        Ok(Self::from_parts(
            StoreBacking::Paged(Arc::new(region)),
            header,
        ))
    }

    /// Pager statistics — `(faults, evictions)` — for a store opened with
    /// [`FeatureStore::load_paged`]. `None` for a mapped store.
    #[cfg(all(target_os = "linux", feature = "uffd"))]
    pub fn pager_stats(&self) -> Option<(u64, u64)> {
        match &self.backing {
            StoreBacking::Paged(r) => Some((r.fault_count(), r.eviction_count())),
            _ => None,
        }
    }

    /// Whether this store was opened with `load_paged`, and so lends no
    /// slices.
    pub fn is_paged(&self) -> bool {
        self.backing.is_paged()
    }

    /// Prefetch every cache line of the row starting at `byte_start`.
    ///
    /// `byte_start` is a validated row offset, so the touched span stays
    /// inside the payload.
    #[inline(always)]
    fn prefetch_row(raw: &[u8], byte_start: usize, row_bytes: usize) {
        let row = &raw[byte_start..byte_start + row_bytes];
        let mut p = row.as_ptr();
        // SAFETY: `end` is one-past-the-slice; `p` only advances in 64-byte
        // steps while strictly below it, and prefetch tolerates any address.
        let end = unsafe { p.add(row.len()) };
        while p < end {
            crate::internal::prefetch::prefetch_read(p);
            // SAFETY: advancing past `end` terminates the loop before use.
            p = unsafe { p.add(GatherPlan::LINE) };
        }
    }

    /// Raw bytes of the feature payload.
    #[inline(always)]
    fn payload(&self) -> &[u8] {
        &self.backing.bytes()[self.header.features_start_offset as usize..self.header.payload_end()]
    }

    /// Raw bytes of one row.
    #[inline(always)]
    fn row(&self, node: NodeId) -> Result<&[u8]> {
        anyhow::ensure!(
            (node as usize) < self.header.num_nodes,
            "node {node} out of bounds (num_nodes={})",
            self.header.num_nodes
        );
        let start = self.header.row_start(node) as usize;
        Ok(&self.backing.bytes()[start..start + self.header.feature_size])
    }

    /// Size of the feature payload, as stored.
    pub(crate) fn payload_bytes(&self) -> usize {
        self.header.payload_bytes
    }

    /// Get number of nodes
    #[inline(always)]
    pub fn num_nodes(&self) -> usize {
        self.header.num_nodes
    }

    /// Get feature dimension
    #[inline(always)]
    pub fn feature_dim(&self) -> usize {
        self.header.feature_dim.get()
    }

    /// Get the element data type.
    #[inline(always)]
    pub fn dtype(&self) -> FeatureDtype {
        self.header.dtype
    }

    /// Enable telemetry tracking.
    ///
    /// Call this before operations to track performance metrics.
    pub fn with_telemetry(mut self) -> Self {
        self.telemetry = Some(Arc::new(TelemetryCells::default()));
        self
    }

    /// Get telemetry statistics.
    pub fn telemetry(&self) -> Option<FeatureLoadTelemetry> {
        self.telemetry.as_ref().map(|t| t.snapshot())
    }

    /// Print telemetry summary.
    pub fn print_telemetry(&self) {
        if let Some(ref telemetry) = self.telemetry {
            telemetry.snapshot().print_summary();
        } else {
            debug!("Telemetry not enabled. Call with_telemetry() to enable.");
        }
    }

    /// Get features for a single node (zero-copy slice).
    ///
    /// # Performance
    /// - O(1) pointer arithmetic
    /// - Returns a slice into mmap (no allocation)
    /// - ~100ns if in cache, ~10μs if on NVMe
    ///
    /// Errors for a store opened with `load_paged`, whose pages can fail
    /// after the slice is lent; use [`get_into`](Self::get_into) there.
    #[inline(always)]
    pub fn get(&self, node: NodeId) -> Result<&[f32]> {
        anyhow::ensure!(
            self.dtype() == FeatureDtype::F32,
            "get() is not supported for F16 features -- use get_batch() or get_into() instead"
        );
        let timer = LoadTimer::start(&self.telemetry);
        self.backing.check_lendable()?;
        let features = bytemuck::cast_slice(self.row(node)?);
        timer.finish_single(self.feature_dim());
        Ok(features)
    }

    /// Decode a single node's features into a caller-provided buffer.
    ///
    /// Works for both F32 (zero-copy memcpy) and F16 (upcast). `out` must have
    /// length >= `feature_dim`.
    pub fn get_into(&self, node: NodeId, out: &mut [f32]) -> Result<()> {
        let dim = self.feature_dim();
        anyhow::ensure!(
            out.len() >= dim,
            "output buffer too small: {} < {dim}",
            out.len()
        );
        let timer = LoadTimer::start(&self.telemetry);
        self.backing.check()?;
        self.dtype().decode_row(self.row(node)?, &mut out[..dim]);
        self.backing.check()?;
        timer.finish_single(dim);
        Ok(())
    }

    /// Get features for multiple nodes in batch (optimized).
    ///
    /// # Performance
    /// - Vectorized loads (better cache utilization)
    /// - ~1-10ms for 1000 nodes depending on cache hits
    #[inline]
    pub fn get_batch<T>(&self, nodes: &[T]) -> Result<Vec<f32>>
    where
        T: Copy + TryInto<NodeId>,
        <T as TryInto<NodeId>>::Error: std::fmt::Debug,
    {
        trace!("Batch loading {} node features", nodes.len());
        let ids = nodes
            .iter()
            .map(|&node| {
                node.try_into()
                    .map_err(|e| anyhow::anyhow!("invalid node id: {e:?}"))
            })
            .collect::<Result<Vec<NodeId>>>()?;
        let total = self.batch_len(ids.len())?;
        let mut result: Vec<f32> = Vec::with_capacity(total);
        self.gather_batch(&ids, &mut result.spare_capacity_mut()[..total])?;
        // SAFETY: `gather_batch` returned Ok, so it initialized the first
        // `total` elements.
        unsafe { result.set_len(total) };
        Ok(result)
    }

    /// Values in a batch of `rows` rows.
    fn batch_len(&self, rows: usize) -> Result<usize> {
        rows.checked_mul(self.feature_dim())
            .context("nodes.len() * feature_dim overflows usize")
    }

    /// Check `nodes` and fill `out` with their rows.
    fn gather_batch<T: RowSlot>(&self, nodes: &[NodeId], out: &mut [T]) -> Result<()> {
        let timer = LoadTimer::start(&self.telemetry);
        let ids = self.header.check(nodes)?;
        self.backing.check()?;
        self.gather_rows(&ids, out);
        self.backing.check()?;
        timer.finish_batch(nodes.len(), self.feature_dim());
        crate::probe!(
            feature_gather_done,
            nodes.len(),
            self.gather.row_bytes * nodes.len()
        );
        Ok(())
    }

    /// Gather features for multiple nodes into a caller-provided buffer.
    ///
    /// Writes node `i`'s feature row into `out[i * feature_dim .. (i+1) * feature_dim]`,
    /// so the result is packed contiguously in `nodes` order. `out` must have
    /// length >= `nodes.len() * feature_dim`. Works for both F32 (memcpy) and
    /// F16 (upcast). Avoids the per-call `Vec` that `get_batch` allocates.
    pub fn get_batch_into(&self, nodes: &[NodeId], out: &mut [f32]) -> Result<()> {
        let total = self.batch_len(nodes.len())?;
        anyhow::ensure!(
            out.len() >= total,
            "output buffer too small: {} < {}",
            out.len(),
            total
        );
        self.gather_batch(nodes, &mut out[..total])
    }

    /// Fill `out`, one row per node, on as many threads as it pays to use.
    ///
    /// Rows absent from the page cache fault in one blocking read at a time
    /// per thread, so a cold batch asks the kernel for all of them first and
    /// shares out the waiting. A cached one is a plain copy that threads only
    /// help once it is large. Residency is not known up front, so the gather
    /// starts alone and changes course when a step takes far longer than
    /// copying.
    ///
    /// `out` holds `feature_dim` values for each node.
    fn gather_rows<T: RowSlot>(&self, nodes: &RowIds<'_>, out: &mut [T]) {
        // One pager thread serves every fault of a paged region, so more
        // readers would only compete for its residency budget. Asking the
        // kernel for the absent rows first is what overlaps the device reads.
        if self.backing.is_paged() {
            self.backing.prefetch_rows(
                nodes.iter().map(|&n| self.header.row_start(n) as usize),
                self.gather.row_bytes,
            );
            return self.copy_rows(nodes, out);
        }
        let (plan, dim) = (self.gather, self.feature_dim());
        let mut done = 0;
        if nodes.len() * plan.row_bytes < GatherPlan::SPLIT_BYTES {
            let longest = (GatherPlan::STEP_BYTES / plan.row_bytes).clamp(1, GatherPlan::MAX_STEP);
            let mut step = GatherPlan::FIRST_STEP.min(longest);
            loop {
                let end = (done + step).min(nodes.len());
                let start = Instant::now();
                self.copy_rows(&nodes[done..], &mut out[done * dim..end * dim]);
                done = end;
                if done == nodes.len() {
                    return;
                }
                if start.elapsed() > GatherPlan::STALL {
                    self.request_rows(&nodes[done..]);
                    break;
                }
                step = (step * 2).min(longest);
            }
        }
        self.gather_split(&nodes[done..], &mut out[done * dim..]);
    }

    /// Start reading the rows of `nodes` into the page cache.
    fn request_rows(&self, nodes: &[NodeId]) {
        let (raw, row_bytes) = (self.payload(), self.gather.row_bytes);
        for &node in nodes {
            let row = &raw[node as usize * row_bytes..][..row_bytes];
            crate::internal::hint::prefetch_mmap_range(row.as_ptr(), row.len());
        }
    }

    /// Fill `out` from [`GatherPlan::THREADS`] threads.
    fn gather_split<T: RowSlot>(&self, nodes: &[NodeId], out: &mut [T]) {
        // Several chunks per thread, so one that hits resident rows takes
        // more of the rest.
        let chunk = nodes.len().div_ceil(GatherPlan::THREADS * 4).max(1);
        let chunks = nodes
            .chunks(chunk)
            .zip(out.chunks_mut(chunk * self.feature_dim()));
        let Ok(()) = super::split_work(chunks, GatherPlan::THREADS, |next| {
            while let Some((nodes, out)) = next() {
                self.copy_rows(nodes, out);
            }
            Ok::<_, Infallible>(())
        });
    }

    /// Copy the first `out.len() / feature_dim` rows of `nodes`, prefetching
    /// ahead of the copy so random-access misses overlap. `nodes` may run on
    /// past `out`; those rows are only prefetched.
    fn copy_rows<T: RowSlot>(&self, nodes: &[NodeId], out: &mut [T]) {
        let raw = self.payload();
        let GatherPlan {
            row_bytes,
            rows_ahead,
        } = self.gather;
        let decoder = self.dtype().row_decoder();
        for (i, dst) in out.chunks_exact_mut(self.feature_dim()).enumerate() {
            if let Some(&ahead) = nodes.get(i + rows_ahead) {
                Self::prefetch_row(raw, ahead as usize * row_bytes, row_bytes);
            }
            let start = nodes[i] as usize * row_bytes;
            T::decode(decoder, &raw[start..start + row_bytes], dst);
        }
    }

    /// Get all features as a slice (zero-copy, f32 only).
    ///
    /// Errors for F16 stores — the payload is half-precision and cannot
    /// be viewed as `&[f32]`; use `get_batch()` (which upcasts) instead —
    /// and for a store opened with `load_paged`, as [`get`](Self::get) does.
    #[inline(always)]
    pub fn features(&self) -> Result<&[f32]> {
        anyhow::ensure!(
            self.dtype() == FeatureDtype::F32,
            "features() is not supported for F16 stores -- the raw payload is not f32. \
             Use get_batch() to upcast."
        );
        self.backing.check_lendable()?;
        Ok(bytemuck::cast_slice(self.payload()))
    }
}

impl super::NodeFeatureSource for FeatureStore {
    fn feature_dim(&self) -> usize {
        FeatureStore::feature_dim(self)
    }

    fn read_node(&self, node: NodeId, out: &mut [f32]) -> bool {
        self.get_into(node, out).is_ok()
    }
}

/// Save features to file.
///
/// # Arguments
/// - `path`: Output file path
/// - `features`: Flat array in row-major order [node0_f0, ..., node1_f0, ...]
/// - `num_nodes`: Number of nodes
/// - `feature_dim`: Feature dimension
///
/// The bytes go to a fsynced sibling that is renamed over `path`, so the
/// target is always the old file or the whole new one, and a store still
/// mapping the old file keeps reading the old bytes.
///
/// # Performance
/// - Single write, no fragmentation
/// - ~1-2 GB/s write throughput
pub fn save_features(
    path: impl AsRef<Path>,
    features: impl AsRef<[f32]>,
    num_nodes: usize,
    feature_dim: usize,
) -> Result<()> {
    let path = path.as_ref();
    let features = features.as_ref();
    debug!(
        "Saving features to {}: {} nodes, {} dims",
        path.display(),
        num_nodes,
        feature_dim
    );
    let size = write_feature_file(path, features, num_nodes, feature_dim, FeatureDtype::F32)?;
    debug!("Features saved ({:.2} GB)", size as f64 / 1e9);
    Ok(())
}

/// Elements encoded per write while converting to a half-width dtype, so
/// the conversion buffer stays small however large the store is.
const ENCODE_CHUNK: usize = 1 << 16;

/// Write a complete feature file for `features` in `dtype`, returning its
/// size in bytes.
///
/// The bytes land in a uniquely named sibling of `path`, are fsynced, and
/// then renamed over `path` (with the directory fsynced after), so the
/// target is always either the old file or the complete new one. A reader
/// that mapped the old file keeps its pages: the rename detaches the old
/// inode instead of truncating it under the mapping.
fn write_feature_file(
    path: &Path,
    features: &[f32],
    num_nodes: usize,
    feature_dim: usize,
    dtype: FeatureDtype,
) -> Result<u64> {
    let expected = num_nodes
        .checked_mul(feature_dim)
        .ok_or_else(|| anyhow::anyhow!("num_nodes * feature_dim overflows usize"))?;
    anyhow::ensure!(
        features.len() == expected,
        "feature array size mismatch: expected {}, got {}",
        expected,
        features.len()
    );
    let header = encode_feature_header(num_nodes, feature_dim, dtype)?;

    let dir = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let name = path
        .file_name()
        .ok_or_else(|| anyhow::anyhow!("feature path {} has no file name", path.display()))?;
    let (tmp_path, file) = create_sibling_temp(dir, name)?;
    // Removes the temporary on every early return; disarmed by the rename.
    let mut guard = TempGuard(Some(tmp_path.clone()));

    let mut out = std::io::BufWriter::with_capacity(1 << 20, file);
    out.write_all(&header)?;

    match dtype {
        FeatureDtype::F32 => out.write_all(bytemuck::cast_slice(features))?,
        FeatureDtype::F16 => {
            write_encoded(&mut out, features, |v| f16::from_f32(v).to_le_bytes())?;
        }
        FeatureDtype::BF16 => write_encoded(&mut out, features, f32_to_bf16_le)?,
    }

    let file = out
        .into_inner()
        .map_err(|e| anyhow::anyhow!("failed to flush feature file: {}", e.error()))?;
    file.sync_all().context("failed to sync feature file")?;
    let size = file.metadata()?.len();
    drop(file);

    std::fs::rename(&tmp_path, path)
        .with_context(|| format!("failed to replace {}", path.display()))?;
    guard.0 = None;
    // Persist the rename itself; best-effort where directories can't be
    // opened for sync.
    if let Ok(d) = File::open(dir) {
        let _ = d.sync_all();
    }
    Ok(size)
}

/// Stream `features` through a half-width `encode`, one bounded chunk at a
/// time.
fn write_encoded(
    out: &mut impl Write,
    features: &[f32],
    encode: impl Fn(f32) -> [u8; 2],
) -> std::io::Result<()> {
    let mut buf = Vec::with_capacity(ENCODE_CHUNK.min(features.len()) * 2);
    for chunk in features.chunks(ENCODE_CHUNK) {
        buf.clear();
        buf.extend(chunk.iter().flat_map(|&v| encode(v)));
        out.write_all(&buf)?;
    }
    Ok(())
}

/// Create a fresh file next to the target, failing rather than reusing a
/// name another writer holds.
fn create_sibling_temp(dir: &Path, name: &std::ffi::OsStr) -> Result<(std::path::PathBuf, File)> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let pid = std::process::id();
    loop {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut tmp_name = std::ffi::OsString::from(".");
        tmp_name.push(name);
        tmp_name.push(format!(".tmp.{pid}.{n}"));
        let tmp_path = dir.join(tmp_name);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(f) => return Ok((tmp_path, f)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("failed to create feature file in {}", dir.display())
                });
            }
        }
    }
}

/// Deletes an unfinished temporary file when dropped.
struct TempGuard(Option<std::path::PathBuf>);

impl Drop for TempGuard {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// Save features as f16 (half precision).
///
/// Accepts f32 input and converts to f16 on write. 2x I/O throughput improvement
/// with <0.5% accuracy loss for typical GNN embeddings.
pub fn save_features_f16(
    path: impl AsRef<Path>,
    features: &[f32],
    num_nodes: usize,
    feature_dim: usize,
) -> Result<()> {
    let path = path.as_ref();
    debug!(
        "Saving f16 features to {}: {} nodes, {} dims",
        path.display(),
        num_nodes,
        feature_dim
    );
    let size = write_feature_file(path, features, num_nodes, feature_dim, FeatureDtype::F16)?;
    debug!("F16 features saved ({:.2} GB)", size as f64 / 1e9);
    Ok(())
}

/// Save features as bf16 — half the bytes of f32 with f32's exponent
/// range, so magnitudes that would flush to zero in f16 survive.
///
/// Conversion is round-to-nearest-even on the truncated mantissa, the
/// same rounding the hardware bf16 converters use, so a value stored here
/// and read back matches what a bf16-native producer would have written.
pub fn save_features_bf16(
    path: impl AsRef<Path>,
    features: &[f32],
    num_nodes: usize,
    feature_dim: usize,
) -> Result<()> {
    let path = path.as_ref();
    debug!(
        "Saving bf16 features to {}: {} nodes, {} dims",
        path.display(),
        num_nodes,
        feature_dim
    );
    let size = write_feature_file(path, features, num_nodes, feature_dim, FeatureDtype::BF16)?;
    debug!("BF16 features saved ({:.2} GB)", size as f64 / 1e9);
    Ok(())
}

/// Truncate an `f32` to bf16's top 16 bits, rounding to nearest even.
///
/// NaN is preserved as a quiet NaN rather than rounded: adding the round
/// bias to a NaN's payload can clear every mantissa bit and turn it into
/// an infinity.
#[inline]
fn f32_to_bf16_le(v: f32) -> [u8; 2] {
    let bits = v.to_bits();
    let truncated = if v.is_nan() {
        (bits >> 16) as u16 | 0x0040
    } else {
        // Round-to-nearest-even on the discarded low 16 bits.
        let rounding_bias = 0x7FFF + ((bits >> 16) & 1);
        ((bits + rounding_bias) >> 16) as u16
    };
    truncated.to_le_bytes()
}

/// Create an empty feature file for incremental writing.
///
/// Returns mutable FeatureData that can be written node-by-node,
/// then saved with `save_feature_data()`.
pub fn create_features(num_nodes: usize, feature_dim: usize) -> FeatureData {
    FeatureData::new(num_nodes, feature_dim)
}

/// Save pre-constructed FeatureData to file.
pub fn save_feature_data(path: impl AsRef<Path>, data: &FeatureData) -> Result<()> {
    save_features(
        path,
        &data.features,
        data.num_nodes as usize,
        data.feature_dim as usize,
    )
}

/// Save features from ndarray (convenience function).
///
/// # Example
/// ```no_run
/// use ndarray::Array2;
/// use aethergraph_core::save_features_ndarray;
///
/// let features = Array2::<f32>::zeros((1000, 768));
/// save_features_ndarray("features.bin", features.view())?;
/// # Ok::<_, anyhow::Error>(())
/// ```
pub fn save_features_ndarray<S>(
    path: impl AsRef<Path>,
    features: ndarray::ArrayBase<S, ndarray::Ix2>,
) -> Result<()>
where
    S: ndarray::Data<Elem = f32>,
{
    let (num_nodes, feature_dim) = features.dim();

    // A standard-layout array is already row-major; anything else is
    // gathered into one.
    match features.as_slice() {
        Some(flat) => save_features(path, flat, num_nodes, feature_dim),
        None => save_features(
            path,
            features.iter().copied().collect::<Vec<f32>>(),
            num_nodes,
            feature_dim,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::header::{FEATURE_MAGIC, PAYLOAD_OFFSET};
    use tempfile::NamedTempFile;

    #[test]
    fn test_save_and_load_features() {
        let num_nodes = 1000;
        let feature_dim = 128;

        // Create synthetic features
        let mut features = Vec::with_capacity(num_nodes * feature_dim);
        for i in 0..num_nodes {
            for j in 0..feature_dim {
                features.push((i * feature_dim + j) as f32);
            }
        }

        // Save
        let temp_file = NamedTempFile::new().unwrap();
        save_features(temp_file.path(), features.clone(), num_nodes, feature_dim).unwrap();

        // Load
        let store = FeatureStore::load(temp_file.path()).unwrap();
        assert_eq!(store.num_nodes(), num_nodes);
        assert_eq!(store.feature_dim(), feature_dim);

        // Verify
        for i in 0..num_nodes {
            let node_features = store.get(i as NodeId).unwrap();
            assert_eq!(node_features.len(), feature_dim);
            for (j, &value) in node_features.iter().enumerate().take(feature_dim) {
                assert_eq!(value, (i * feature_dim + j) as f32);
            }
        }
    }

    #[test]
    fn test_batch_load() {
        let num_nodes = 1000;
        let feature_dim = 64;

        let mut features = vec![0.0; num_nodes * feature_dim];
        for i in 0..num_nodes {
            for j in 0..feature_dim {
                features[i * feature_dim + j] = (i + j) as f32;
            }
        }

        let temp_file = NamedTempFile::new().unwrap();
        save_features(temp_file.path(), features, num_nodes, feature_dim).unwrap();

        let store = FeatureStore::load(temp_file.path()).unwrap();

        // Batch load nodes [0, 10, 100]
        let nodes = vec![0, 10, 100];
        let batch = store.get_batch(&nodes).unwrap();

        assert_eq!(batch.len(), nodes.len() * feature_dim);

        // Verify node 0
        for (j, &value) in batch.iter().enumerate().take(feature_dim) {
            assert_eq!(value, j as f32);
        }

        // Verify node 10
        for j in 0..feature_dim {
            assert_eq!(batch[feature_dim + j], (10 + j) as f32);
        }
    }

    #[test]
    fn test_mutable_feature_data() {
        let mut data = create_features(10, 4);

        // Set features for node 5
        let slot = data.get_mut(5).unwrap();
        slot.copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);

        // Verify
        let features = data.get(5).unwrap();
        assert_eq!(features, &[1.0, 2.0, 3.0, 4.0]);

        // Save and reload
        let temp_file = NamedTempFile::new().unwrap();
        save_feature_data(temp_file.path(), &data).unwrap();

        let store = FeatureStore::load(temp_file.path()).unwrap();
        let loaded = store.get(5).unwrap();
        assert_eq!(loaded, &[1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_large_batch() {
        // Test with 10K nodes to verify performance
        let num_nodes = 10_000;
        let feature_dim = 256;

        let features = vec![1.0; num_nodes * feature_dim];
        let temp_file = NamedTempFile::new().unwrap();
        save_features(temp_file.path(), features, num_nodes, feature_dim).unwrap();

        let store = FeatureStore::load(temp_file.path()).unwrap();

        // Load batch of 1000 nodes
        let nodes: Vec<NodeId> = (0..1000).collect();
        let batch = store.get_batch(&nodes).unwrap();

        assert_eq!(batch.len(), 1000 * feature_dim);
        assert!(batch.iter().all(|&x| x == 1.0));
    }

    #[test]
    fn test_zero_copy_access() {
        let num_nodes = 100;
        let feature_dim = 16;

        let features = vec![42.0; num_nodes * feature_dim];
        let temp_file = NamedTempFile::new().unwrap();
        save_features(temp_file.path(), features, num_nodes, feature_dim).unwrap();

        let store = FeatureStore::load(temp_file.path()).unwrap();

        // Get features (should be zero-copy slice)
        let node_features = store.get(50).unwrap();
        assert_eq!(node_features.len(), feature_dim);
        assert!(node_features.iter().all(|&x| x == 42.0));

        // All features slice (zero-copy)
        let all_features = store.features().unwrap();
        assert_eq!(all_features.len(), num_nodes * feature_dim);
    }

    #[test]
    fn test_file_format() {
        let num_nodes = 10;
        let feature_dim = 4;
        let features = vec![1.0f32; num_nodes * feature_dim];

        let temp_file = NamedTempFile::new().unwrap();
        save_features(temp_file.path(), features, num_nodes, feature_dim).unwrap();

        // Verify file format manually
        let bytes = std::fs::read(temp_file.path()).unwrap();

        // Check magic
        assert_eq!(&bytes[0..8], b"AETHFEAT");

        // Check num_nodes
        let stored_num_nodes = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        assert_eq!(stored_num_nodes, num_nodes as u64);

        // Check feature_dim
        let stored_feature_dim = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        assert_eq!(stored_feature_dim, feature_dim as u64);

        // Check data offset (aligned for new files)
        let stored_offset = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
        assert_eq!(stored_offset, PAYLOAD_OFFSET as u64);

        // Check total size
        let expected_size = stored_offset as usize + num_nodes * feature_dim * 4;
        assert_eq!(bytes.len(), expected_size);
    }

    #[test]
    fn test_reject_zero_data_offset() {
        // The payload offset must clear the dtype tag at byte 32; a zero
        // offset is not a valid file.
        let temp_file = NamedTempFile::new().unwrap();
        let features = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut file = OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(temp_file.path())
            .unwrap();

        file.write_all(FEATURE_MAGIC).unwrap();
        file.write_all(&(2u64).to_le_bytes()).unwrap();
        file.write_all(&(3u64).to_le_bytes()).unwrap();
        file.write_all(&0u64.to_le_bytes()).unwrap();
        let feature_bytes: &[u8] = bytemuck::cast_slice(&features);
        file.write_all(feature_bytes).unwrap();
        file.sync_all().unwrap();

        let err = match FeatureStore::load(temp_file.path()) {
            Err(e) => e,
            Ok(_) => panic!("zero data_offset must be rejected"),
        };
        assert!(
            err.to_string().contains("invalid data_offset"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_reject_unaligned_data_offset() {
        let mut bytes = vec![0u8; HEADER_PREFIX_LEN + 32];
        bytes[0..8].copy_from_slice(FEATURE_MAGIC);
        bytes[8..16].copy_from_slice(&1u64.to_le_bytes()); // 1 node
        bytes[16..24].copy_from_slice(&1u64.to_le_bytes()); // 1 dim
        bytes[24..32].copy_from_slice(&33u64.to_le_bytes()); // unaligned offset

        let temp_file = NamedTempFile::new().unwrap();
        std::fs::write(temp_file.path(), &bytes).unwrap();

        let result = FeatureStore::load(temp_file.path());
        assert!(result.is_err());
        let err = result.err().unwrap();
        assert!(err.to_string().contains("aligned"));
    }

    #[test]
    fn test_truncated_file() {
        // Create a valid header but truncated data
        let mut bytes = vec![0u8; 64 + 10]; // payload region holds only 10 bytes
        bytes[0..8].copy_from_slice(b"AETHFEAT");
        bytes[8..16].copy_from_slice(&100u64.to_le_bytes()); // 100 nodes
        bytes[16..24].copy_from_slice(&64u64.to_le_bytes()); // 64 dims (needs 25600 bytes)
        bytes[24..32].copy_from_slice(&64u64.to_le_bytes()); // payload starts at 64
        // byte 32 stays 0 → dtype F32

        let temp_file = NamedTempFile::new().unwrap();
        std::fs::write(temp_file.path(), &bytes).unwrap();

        let result = FeatureStore::load(temp_file.path());
        assert!(result.is_err());
        let err = result.err().unwrap();
        assert!(err.to_string().contains("truncated"));
    }

    #[test]
    fn test_excessive_num_nodes() {
        let mut bytes = vec![0u8; HEADER_PREFIX_LEN];
        bytes[0..8].copy_from_slice(b"AETHFEAT");
        bytes[8..16].copy_from_slice(&u64::MAX.to_le_bytes()); // Absurd num_nodes

        let temp_file = NamedTempFile::new().unwrap();
        std::fs::write(temp_file.path(), &bytes).unwrap();

        let result = FeatureStore::load(temp_file.path());
        assert!(result.is_err());
        let err = result.err().unwrap();
        assert!(err.to_string().contains("exceeds maximum"));
    }

    #[test]
    fn test_wrong_magic() {
        let mut bytes = vec![0u8; HEADER_PREFIX_LEN + 100];
        bytes[0..8].copy_from_slice(b"BADMAGIC"); // Wrong magic
        bytes[8..16].copy_from_slice(&10u64.to_le_bytes());
        bytes[16..24].copy_from_slice(&4u64.to_le_bytes());

        let temp_file = NamedTempFile::new().unwrap();
        std::fs::write(temp_file.path(), &bytes).unwrap();

        let result = FeatureStore::load(temp_file.path());
        assert!(result.is_err());
    }

    /// A width of zero is refused both ways, and a refused save leaves the
    /// file that was there.
    #[test]
    fn zero_width_matrices_are_neither_written_nor_read() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("features.bin");
        save_features(&path, [1.0f32], 1, 1).unwrap();
        for save in [save_features_f16, save_features_bf16] {
            assert!(save(&path, &[], 10, 0).is_err());
        }
        let err = save_features(&path, [], 10, 0).unwrap_err();
        assert!(err.to_string().contains("feature_dim"), "{err}");
        assert_eq!(FeatureStore::load(&path).unwrap().num_nodes(), 1);

        let mut bytes = vec![0u8; 1024];
        bytes[0..8].copy_from_slice(FEATURE_MAGIC);
        bytes[8..16].copy_from_slice(&10u64.to_le_bytes());
        bytes[24..32].copy_from_slice(&512u64.to_le_bytes());
        std::fs::write(&path, &bytes).unwrap();
        let err = FeatureStore::load(&path).err().unwrap();
        assert!(err.to_string().contains("feature_dim"), "{err}");
    }

    /// Every load is counted once, in decoded bytes whatever the file holds.
    #[test]
    fn telemetry_counts_every_read_path_alike() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f16.bin");
        save_features_f16(&path, &[1.5; 10 * 8], 10, 8).unwrap();
        let store = FeatureStore::load(&path).unwrap().with_telemetry();
        store.get_batch(&[1u32, 2, 3]).unwrap();
        store.get_batch_into(&[4, 5], &mut [0.0; 16]).unwrap();
        store.get_into(6, &mut [0.0; 8]).unwrap();
        assert!(store.get_batch(&[10u32]).is_err());
        let t = store.telemetry().unwrap();
        assert_eq!(
            (t.batch_gets, t.single_gets, t.total_nodes_loaded),
            (2, 1, 6)
        );
        assert_eq!(t.total_features_loaded, 6 * 8);
        assert_eq!(t.total_bytes_loaded, 6 * 8 * 4);
    }

    #[test]
    fn test_empty_file() {
        let temp_file = NamedTempFile::new().unwrap();
        std::fs::write(temp_file.path(), []).unwrap();

        let result = FeatureStore::load(temp_file.path());
        assert!(result.is_err());
    }

    #[test]
    fn test_overflow_in_data_size() {
        // num_nodes * feature_dim would overflow
        let mut bytes = vec![0u8; HEADER_PREFIX_LEN];
        bytes[0..8].copy_from_slice(b"AETHFEAT");
        bytes[8..16].copy_from_slice(&(u64::MAX / 2).to_le_bytes()); // huge nodes
        bytes[16..24].copy_from_slice(&1000u64.to_le_bytes()); // dims that cause overflow

        let temp_file = NamedTempFile::new().unwrap();
        std::fs::write(temp_file.path(), &bytes).unwrap();

        let result = FeatureStore::load(temp_file.path());
        assert!(result.is_err());
    }

    #[test]
    fn test_save_and_load_f16() {
        let num_nodes = 100;
        let feature_dim = 64;

        let mut features = Vec::with_capacity(num_nodes * feature_dim);
        for i in 0..num_nodes {
            for j in 0..feature_dim {
                features.push(((i * feature_dim + j) as f32) * 0.01);
            }
        }

        let temp_file = NamedTempFile::new().unwrap();
        save_features_f16(temp_file.path(), &features, num_nodes, feature_dim).unwrap();

        let store = FeatureStore::load(temp_file.path()).unwrap();
        assert_eq!(store.num_nodes(), num_nodes);
        assert_eq!(store.feature_dim(), feature_dim);
        assert_eq!(store.dtype(), crate::FeatureDtype::F16);

        // get() should error for F16
        assert!(store.get(0).is_err());

        // get_into() should work
        let mut buf = vec![0.0f32; feature_dim];
        store.get_into(0, &mut buf).unwrap();
        for (j, &v) in buf.iter().enumerate() {
            let expected = (j as f32) * 0.01;
            assert!(
                (v - expected).abs() < 0.01,
                "node 0 dim {j}: got {v}, expected {expected}"
            );
        }
    }

    #[test]
    fn test_f16_batch_load() {
        let num_nodes = 200;
        let feature_dim = 32;

        let mut features = Vec::with_capacity(num_nodes * feature_dim);
        for i in 0..num_nodes {
            for j in 0..feature_dim {
                features.push((i + j) as f32 * 0.1);
            }
        }

        let temp_file = NamedTempFile::new().unwrap();
        save_features_f16(temp_file.path(), &features, num_nodes, feature_dim).unwrap();

        let store = FeatureStore::load(temp_file.path()).unwrap();
        let nodes = vec![0u32, 10, 100];
        let batch = store.get_batch(&nodes).unwrap();
        assert_eq!(batch.len(), 3 * feature_dim);

        // Verify node 10
        for j in 0..feature_dim {
            let expected = (10 + j) as f32 * 0.1;
            let got = batch[feature_dim + j];
            assert!(
                (got - expected).abs() < 0.1,
                "node 10 dim {j}: got {got}, expected {expected}"
            );
        }
    }

    #[test]
    fn bf16_round_trips_through_the_store() {
        let (num_nodes, feature_dim) = (300usize, 16usize);
        let features: Vec<f32> = (0..num_nodes * feature_dim)
            .map(|i| (i as f32 - 2400.0) * 0.125)
            .collect();

        let temp_file = NamedTempFile::new().unwrap();
        save_features_bf16(temp_file.path(), &features, num_nodes, feature_dim).unwrap();

        let store = FeatureStore::load(temp_file.path()).unwrap();
        assert_eq!(store.dtype(), FeatureDtype::BF16);
        assert_eq!(store.num_nodes(), num_nodes);
        assert_eq!(store.feature_dim(), feature_dim);

        // bf16 keeps 8 mantissa bits, so ~2^-8 relative error.
        let nodes: Vec<NodeId> = vec![0, 7, 150, 299];
        let batch = store.get_batch(&nodes).unwrap();
        for (i, &node) in nodes.iter().enumerate() {
            for j in 0..feature_dim {
                let expected = features[node as usize * feature_dim + j];
                let got = batch[i * feature_dim + j];
                let tol = expected.abs() * 0.01 + 1e-3;
                assert!(
                    (got - expected).abs() <= tol,
                    "node {node} dim {j}: got {got}, expected {expected}"
                );
            }
        }

        // The single-row path decodes identically to the batch path.
        let mut row = vec![0f32; feature_dim];
        store.get_into(150, &mut row).unwrap();
        assert_eq!(&row[..], &batch[2 * feature_dim..3 * feature_dim]);
    }

    #[test]
    fn bf16_preserves_f32_exponent_range() {
        // The reason bf16 exists here: values that underflow f16 (min
        // normal ~6.1e-5) and values that overflow it (max ~65504) both
        // survive, because bf16 shares f32's exponent field.
        let features = vec![1e-30f32, 1e30, -1e-30, -1e30, 0.0, 1.0];
        let temp_file = NamedTempFile::new().unwrap();
        save_features_bf16(temp_file.path(), &features, 1, features.len()).unwrap();

        let store = FeatureStore::load(temp_file.path()).unwrap();
        let mut row = vec![0f32; features.len()];
        store.get_into(0, &mut row).unwrap();

        for (got, want) in row.iter().zip(&features) {
            assert!(got.is_finite(), "{want} decoded to {got}");
            if *want == 0.0 {
                assert_eq!(*got, 0.0);
            } else {
                let rel = (got - want).abs() / want.abs();
                assert!(rel < 0.01, "{want} decoded to {got} (rel err {rel})");
            }
        }

        // Same values through f16 would saturate or flush.
        let f16_file = NamedTempFile::new().unwrap();
        save_features_f16(f16_file.path(), &features, 1, features.len()).unwrap();
        let f16_store = FeatureStore::load(f16_file.path()).unwrap();
        let mut f16_row = vec![0f32; features.len()];
        f16_store.get_into(0, &mut f16_row).unwrap();
        assert!(
            f16_row[0] == 0.0 && f16_row[1].is_infinite(),
            "f16 should flush 1e-30 and overflow 1e30, got {:?}",
            &f16_row[..2]
        );
    }

    /// Saving over a path a live store maps must not truncate the mapped
    /// file: the old store keeps reading its own bytes, a fresh load sees
    /// the new ones, and no temporary file is left behind.
    #[test]
    fn save_over_a_mapped_store_replaces_atomically() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("features.bin");
        save_features(&path, vec![1.0f32; 64 * 8], 64, 8).unwrap();
        let old = FeatureStore::load(&path).unwrap();

        save_features_f16(&path, &vec![2.0f32; 16 * 4], 16, 4).unwrap();
        assert_eq!(old.num_nodes(), 64);
        assert!(
            old.get_batch(&[0u32, 63])
                .unwrap()
                .iter()
                .all(|&x| x == 1.0)
        );

        let new = FeatureStore::load(&path).unwrap();
        assert_eq!((new.num_nodes(), new.feature_dim()), (16, 4));
        assert_eq!(new.dtype(), FeatureDtype::F16);
        assert!(
            new.get_batch(&[0u32, 15])
                .unwrap()
                .iter()
                .all(|&x| x == 2.0)
        );

        let names: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, vec![std::ffi::OsString::from("features.bin")]);
    }

    /// A rejected save leaves the existing file untouched.
    #[test]
    fn failed_save_keeps_the_previous_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("features.bin");
        save_features(&path, vec![3.0f32; 10 * 2], 10, 2).unwrap();
        assert!(save_features(&path, vec![0.0f32; 5], 10, 2).is_err());
        let store = FeatureStore::load(&path).unwrap();
        assert_eq!(store.num_nodes(), 10);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn test_f32_dtype_tag_loads() {
        // save_features writes dtype tag 0 (F32); load must honor it.
        let num_nodes = 50;
        let feature_dim = 16;
        let features = vec![42.0f32; num_nodes * feature_dim];

        let temp_file = NamedTempFile::new().unwrap();
        save_features(temp_file.path(), features, num_nodes, feature_dim).unwrap();

        let store = FeatureStore::load(temp_file.path()).unwrap();
        assert_eq!(store.dtype(), crate::FeatureDtype::F32);

        let node_features = store.get(0).unwrap();
        assert_eq!(node_features.len(), feature_dim);
        assert!(node_features.iter().all(|&x| x == 42.0));
    }

    /// Split and unsplit gathers agree for every dtype and shape: batches
    /// smaller than the thread count, uneven chunks, repeats, and one large
    /// enough to split without waiting for a fault.
    #[test]
    fn split_gather_matches_the_serial_copy() {
        let dir = tempfile::tempdir().unwrap();
        let (num_nodes, dim) = (5000usize, 33usize);
        let features: Vec<f32> = (0..num_nodes * dim).map(|i| (i % 4093) as f32).collect();
        for dtype in [FeatureDtype::F32, FeatureDtype::F16, FeatureDtype::BF16] {
            let path = dir.path().join("f.bin");
            write_feature_file(&path, &features, num_nodes, dim, dtype).unwrap();
            let store = FeatureStore::load(&path).unwrap();
            let large = GatherPlan::SPLIT_BYTES / store.gather.row_bytes + 1;
            for batch in [1usize, 7, 65, 1000, large] {
                let nodes: Vec<NodeId> = (0..batch)
                    .map(|i| (i * 7919 % num_nodes) as NodeId)
                    .collect();
                let mut want = vec![0f32; batch * dim];
                for (&n, row) in nodes.iter().zip(want.chunks_exact_mut(dim)) {
                    store.get_into(n, row).unwrap();
                }
                assert!(
                    store.get_batch(&nodes).unwrap() == want,
                    "{dtype:?} {batch}"
                );
                let mut got = vec![0f32; batch * dim + 3];
                store.get_batch_into(&nodes, &mut got).unwrap();
                assert!(got[..batch * dim] == want, "{dtype:?} {batch} into");
                let mut split = vec![-1f32; batch * dim];
                store.gather_split(&nodes, &mut split);
                assert!(split == want, "{dtype:?} {batch} split");
            }
        }
    }

    /// The out-of-core path must be indistinguishable from the mapped one
    /// at the API, and must actually be paging (faults > 0) under a budget
    /// far smaller than the store.
    #[cfg(all(target_os = "linux", feature = "uffd"))]
    #[test]
    fn paged_store_gathers_identically_to_mapped() {
        use crate::internal::uffd::PageWeights;

        let (num_nodes, feature_dim) = (4096usize, 32usize);
        let features: Vec<f32> = (0..num_nodes * feature_dim)
            .map(|i| i as f32 * 0.5)
            .collect();
        let temp_file = NamedTempFile::new().unwrap();
        save_features(temp_file.path(), features.clone(), num_nodes, feature_dim).unwrap();

        let mapped = FeatureStore::load(temp_file.path()).unwrap();

        // Degree-weighted retention over a budget holding ~1/16th of the
        // store, so the gather genuinely evicts and re-faults.
        let degrees: Vec<u32> = (0..num_nodes as u32).map(|n| n % 97).collect();
        let page_size = crate::internal::uffd::page_size();
        let weights = Arc::new(PageWeights::from_node_degrees(
            &degrees,
            mapped.header.features_start_offset,
            feature_dim * 4,
            page_size,
        ));
        let paged = match FeatureStore::load_paged(temp_file.path(), 32, weights) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("userfaultfd unavailable ({e}); skipping");
                return;
            }
        };

        assert_eq!(paged.num_nodes(), mapped.num_nodes());
        assert_eq!(paged.feature_dim(), mapped.feature_dim());
        assert_eq!(paged.dtype(), mapped.dtype());

        // Scattered gather across the whole store, well past the budget.
        let nodes: Vec<NodeId> = (0..num_nodes as u32).step_by(7).collect();
        let from_paged = paged.get_batch(&nodes).unwrap();
        let from_mapped = mapped.get_batch(&nodes).unwrap();
        assert_eq!(from_paged, from_mapped, "paged gather must match mapped");

        let (faults, _evictions) = paged
            .pager_stats()
            .expect("paged store reports pager stats");
        assert!(faults > 0, "a paged gather must have serviced faults");
        assert!(
            mapped.pager_stats().is_none(),
            "a mapped store has no pager"
        );

        // Single-row reads take the same path.
        let mut row = vec![0f32; mapped.feature_dim()];
        paged.get_into(1234, &mut row).unwrap();
        assert_eq!(row, mapped.get(1234).unwrap());

        // Lending accessors refuse: the bytes could fail after the return.
        assert!(paged.is_paged() && !mapped.is_paged());
        for err in [paged.get(1234).unwrap_err(), paged.features().unwrap_err()] {
            assert!(err.to_string().contains("get_batch"), "{err}");
        }
    }
}
