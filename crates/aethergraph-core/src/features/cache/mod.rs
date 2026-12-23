//! Feature cache with GPU/CPU/NVMe tiering for billion-scale GNN training.
//!
//! Node features (embeddings) for large graphs can exceed GPU memory. This module
//! implements a three-tier cache:
//! - Hot tier: the rows meant for GPU memory (limited, fast access)
//! - Warm tier: CPU RAM (larger, medium latency)
//! - Cold tier: NVMe SSD (unlimited, high latency)
//!
//! Both memory tiers hold their rows in host RAM, so they differ in pinning
//! and eviction order, not in speed.
//!
//! The in-memory tiers evict by SIEVE, which keeps hot nodes resident
//! without maintaining any ordering on the hit path. When warmup
//! frequencies are provided, the hottest nodes are pinned in GPU.
//!
//! With the `zstd-tier` feature and a `cold_store_path`, a fourth layer
//! sits under the NVMe spill: the whole feature matrix, block-compressed
//! in RAM against a trained zstd dictionary. A node found in no cache
//! tier then decompresses out of its block instead of erroring, so the
//! cache is a complete feature source rather than a best-effort one.
//!
//! The cache writes through: [`FeatureCache::insert`] puts a row on NVMe
//! before it enters memory, and every other row in memory was read from NVMe
//! or the compressed tier. Evicting from memory is therefore free.
//!
//! Tier internals live in submodules: [`slab`] (row storage), [`sieve`]
//! (eviction for the in-memory tiers), and [`nvme`] (single-file spill
//! store).

mod nvme;
mod sieve;
mod slab;

use crate::graph::{Graph, NodeId};
use crate::loader::{NeighborSampler, SampleError, SamplingConfig, Seeds};
use ahash::AHashMap;
use anyhow::{Context, Result};

use nvme::NvmeTier;
use parking_lot::{Mutex, MutexGuard, RwLock, RwLockWriteGuard};
use sieve::SieveCache;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering, fence};
use tracing::{debug, warn};

/// A node feature vector (e.g., 128-dim embedding)
pub type FeatureVector = Vec<f32>;

/// Configuration for the feature cache
#[derive(Debug, Clone)]
pub struct FeatureCacheConfig {
    /// Maximum number of features in GPU cache
    pub gpu_capacity: usize,

    /// Maximum number of features in CPU cache
    pub cpu_capacity: usize,

    /// Values per row
    pub feature_dim: NonZeroUsize,

    /// Directory for the NVMe tier's spill file
    pub nvme_path: PathBuf,

    /// Pre-computed node access frequencies from warmup pass.
    /// If provided, the hottest nodes are pinned in the GPU tier and the
    /// rest enter eviction with a sweep of grace.
    pub warmup_frequencies: Option<Arc<AHashMap<NodeId, u32>>>,

    /// Fraction of GPU capacity to pin for hot nodes (default 0.8).
    /// Only used when warmup_frequencies is provided.
    pub pin_ratio: f64,

    /// Optional feature-store file to compress into a resident backing
    /// tier at construction. Requires the `zstd-tier` cargo feature;
    /// configuring it without that feature fails construction.
    pub cold_store_path: Option<PathBuf>,

    /// zstd compression level for the backing tier (1-22; default 12 —
    /// compressed once at construction, decompressed per block on reads).
    pub cold_level: i32,
}

impl FeatureCacheConfig {
    /// Defaults for everything but the two settings that have none.
    pub fn new(nvme_path: impl Into<PathBuf>, feature_dim: NonZeroUsize) -> Self {
        Self {
            gpu_capacity: 10_000,
            cpu_capacity: 1_000_000,
            feature_dim,
            nvme_path: nvme_path.into(),
            warmup_frequencies: None,
            pin_ratio: 0.8,
            cold_store_path: None,
            cold_level: 12,
        }
    }
}

/// Three-tier feature cache for GNN training
pub struct FeatureCache {
    tiers: Arc<Tiers>,
}

/// Cache statistics for monitoring.
///
/// Memory-tier hits count rows served, so a node repeated in one batch
/// counts each time. NVMe and cold hits count rows read, and a repeated node
/// is read once.
#[derive(Debug, Default, Clone)]
pub struct CacheStats {
    pub gpu_hits: u64,
    pub cpu_hits: u64,
    pub nvme_hits: u64,
    /// Hits served out of the compressed backing tier.
    pub cold_hits: u64,
    pub misses: u64,
    /// Rows moved out of a memory tier to make room, counted per tier.
    pub evictions: u64,
    /// Hits on pinned nodes (measures pin effectiveness)
    pub pinned_hits: u64,
}

impl CacheStats {
    /// Requests across every tier, misses included.
    pub fn total_requests(&self) -> u64 {
        self.gpu_hits + self.cpu_hits + self.nvme_hits + self.cold_hits + self.misses
    }
}

impl std::fmt::Display for CacheStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let total = self.total_requests();
        writeln!(f, "Feature cache: {total} requests")?;
        for (name, count) in [
            ("GPU hits", self.gpu_hits),
            ("CPU hits", self.cpu_hits),
            ("NVMe hits", self.nvme_hits),
            ("Cold hits", self.cold_hits),
            ("Misses", self.misses),
        ] {
            let share = count as f64 / total.max(1) as f64 * 100.0;
            writeln!(f, "  {name:<12} {count:>12} ({share:.2}%)")?;
        }
        writeln!(f, "  {:<12} {:>12}", "Evictions", self.evictions)?;
        write!(f, "  {:<12} {:>12}", "Pinned hits", self.pinned_hits)
    }
}

/// Internal atomic counters behind [`CacheStats`].
#[derive(Debug, Default)]
struct CacheStatCells {
    gpu_hits: AtomicU64,
    cpu_hits: AtomicU64,
    nvme_hits: AtomicU64,
    cold_hits: AtomicU64,
    misses: AtomicU64,
    pinned_hits: AtomicU64,
}

/// Inserts in one stripe exclude each other; inserts in different stripes
/// run in parallel.
const STRIPES: usize = 1024;

/// Orders inserts against storage reads of the same nodes.
///
/// A seqlock: `version` is odd while an insert is replacing a row, from
/// before its NVMe write until the memory tiers hold the new row. A reader
/// whose stripe did not move read whole, current rows.
#[derive(Default)]
struct Stripe {
    writer: Mutex<()>,
    version: AtomicU64,
}

impl Stripe {
    fn begin_write(&self) -> StripeWrite<'_> {
        let writer = self.writer.lock();
        self.version.fetch_add(1, Ordering::Relaxed);
        // The odd version is visible before any of the writes it covers.
        fence(Ordering::Release);
        StripeWrite {
            stripe: self,
            _writer: writer,
        }
    }

    fn version(&self) -> u64 {
        self.version.load(Ordering::Acquire)
    }

    /// Whether no insert has overlapped the time since `seen` was read.
    fn unchanged_since(&self, seen: u64) -> bool {
        fence(Ordering::Acquire);
        seen.is_multiple_of(2) && self.version.load(Ordering::Relaxed) == seen
    }
}

/// One insert's hold on its stripe.
struct StripeWrite<'a> {
    stripe: &'a Stripe,
    _writer: MutexGuard<'a, ()>,
}

impl Drop for StripeWrite<'_> {
    fn drop(&mut self) {
        self.stripe.version.fetch_add(1, Ordering::Release);
    }
}

/// The tiers behind a [`FeatureCache`], shared with its blocking tasks.
///
/// Locks are taken in the order stripe, `gpu`, `cpu`. Rows move between the
/// memory tiers only with both write locks held, so a node is never in both
/// and never briefly in neither.
struct Tiers {
    dim: usize,
    /// GPU tier (hot)
    gpu: RwLock<SieveCache>,
    /// CPU tier (warm)
    cpu: RwLock<SieveCache>,
    /// Whether the GPU tier can hold anything, so hits may promote into it.
    promotes: bool,
    nvme: NvmeTier,
    /// Compressed resident backing tier below NVMe.
    #[cfg(feature = "zstd-tier")]
    cold: Option<super::ColdStore>,
    stripes: Box<[Stripe]>,
    stats: CacheStatCells,
}

impl FeatureCache {
    /// Create a new feature cache with the given configuration
    pub async fn new(config: FeatureCacheConfig) -> Result<Self> {
        let tiers = tokio::task::spawn_blocking(move || Tiers::open(&config))
            .await
            .context("task panicked")??;
        Ok(Self {
            tiers: Arc::new(tiers),
        })
    }

    /// Width of every row the cache stores and returns.
    pub fn feature_dim(&self) -> usize {
        self.tiers.dim
    }

    /// Get features for a node, loading from slower tiers if needed.
    pub async fn get(&self, node: NodeId) -> Result<FeatureVector> {
        self.get_batch(&[node]).await
    }

    /// Copy features for a node into `out`, which must be `feature_dim`
    /// long, loading from slower tiers if needed.
    pub async fn get_into(&self, node: NodeId, out: &mut [f32]) -> Result<()> {
        anyhow::ensure!(
            out.len() == self.tiers.dim,
            "output buffer is {} long, expected feature_dim {}",
            out.len(),
            self.tiers.dim
        );
        self.gather(&[node], out).await
    }

    /// Get features for many nodes as one row-major buffer in `nodes`
    /// order, `nodes.len() * feature_dim` values long.
    ///
    /// Each memory tier's lock is taken once for the whole batch, and the
    /// distinct nodes in neither are read from storage together.
    pub async fn get_batch(&self, nodes: &[NodeId]) -> Result<Vec<f32>> {
        let len = nodes
            .len()
            .checked_mul(self.tiers.dim)
            .context("nodes.len() * feature_dim overflows usize")?;
        let mut out = vec![0f32; len];
        self.gather(nodes, &mut out).await?;
        Ok(out)
    }

    async fn gather(&self, nodes: &[NodeId], out: &mut [f32]) -> Result<()> {
        let missing = self.tiers.copy_resident(nodes, out);
        if missing.is_empty() {
            return Ok(());
        }
        let same_node = |a: &(NodeId, usize), b: &(NodeId, usize)| a.0 == b.0;
        let distinct: Vec<NodeId> = missing.chunk_by(same_node).map(|g| g[0].0).collect();
        let tiers = Arc::clone(&self.tiers);
        let rows = tokio::task::spawn_blocking(move || tiers.load(&distinct))
            .await
            .context("task panicked")??;
        let dim = self.tiers.dim;
        for (group, row) in missing.chunk_by(same_node).zip(rows.chunks_exact(dim)) {
            for &(_, at) in group {
                out[at * dim..(at + 1) * dim].copy_from_slice(row);
            }
        }
        Ok(())
    }

    /// Store `features` as `node`'s row, replacing any row it already has.
    ///
    /// `features` must be exactly `feature_dim` long; any other length
    /// errors before anything is written. Once this returns, every later
    /// read sees the new row. A read that overlaps the call returns the old
    /// row or the new one, never a mix.
    ///
    /// If the write to storage fails, the node loses its inserted row: later
    /// reads fall back to the compressed tier, or error without one.
    pub async fn insert(&self, node: NodeId, features: FeatureVector) -> Result<()> {
        anyhow::ensure!(
            features.len() == self.tiers.dim,
            "feature row for node {node} has {} values, expected feature_dim {}",
            features.len(),
            self.tiers.dim
        );
        let tiers = Arc::clone(&self.tiers);
        tokio::task::spawn_blocking(move || tiers.insert(node, &features))
            .await
            .context("task panicked")?
    }

    /// Get cache statistics
    pub fn stats(&self) -> CacheStats {
        self.tiers.stats()
    }

    /// Cache statistics and tier occupancy as readable text.
    pub fn summary(&self) -> String {
        let (gpu, cpu) = (self.tiers.gpu.read(), self.tiers.cpu.read());
        let occupancy = format!(
            "  GPU rows     {:>12} / {}\n  CPU rows     {:>12} / {}",
            gpu.len(),
            gpu.capacity(),
            cpu.len(),
            cpu.capacity()
        );
        drop((gpu, cpu));
        format!("{}\n{occupancy}", self.stats())
    }

    /// Print [`summary`](Self::summary) to standard output.
    pub fn print_stats(&self) {
        println!("{}", self.summary());
    }
}

impl Tiers {
    fn open(config: &FeatureCacheConfig) -> Result<Self> {
        let dim = config.feature_dim.get();
        let nvme = NvmeTier::open(&config.nvme_path, dim)?;

        #[cfg(feature = "zstd-tier")]
        let cold = match &config.cold_store_path {
            Some(path) => {
                let store = super::ColdStore::build_from_store(path, config.cold_level)?;
                anyhow::ensure!(
                    store.feature_dim() == dim,
                    "cold store feature_dim {} does not match cache feature_dim {dim}",
                    store.feature_dim()
                );
                debug!(
                    "Cold backing store: {} rows at {:.2}x compression",
                    store.num_rows(),
                    store.ratio()
                );
                Some(store)
            }
            None => None,
        };
        #[cfg(not(feature = "zstd-tier"))]
        anyhow::ensure!(
            config.cold_store_path.is_none(),
            "cold_store_path requires aethergraph-core built with the zstd-tier feature"
        );

        let mut gpu = SieveCache::new(config.gpu_capacity, dim, config.warmup_frequencies.clone());
        let cpu = SieveCache::new(config.cpu_capacity, dim, config.warmup_frequencies.clone());

        // Pin the hottest nodes in the GPU tier when warmup frequencies are
        // provided. At least one slot stays unpinned: a fully pinned tier
        // would refuse every other row.
        if let Some(freq_map) = &config.warmup_frequencies {
            let requested = ((config.gpu_capacity as f64) * config.pin_ratio) as usize;
            let pin_count = requested.min(config.gpu_capacity.saturating_sub(1));
            if pin_count < requested {
                warn!(
                    "pin_ratio {} would pin the entire GPU tier ({} slots); \
                     clamping to {} so eviction stays possible",
                    config.pin_ratio, config.gpu_capacity, pin_count
                );
            }
            let mut nodes_by_freq: Vec<_> = freq_map.iter().collect();
            nodes_by_freq.sort_unstable_by(|a, b| b.1.cmp(a.1));
            for &(&node, _) in nodes_by_freq.iter().take(pin_count) {
                gpu.pin(node);
            }
        }

        debug!(
            "Initialized feature cache: {} GPU rows, {} CPU rows, dim {dim}, spill in {}",
            config.gpu_capacity,
            config.cpu_capacity,
            config.nvme_path.display()
        );
        Ok(Self {
            dim,
            gpu: RwLock::new(gpu),
            cpu: RwLock::new(cpu),
            promotes: config.gpu_capacity > 0,
            nvme,
            #[cfg(feature = "zstd-tier")]
            cold,
            stripes: (0..STRIPES).map(|_| Stripe::default()).collect(),
            stats: CacheStatCells::default(),
        })
    }

    fn stripe(&self, node: NodeId) -> &Stripe {
        &self.stripes[node as usize % STRIPES]
    }

    /// Copy every row the memory tiers hold to its place in `out`, and
    /// return the rest as `(node, position)` pairs grouped by node.
    ///
    /// Copying takes only read locks. A CPU-tier row is served where it is
    /// and moves up on its second hit, so a row touched once displaces
    /// nothing.
    fn copy_resident(&self, nodes: &[NodeId], out: &mut [f32]) -> Vec<(NodeId, usize)> {
        let mut missing: Vec<(NodeId, usize)> = Vec::new();
        let mut pinned_hits = 0u64;
        {
            let gpu = self.gpu.read();
            for (at, (&node, dst)) in nodes.iter().zip(out.chunks_exact_mut(self.dim)).enumerate() {
                match gpu.get(node) {
                    Some(hit) => {
                        dst.copy_from_slice(hit.row);
                        pinned_hits += u64::from(hit.pinned);
                        crate::probe!(cache_hit, node as usize, 0);
                    }
                    None => missing.push((node, at)),
                }
            }
        }
        let gpu_hits = (nodes.len() - missing.len()) as u64;
        self.stats.gpu_hits.fetch_add(gpu_hits, Ordering::Relaxed);
        if pinned_hits > 0 {
            self.stats
                .pinned_hits
                .fetch_add(pinned_hits, Ordering::Relaxed);
        }
        if missing.is_empty() {
            return missing;
        }

        missing.sort_unstable();
        let looked_up = missing.len();
        let mut promote: Vec<NodeId> = Vec::new();
        {
            let cpu = self.cpu.read();
            missing.retain(|&(node, at)| {
                let Some(hit) = cpu.get(node) else {
                    return true;
                };
                out[at * self.dim..(at + 1) * self.dim].copy_from_slice(hit.row);
                crate::probe!(cache_hit, node as usize, 1);
                if hit.revisited && self.promotes && promote.last() != Some(&node) {
                    promote.push(node);
                }
                false
            });
        }
        let cpu_hits = (looked_up - missing.len()) as u64;
        self.stats.cpu_hits.fetch_add(cpu_hits, Ordering::Relaxed);
        if !promote.is_empty() {
            self.promote(&promote);
        }
        missing
    }

    /// Both memory tiers, in lock order.
    fn write_memory(
        &self,
    ) -> (
        RwLockWriteGuard<'_, SieveCache>,
        RwLockWriteGuard<'_, SieveCache>,
    ) {
        let gpu = self.gpu.write();
        (gpu, self.cpu.write())
    }

    /// Move `nodes` from the CPU tier to the GPU tier. The row moved is the
    /// one resident now, whatever a reader copied earlier.
    fn promote(&self, nodes: &[NodeId]) {
        let mut row = vec![0f32; self.dim];
        let (mut gpu, mut cpu) = self.write_memory();
        for &node in nodes {
            if cpu.take(node, &mut row) {
                place(&mut gpu, &mut cpu, node, &row);
            }
        }
    }

    /// Replace `node`'s row in every tier that holds it.
    fn insert(&self, node: NodeId, features: &[f32]) -> Result<()> {
        let _write = self.stripe(node).begin_write();
        // Storage first: the record is what lets memory drop the row.
        let saved = self.nvme.save_blocking(node, features);
        let (mut gpu, mut cpu) = self.write_memory();
        cpu.remove(node);
        match saved {
            Ok(()) => place(&mut gpu, &mut cpu, node, features),
            // The old row lost its record, so memory cannot keep it either.
            Err(_) => {
                gpu.remove(node);
            }
        }
        saved
    }

    /// Read distinct `nodes` from storage as one row-major buffer, keeping
    /// them in the CPU tier.
    fn load(&self, nodes: &[NodeId]) -> Result<Vec<f32>> {
        let seen: Vec<u64> = nodes.iter().map(|&n| self.stripe(n).version()).collect();
        let mut rows = vec![0f32; nodes.len() * self.dim];
        let cold_hits = self.read_storage(nodes, &mut rows)?;
        self.stats.cold_hits.fetch_add(cold_hits, Ordering::Relaxed);
        self.stats
            .nvme_hits
            .fetch_add(nodes.len() as u64 - cold_hits, Ordering::Relaxed);

        for ((&node, row), &seen) in nodes.iter().zip(rows.chunks_exact_mut(self.dim)).zip(&seen) {
            let stripe = self.stripe(node);
            if !stripe.unchanged_since(seen) {
                // An insert may have replaced the record mid-read. With
                // inserts held off, a second read is whole.
                let _writer = stripe.writer.lock();
                self.read_storage(&[node], row)?;
            }
        }

        // An insert since `seen` has left memory holding a newer row than
        // this one, so only undisturbed rows go in.
        let gpu = self.gpu.read();
        let mut cpu = self.cpu.write();
        for ((&node, row), &seen) in nodes.iter().zip(rows.chunks_exact(self.dim)).zip(&seen) {
            if self.stripe(node).unchanged_since(seen) && !gpu.contains(node) {
                admit(&mut cpu, node, row);
            }
        }
        Ok(rows)
    }

    /// Fill `out` with the rows of `nodes` from NVMe, or from the compressed
    /// tier where NVMe has none. Returns how many the compressed tier served.
    fn read_storage(&self, nodes: &[NodeId], out: &mut [f32]) -> Result<u64> {
        let found = match nodes {
            // One row is a plain positional read, with no ring to wait for.
            &[node] => vec![(node, self.nvme.load_blocking(node)?)],
            _ => self.nvme.load_batch(nodes)?,
        };
        let mut absent: Vec<NodeId> = Vec::new();
        let mut absent_out: Vec<&mut [f32]> = Vec::new();
        for ((node, row), dst) in found.into_iter().zip(out.chunks_exact_mut(self.dim)) {
            match row {
                Some(row) => {
                    dst.copy_from_slice(&row);
                    crate::probe!(cache_hit, node as usize, 2);
                }
                None => {
                    absent.push(node);
                    absent_out.push(dst);
                }
            }
        }
        if absent.is_empty() {
            return Ok(0);
        }

        #[cfg(feature = "zstd-tier")]
        let backed = |node: NodeId| {
            self.cold
                .as_ref()
                .is_some_and(|c| (node as usize) < c.num_rows())
        };
        #[cfg(not(feature = "zstd-tier"))]
        let backed = |_: NodeId| false;
        if let Some(&node) = absent.iter().find(|&&n| !backed(n)) {
            self.stats.misses.fetch_add(1, Ordering::Relaxed);
            crate::probe!(cache_miss, node as usize);
            anyhow::bail!("features for node {node} are in no cache tier");
        }

        #[cfg(feature = "zstd-tier")]
        if let Some(cold) = &self.cold {
            let rows = cold.gather(&absent)?;
            for (dst, row) in absent_out.into_iter().zip(rows.chunks_exact(self.dim)) {
                dst.copy_from_slice(row);
            }
        }
        Ok(absent.len() as u64)
    }

    fn stats(&self) -> CacheStats {
        let cells = &self.stats;
        CacheStats {
            gpu_hits: cells.gpu_hits.load(Ordering::Relaxed),
            cpu_hits: cells.cpu_hits.load(Ordering::Relaxed),
            nvme_hits: cells.nvme_hits.load(Ordering::Relaxed),
            cold_hits: cells.cold_hits.load(Ordering::Relaxed),
            misses: cells.misses.load(Ordering::Relaxed),
            evictions: self.gpu.read().evictions() + self.cpu.read().evictions(),
            pinned_hits: cells.pinned_hits.load(Ordering::Relaxed),
        }
    }
}

/// Put a row in the GPU tier, moving the one it displaces down to the CPU
/// tier. A row the GPU tier refuses goes to the CPU tier itself.
fn place(gpu: &mut SieveCache, cpu: &mut SieveCache, node: NodeId, features: &[f32]) {
    if !gpu.insert(node, features, |victim, row| admit(cpu, victim, row)) {
        admit(cpu, node, features);
    }
}

/// Put a row in the CPU tier. A row it evicts, or refuses for want of
/// capacity, is dropped: storage still has it.
fn admit(cpu: &mut SieveCache, node: NodeId, features: &[f32]) {
    let _stored = cpu.insert(node, features, |_, _| {});
}

/// Run one epoch of sampling to count node access frequencies.
/// Returns a map from `NodeId` to access count across all batches.
///
/// # Errors
/// [`SampleError`] when the config or a batch does not fit the graph.
pub fn count_node_frequencies(
    graph: &Graph,
    config: &SamplingConfig,
    epoch_seeds: &[Seeds],
) -> Result<AHashMap<NodeId, u32>, SampleError> {
    let mut sampler = NeighborSampler::new(graph, config.clone())?;
    let mut freq: AHashMap<NodeId, u32> = AHashMap::new();

    for seeds in epoch_seeds {
        let subgraph = sampler.sample(seeds)?;
        for &node in &subgraph.nodes {
            *freq.entry(node).or_insert(0) += 1;
        }
    }

    Ok(freq)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(
        nvme_path: impl Into<PathBuf>,
        gpu_capacity: usize,
        cpu_capacity: usize,
        dim: usize,
    ) -> FeatureCacheConfig {
        FeatureCacheConfig {
            gpu_capacity,
            cpu_capacity,
            ..FeatureCacheConfig::new(nvme_path, NonZeroUsize::new(dim).unwrap())
        }
    }

    #[tokio::test]
    async fn test_feature_cache_basic() {
        let dir = tempfile::tempdir().unwrap();
        let config = config(dir.path(), 2, 5, 4);

        let cache = FeatureCache::new(config).await.unwrap();

        let features = vec![1.0, 2.0, 3.0, 4.0];
        cache.insert(0, features.clone()).await.unwrap();

        let retrieved = cache.get(0).await.unwrap();
        assert_eq!(retrieved, features);

        let stats = cache.stats();
        assert_eq!(stats.gpu_hits, 1);
    }

    #[tokio::test]
    async fn test_cache_eviction() {
        let dir = tempfile::tempdir().unwrap();
        let config = config(dir.path(), 2, 5, 4);

        let cache = FeatureCache::new(config).await.unwrap();

        for i in 0..3 {
            let features = vec![i as f32; 4];
            cache.insert(i, features).await.unwrap();
        }

        let retrieved = cache.get(0).await.unwrap();
        assert_eq!(retrieved, vec![0.0; 4]);

        let stats = cache.stats();
        assert!(stats.cpu_hits > 0 || stats.nvme_hits > 0);
    }

    #[tokio::test]
    async fn test_batch_get() {
        let dir = tempfile::tempdir().unwrap();
        let config = config(dir.path(), 10, 20, 4);

        let cache = FeatureCache::new(config).await.unwrap();

        for i in 0..5 {
            let features = vec![i as f32; 4];
            cache.insert(i, features).await.unwrap();
        }

        let nodes = vec![0, 1, 2, 3, 4];
        let batch = cache.get_batch(&nodes).await.unwrap();

        assert_eq!(batch.len(), 5 * 4);
        for (i, features) in batch.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(*features, [i as f32; 4]);
        }
    }

    #[tokio::test]
    async fn test_pinned_nodes_not_evicted() {
        let dir = tempfile::tempdir().unwrap();

        let mut warmup = AHashMap::new();
        warmup.insert(0_u32, 100); // node 0 is very hot
        warmup.insert(1, 1); // node 1 is cold

        let config = FeatureCacheConfig {
            warmup_frequencies: Some(Arc::new(warmup)),
            pin_ratio: 0.5,
            ..config(dir.path(), 2, 5, 4)
        };

        let cache = FeatureCache::new(config).await.unwrap();

        // Insert node 0 (pinned) and node 1
        cache.insert(0, vec![0.0; 4]).await.unwrap();
        cache.insert(1, vec![1.0; 4]).await.unwrap();

        // Insert node 2 -- should evict node 1 (cold, unpinned), not node 0 (pinned)
        cache.insert(2, vec![2.0; 4]).await.unwrap();

        // Node 0 should still be in GPU
        let retrieved = cache.get(0).await.unwrap();
        assert_eq!(retrieved, vec![0.0; 4]);

        let stats = cache.stats();
        assert_eq!(stats.gpu_hits, 1); // node 0 hit in GPU, not demoted
    }

    #[tokio::test]
    async fn fully_pinned_tier_does_not_hang() {
        // pin_ratio 1.0 with enough warmup nodes asks for a 100% pinned
        // GPU tier. The pin count is clamped below capacity, so inserts
        // past capacity always find a victim.
        let dir = tempfile::tempdir().unwrap();

        let mut warmup = AHashMap::new();
        for n in 0..4u32 {
            warmup.insert(n, 100 - n); // 4 hot nodes for 2 GPU slots
        }

        let config = FeatureCacheConfig {
            warmup_frequencies: Some(Arc::new(warmup)),
            pin_ratio: 1.0,
            ..config(dir.path(), 2, 5, 4)
        };

        let cache = FeatureCache::new(config).await.unwrap();
        // Fill past GPU capacity with pinned-candidate nodes, then keep
        // inserting. Must complete rather than livelock.
        for n in 0..8u32 {
            tokio::time::timeout(
                std::time::Duration::from_secs(10),
                cache.insert(n, vec![n as f32; 4]),
            )
            .await
            .expect("insert hung — eviction livelock")
            .unwrap();
        }
        for n in 0..8u32 {
            let f = cache.get(n).await.unwrap();
            assert_eq!(f, vec![n as f32; 4]);
        }
    }

    #[tokio::test]
    async fn batch_get_with_duplicates() {
        let dir = tempfile::tempdir().unwrap();
        let config = config(dir.path(), 4, 8, 4);
        let cache = FeatureCache::new(config).await.unwrap();
        for i in 0..3u32 {
            cache.insert(i, vec![i as f32; 4]).await.unwrap();
        }
        // Duplicates and cold nodes mixed; output must match input order.
        let nodes = vec![2, 0, 2, 1, 0];
        let batch = cache.get_batch(&nodes).await.unwrap();
        assert_eq!(batch.len(), nodes.len() * 4);
        for (node, features) in nodes.iter().zip(batch.as_chunks::<4>().0) {
            assert_eq!(*features, [*node as f32; 4]);
        }
        assert!(cache.get_batch(&[]).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn get_into_fills_caller_buffer() {
        let dir = tempfile::tempdir().unwrap();
        let config = config(dir.path(), 2, 2, 4);
        let cache = FeatureCache::new(config).await.unwrap();
        cache.insert(7, vec![7.0; 4]).await.unwrap();

        let mut out = vec![0f32; 4];
        cache.get_into(7, &mut out).await.unwrap();
        assert_eq!(out, vec![7.0; 4]);
    }

    #[tokio::test]
    async fn spill_tier_is_one_slot_file() {
        let dir = tempfile::tempdir().unwrap();
        let config = config(dir.path(), 1, 1, 4);
        let cache = FeatureCache::new(config).await.unwrap();

        // Tiny tiers force most nodes all the way down to NVMe.
        for i in 0..16u32 {
            cache.insert(i, vec![i as f32; 4]).await.unwrap();
        }
        for i in 0..16u32 {
            let f = cache.get(i).await.unwrap();
            assert_eq!(f, vec![i as f32; 4], "node {i} corrupted through spill");
        }

        // The whole tier is one anonymous slot file — no per-node files,
        // and nothing left in the directory.
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    /// Two caches pointed at one directory each get a private spill file:
    /// one cache's records can neither clobber nor leak into the other's.
    #[tokio::test]
    async fn caches_sharing_an_nvme_path_do_not_clobber_each_other() {
        let dir = tempfile::tempdir().unwrap();
        let config = config(dir.path(), 1, 1, 4);
        let a = FeatureCache::new(config.clone()).await.unwrap();
        for i in 0..8u32 {
            a.insert(i, vec![i as f32; 4]).await.unwrap();
        }
        let b = FeatureCache::new(config).await.unwrap();
        for i in 0..8u32 {
            b.insert(i, vec![100.0 + i as f32; 4]).await.unwrap();
        }
        for i in 0..8u32 {
            assert_eq!(
                a.get(i).await.unwrap(),
                vec![i as f32; 4],
                "cache a node {i}"
            );
            assert_eq!(b.get(i).await.unwrap(), vec![100.0 + i as f32; 4]);
        }
    }

    /// A row of the wrong width is refused before anything is written, so
    /// it cannot overrun a neighbour's spilled record or tear its own.
    #[tokio::test]
    async fn wrong_width_rows_are_rejected_at_the_edge() {
        let dir = tempfile::tempdir().unwrap();
        let config = config(dir.path(), 1, 1, 4);
        let cache = FeatureCache::new(config).await.unwrap();
        for i in 0..4u32 {
            cache.insert(i, vec![i as f32; 4]).await.unwrap();
        }
        assert!(cache.insert(1, vec![9.0; 8]).await.is_err());
        assert!(cache.insert(2, vec![9.0; 2]).await.is_err());
        for i in 0..4u32 {
            assert_eq!(cache.get(i).await.unwrap(), vec![i as f32; 4]);
        }
        let mut short = vec![0f32; 3];
        assert!(cache.get_into(0, &mut short).await.is_err());
    }

    /// The memory tiers are exclusive: promotion moves the row up rather
    /// than copying it, so the two tiers together hold `gpu + cpu` distinct
    /// rows and a working set of that size never reaches NVMe.
    #[tokio::test]
    async fn memory_tiers_hold_disjoint_rows() {
        let dir = tempfile::tempdir().unwrap();
        let config = config(dir.path(), 2, 2, 4);
        let cache = FeatureCache::new(config).await.unwrap();
        for i in 0..4u32 {
            cache.insert(i, vec![i as f32; 4]).await.unwrap();
        }
        for _ in 0..3 {
            for i in 0..4u32 {
                assert_eq!(cache.get(i).await.unwrap(), vec![i as f32; 4]);
            }
            let batch = cache.get_batch(&[3, 1, 2, 0]).await.unwrap();
            for (row, n) in batch.as_chunks::<4>().0.iter().zip([3u32, 1, 2, 0]) {
                assert_eq!(*row, [n as f32; 4]);
            }
        }
        let stats = cache.stats();
        assert_eq!(stats.nvme_hits, 0, "{stats:?}");
        assert!(stats.cpu_hits > 0 && stats.gpu_hits > 0, "{stats:?}");
    }

    /// The first CPU-tier hit serves the row in place; the second moves it
    /// to the GPU tier.
    #[tokio::test]
    async fn a_warm_row_moves_up_on_its_second_hit() {
        let dir = tempfile::tempdir().unwrap();
        let cache = FeatureCache::new(config(dir.path(), 1, 4, 4))
            .await
            .unwrap();
        cache.insert(0, vec![0.0; 4]).await.unwrap();
        cache.insert(1, vec![1.0; 4]).await.unwrap();
        for (want_gpu, want_cpu) in [(0, 1), (0, 2), (1, 2)] {
            assert_eq!(cache.get(0).await.unwrap(), vec![0.0; 4]);
            let stats = cache.stats();
            assert_eq!((stats.gpu_hits, stats.cpu_hits), (want_gpu, want_cpu));
        }
        assert_eq!(cache.get(1).await.unwrap(), vec![1.0; 4]);
        assert_eq!(cache.stats().cpu_hits, 3, "the displaced row moved down");
    }

    /// A tier with no room holds nothing, and rows are served from the rest.
    #[tokio::test]
    async fn zero_capacity_tiers_still_serve() {
        for (gpu, cpu) in [(0, 2), (2, 0), (0, 0)] {
            let dir = tempfile::tempdir().unwrap();
            let cache = FeatureCache::new(config(dir.path(), gpu, cpu, 4))
                .await
                .unwrap();
            for i in 0..4u32 {
                cache.insert(i, vec![i as f32; 4]).await.unwrap();
            }
            for _ in 0..3 {
                let batch = cache.get_batch(&[3, 0, 1, 2]).await.unwrap();
                for (row, n) in batch.as_chunks::<4>().0.iter().zip([3u32, 0, 1, 2]) {
                    assert_eq!(*row, [n as f32; 4], "gpu {gpu} cpu {cpu}");
                }
            }
        }
    }

    /// Promotion moves the row the CPU tier holds, not a copy a reader took
    /// before an insert replaced it, and does nothing once the row has left.
    #[tokio::test]
    async fn promotion_never_restores_a_replaced_row() {
        let dir = tempfile::tempdir().unwrap();
        let cache = FeatureCache::new(config(dir.path(), 1, 4, 4))
            .await
            .unwrap();
        cache.insert(0, vec![1.0; 4]).await.unwrap();
        cache.insert(1, vec![9.0; 4]).await.unwrap();
        // Node 0 sits in the CPU tier; a reader has decided to promote it.
        cache.insert(0, vec![2.0; 4]).await.unwrap();
        cache.tiers.promote(&[0]);
        assert_eq!(cache.get(0).await.unwrap(), vec![2.0; 4]);
    }

    /// Rows replaced while readers hit every tier: the writer always reads
    /// back what it wrote, and nobody sees part of one row and part of
    /// another.
    #[tokio::test(flavor = "multi_thread", worker_threads = 6)]
    async fn replaced_rows_are_never_stale_or_torn() {
        const DIM: usize = 700;
        let dir = tempfile::tempdir().unwrap();
        let cache = Arc::new(
            FeatureCache::new(config(dir.path(), 1, 1, DIM))
                .await
                .unwrap(),
        );
        for n in 0..4 {
            cache.insert(n, vec![0.0; DIM]).await.unwrap();
        }
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let readers: Vec<_> = (0..4u32)
            .map(|r| {
                let (cache, stop) = (Arc::clone(&cache), Arc::clone(&stop));
                tokio::spawn(async move {
                    while !stop.load(Ordering::Relaxed) {
                        let batch = cache.get_batch(&[r, (r + 1) % 4]).await.unwrap();
                        for row in batch.as_chunks::<DIM>().0 {
                            assert!(row.iter().all(|&v| v == row[0]), "torn row");
                        }
                    }
                })
            })
            .collect();
        let start = std::time::Instant::now();
        let mut value = 0u32;
        while start.elapsed() < std::time::Duration::from_secs(2) {
            value += 1;
            for n in 0..2 {
                cache.insert(n, vec![value as f32; DIM]).await.unwrap();
                let got = cache.get(n).await.unwrap()[0];
                assert_eq!(got, value as f32, "node {n} read back an older row");
            }
        }
        stop.store(true, Ordering::Relaxed);
        for r in readers {
            r.await.unwrap();
        }
    }

    /// An insert that cannot be stored errors and leaves no trace of either
    /// row in memory, where an eviction would later lose it.
    #[tokio::test]
    async fn a_failed_insert_leaves_the_node_absent() {
        let dir = tempfile::tempdir().unwrap();
        let mut cache = FeatureCache::new(config(dir.path(), 2, 2, 4))
            .await
            .unwrap();
        cache.insert(0, vec![0.0; 4]).await.unwrap();
        cache.insert(1, vec![1.0; 4]).await.unwrap();
        Arc::get_mut(&mut cache.tiers).unwrap().nvme.break_writes();
        assert!(cache.insert(0, vec![9.0; 4]).await.is_err());
        assert!(cache.get(0).await.is_err());
        assert_eq!(cache.get(1).await.unwrap(), vec![1.0; 4]);
    }

    #[tokio::test]
    async fn summary_reports_every_tier() {
        let dir = tempfile::tempdir().unwrap();
        let cache = FeatureCache::new(config(dir.path(), 1, 3, 4))
            .await
            .unwrap();
        cache.insert(0, vec![0.0; 4]).await.unwrap();
        cache.insert(1, vec![1.0; 4]).await.unwrap();
        cache.get_batch(&[0, 1, 1]).await.unwrap();
        let text = cache.summary();
        for line in [
            "3 requests",
            "GPU hits                2 (66.67%)",
            "CPU hits                1 (33.33%)",
            "Evictions               1",
            "GPU rows                1 / 1",
            "CPU rows                1 / 3",
        ] {
            assert!(text.contains(line), "{line:?} missing from:\n{text}");
        }
    }

    #[tokio::test]
    async fn absent_node_is_a_miss_error() {
        let dir = tempfile::tempdir().unwrap();
        let config = config(dir.path(), 2, 2, 4);
        let cache = FeatureCache::new(config).await.unwrap();
        assert!(cache.get(999).await.is_err());
        assert_eq!(cache.stats().misses, 1);
    }

    #[tokio::test]
    async fn test_pinned_hits_tracked() {
        let dir = tempfile::tempdir().unwrap();

        let mut warmup = AHashMap::new();
        warmup.insert(0_u32, 100);

        let config = FeatureCacheConfig {
            warmup_frequencies: Some(Arc::new(warmup)),
            pin_ratio: 1.0,
            ..config(dir.path(), 5, 5, 4)
        };

        let cache = FeatureCache::new(config).await.unwrap();
        cache.insert(0, vec![0.0; 4]).await.unwrap();

        // Access pinned node
        let _ = cache.get(0).await.unwrap();
        let _ = cache.get(0).await.unwrap();

        let stats = cache.stats();
        assert_eq!(stats.pinned_hits, 2);
    }

    /// The compressed backing tier makes the cache a complete feature
    /// source: nodes that were never inserted (so live in no memory tier
    /// and were never spilled to NVMe) still resolve.
    #[cfg(feature = "zstd-tier")]
    #[tokio::test]
    async fn cold_store_serves_nodes_no_other_tier_has() {
        let dir = tempfile::tempdir().unwrap();
        let store_path = dir.path().join("features.bin");
        let (num_nodes, dim) = (1000usize, 8usize);
        let features: Vec<f32> = (0..num_nodes * dim).map(|i| i as f32 * 0.5).collect();
        crate::features::save_features(&store_path, features.clone(), num_nodes, dim).unwrap();

        let config = FeatureCacheConfig {
            cold_store_path: Some(store_path),
            ..config(dir.path().join("spill"), 4, 8, dim)
        };
        let cache = FeatureCache::new(config).await.unwrap();

        // Nothing was ever inserted: without the backing tier these error.
        let node = 900u32;
        let got = cache.get(node).await.unwrap();
        assert_eq!(
            got,
            &features[node as usize * dim..(node as usize + 1) * dim]
        );
        assert_eq!(cache.stats().cold_hits, 1);

        // The CPU tier kept it, so the re-read is a memory hit, not another
        // decompression.
        let again = cache.get(node).await.unwrap();
        assert_eq!(again, got);
        assert_eq!(cache.stats().cold_hits, 1);

        // A batch spanning distinct blocks resolves in one gather.
        let nodes: Vec<u32> = vec![1, 300, 700, 999, 300];
        let batch = cache.get_batch(&nodes).await.unwrap();
        for (i, &n) in nodes.iter().enumerate() {
            assert_eq!(
                batch[i * dim..(i + 1) * dim],
                features[n as usize * dim..(n as usize + 1) * dim],
                "node {n} at position {i}"
            );
        }

        // Out of range stays an error rather than a silent zero row.
        assert!(cache.get(num_nodes as u32).await.is_err());
    }

    /// Configuring a cold store whose dimension disagrees with the cache
    /// is caught at construction, not at first read.
    #[cfg(feature = "zstd-tier")]
    #[tokio::test]
    async fn cold_store_dim_mismatch_fails_construction() {
        let dir = tempfile::tempdir().unwrap();
        let store_path = dir.path().join("features.bin");
        crate::features::save_features(&store_path, vec![0.0; 100 * 8], 100, 8).unwrap();

        let config = FeatureCacheConfig {
            cold_store_path: Some(store_path),
            ..config(dir.path().join("spill"), 8, 8, 16)
        };
        let err = match FeatureCache::new(config).await {
            Ok(_) => panic!("a dimension mismatch must fail construction"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("feature_dim"), "unexpected error: {err}");
    }
}
