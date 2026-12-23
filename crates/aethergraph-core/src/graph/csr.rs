//! Compressed Sparse Row (CSR) graph representation optimized for GNN neighborhood sampling.
//!
//! CSR format stores a graph using two arrays:
//! - `offsets`: offsets[i] = start index in `edges` array for node i's neighbors
//! - `edges`: flat array of all destination nodes, grouped by source
//!
//! This layout provides O(1) access to any node's neighbor list and excellent cache locality.
//!
//! [`Csr`] is the general form, whose rows and destinations may be two id
//! spaces (one relation of a heterogeneous graph). [`Graph`] is a `Csr`
//! over a single id space, which is what sampling, reordering and the graph
//! file formats work on.

use super::build::{self, EdgeList};
use crate::internal::mmap::CsrLayout;
use anyhow::Result;
use memmap2::Mmap;
use rayon::prelude::*;
use std::ops::{Deref, Range};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use tracing::trace;

/// Node ID type. u32 supports graphs up to 4 billion nodes.
pub type NodeId = u32;

/// Edge offset type. u64 supports graphs with up to 18 quintillion edges.
pub type EdgeOffset = u64;

/// Largest node count a graph may declare.
///
/// Node ids are `u32`; `u32::MAX` itself is never a valid id, so code that
/// walks ids can use it as a sentinel and `0..num_nodes as NodeId` never
/// wraps.
pub const MAX_NODES: usize = u32::MAX as usize;

/// Element count above which scans and fills fan out across rayon.
pub(super) const PARALLEL_EDGES: usize = 100_000;

/// Edge timestamps that cannot be attached to a graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimestampError {
    /// The array length is not the graph's edge count.
    LengthMismatch { got: usize, expected: usize },
    /// The timestamp at this edge position is NaN, which has no order.
    NotANumber { edge: usize },
}

impl std::fmt::Display for TimestampError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LengthMismatch { got, expected } => {
                write!(f, "timestamps length {got} != num_edges {expected}")
            }
            Self::NotANumber { edge } => write!(f, "timestamp of edge {edge} is NaN"),
        }
    }
}

impl std::error::Error for TimestampError {}

/// How much of a graph's structure has been proven. Ordered: each level
/// implies every level below it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GraphValidationMode {
    /// Array lengths and the first/last offsets. Neighbor lookups stay
    /// memory-safe on a corrupt body (a bad offset pair reads as an empty
    /// list), but degrees and neighbor lists are then unspecified.
    HeaderOnly,
    /// Also monotone offsets: every node's neighbor range lies inside the
    /// edge array and the ranges tile it exactly.
    OffsetsOnly,
    /// Also every destination below [`Csr::num_dst_nodes`], every weight
    /// finite and non-negative, and no NaN timestamp.
    Full,
}

impl GraphValidationMode {
    const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::HeaderOnly,
            1 => Self::OffsetsOnly,
            _ => Self::Full,
        }
    }
}

/// Monotone proof level. Graph data is immutable, so a raised level stays
/// true; clones carry the level they were taken at.
#[derive(Debug)]
struct Proof(AtomicU8);

impl Proof {
    fn new(mode: GraphValidationMode) -> Self {
        Self(AtomicU8::new(mode as u8))
    }

    fn get(&self) -> GraphValidationMode {
        GraphValidationMode::from_u8(self.0.load(Ordering::Relaxed))
    }

    fn raise(&self, mode: GraphValidationMode) {
        self.0.fetch_max(mode as u8, Ordering::Relaxed);
    }
}

impl Clone for Proof {
    fn clone(&self) -> Self {
        Self::new(self.get())
    }
}

/// One typed CSR array, in memory or in a file mapping.
///
/// The pointer is resolved once, at construction, so reading the array costs
/// the same wherever it lives.
#[derive(Debug, Clone)]
pub(crate) struct Section<T> {
    ptr: *const T,
    len: usize,
    owner: Owner<T>,
}

/// Keeps a [`Section`]'s memory alive and unchanged.
///
/// Owned arrays are `Arc<Vec<_>>`: wrapping a filled `Vec` is free, where
/// `Arc<[_]>::from(vec)` would allocate and copy the whole array.
#[derive(Debug, Clone)]
enum Owner<T> {
    Memory {
        _array: Arc<Vec<T>>,
    },
    /// Read-only.
    File {
        _map: Arc<Mmap>,
    },
}

// SAFETY: a `Section` is a shared, read-only view of memory its `Arc` owner
// keeps alive, so it moves between threads as `&[T]` and `Arc<Vec<T>>` do.
unsafe impl<T: Send + Sync> Send for Section<T> {}
// SAFETY: as for `Send`; no method mutates through the pointer.
unsafe impl<T: Send + Sync> Sync for Section<T> {}

impl<T> Section<T> {
    fn is_mapped(&self) -> bool {
        matches!(self.owner, Owner::File { .. })
    }
}

impl<T: bytemuck::Pod> Section<T> {
    /// View `range` of `map` as a typed array.
    fn mapped(map: &Arc<Mmap>, range: Range<usize>) -> Result<Self> {
        let bytes = map.get(range.clone()).ok_or_else(|| {
            anyhow::anyhow!(
                "byte range {range:?} lies outside the {}-byte mapping",
                map.len()
            )
        })?;
        let array: &[T] = bytemuck::try_cast_slice(bytes).map_err(|e| {
            anyhow::anyhow!(
                "byte range {range:?} is not an array of {}: {e}",
                std::any::type_name::<T>()
            )
        })?;
        Ok(Self {
            ptr: array.as_ptr(),
            len: array.len(),
            owner: Owner::File {
                _map: Arc::clone(map),
            },
        })
    }
}

impl<T> From<Vec<T>> for Section<T> {
    fn from(array: Vec<T>) -> Self {
        let array = Arc::new(array);
        Self {
            ptr: array.as_ptr(),
            len: array.len(),
            owner: Owner::Memory { _array: array },
        }
    }
}

impl<T> Deref for Section<T> {
    type Target = [T];

    #[inline(always)]
    fn deref(&self) -> &[T] {
        // SAFETY: both constructors take `ptr` and `len` from a valid slice
        // of memory that `owner` keeps alive and nothing mutates.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

/// Smallest array worth a huge-page hint: one 2 MiB page.
const HUGEPAGE_HINT_MIN_BYTES: usize = 2 << 20;

fn hint_hugepage<T>(slice: &[T]) {
    let bytes = std::mem::size_of_val(slice);
    if bytes >= HUGEPAGE_HINT_MIN_BYTES {
        crate::internal::hint::advise_hugepage(slice.as_ptr().cast::<u8>(), bytes);
    }
}

/// A zero-filled array for `len` elements with the huge-page hint issued
/// before any page is touched.
///
/// `vec![0; n]` is a zeroed allocation, so a large array arrives as
/// untouched lazily-zeroed pages; advising then lets the first-touch faults
/// of the fill that follows take huge pages directly. Hinting a filled
/// array only queues it for khugepaged.
pub(crate) fn alloc_hinted<T: bytemuck::Zeroable + Clone>(len: usize) -> Vec<T> {
    let v = vec![T::zeroed(); len];
    hint_hugepage(&v);
    v
}

/// Shape every CSR satisfies, whatever its proof level. O(1).
pub(crate) fn check_offsets_shape(offsets: &[EdgeOffset], num_edges: usize) -> Result<()> {
    let (Some(&first), Some(&last)) = (offsets.first(), offsets.last()) else {
        anyhow::bail!("offsets array is empty; it needs num_nodes + 1 entries");
    };
    anyhow::ensure!(
        offsets.len() - 1 <= MAX_NODES,
        "num_nodes {} exceeds the u32 node-id limit {MAX_NODES}",
        offsets.len() - 1
    );
    anyhow::ensure!(first == 0, "first offset should be 0, got {first}");
    anyhow::ensure!(
        last == num_edges as EdgeOffset,
        "last offset {last} should equal num_edges {num_edges}"
    );
    Ok(())
}

/// Elements per scan task. Each task runs a branch-free loop over a whole
/// chunk, so it vectorizes; early exit happens between chunks.
const SCAN_CHUNK: usize = 1 << 16;

/// Index of the first of `chunks` chunks for which `bad` holds.
fn first_bad_chunk(chunks: usize, bad: impl Fn(usize) -> bool + Send + Sync) -> Option<usize> {
    if chunks > 1 {
        (0..chunks).into_par_iter().position_first(bad)
    } else {
        (0..chunks).position(bad)
    }
}

pub(crate) fn check_monotone(offsets: &[EdgeOffset]) -> Result<()> {
    let pairs = offsets.len().saturating_sub(1);
    // Chunks of pairs overlap by the one offset they share.
    let chunk = |c: usize| &offsets[c * SCAN_CHUNK..((c + 1) * SCAN_CHUNK).min(pairs) + 1];
    let bad = first_bad_chunk(pairs.div_ceil(SCAN_CHUNK), |c| {
        !chunk(c).windows(2).fold(true, |ok, w| ok & (w[0] <= w[1]))
    });
    if let Some(c) = bad {
        let i = c * SCAN_CHUNK + chunk(c).windows(2).position(|w| w[0] > w[1]).unwrap_or(0);
        anyhow::bail!(
            "offsets not monotonic at index {}: {} < {}",
            i + 1,
            offsets[i + 1],
            offsets[i]
        );
    }
    Ok(())
}

/// Index of the first element failing `ok`.
///
/// `ahead` queues readahead for each chunk first: a mapping advised for
/// random access otherwise faults a sequential scan in page by page.
fn first_failing<T: Copy + Sync>(
    data: &[T],
    ahead: bool,
    ok: impl Fn(T) -> bool + Send + Sync,
) -> Option<usize> {
    let chunk = |c: usize| &data[c * SCAN_CHUNK..((c + 1) * SCAN_CHUNK).min(data.len())];
    let c = first_bad_chunk(data.len().div_ceil(SCAN_CHUNK), |c| {
        let part = chunk(c);
        if ahead {
            crate::internal::hint::prefetch_mmap_range(
                part.as_ptr().cast(),
                std::mem::size_of_val(part),
            );
        }
        !part.iter().fold(true, |all, &v| all & ok(v))
    })?;
    Some(c * SCAN_CHUNK + chunk(c).iter().position(|&v| !ok(v))?)
}

fn check_destinations(edges: &Section<NodeId>, bound: usize) -> Result<()> {
    match first_failing(edges, edges.is_mapped(), |d| (d as usize) < bound) {
        Some(i) => anyhow::bail!(
            "edge destination {} at edge {i} out of range [0, {bound})",
            edges[i]
        ),
        None => Ok(()),
    }
}

/// Weights are sampling probabilities: finite and non-negative.
pub(super) fn check_weights(weights: &[f32], ahead: bool) -> Result<()> {
    match first_failing(weights, ahead, |w| (0.0..=f32::MAX).contains(&w)) {
        Some(i) => anyhow::bail!(
            "weight {} of edge {i} is not a finite non-negative number",
            weights[i]
        ),
        None => Ok(()),
    }
}

/// Position of the first NaN timestamp.
pub(super) fn first_nan(timestamps: &[f64], ahead: bool) -> Option<usize> {
    first_failing(timestamps, ahead, |t| !t.is_nan())
}

/// View a `u64` array as atomics for a parallel counting pass.
pub(super) fn as_atomic(slice: &mut [u64]) -> &[AtomicU64] {
    const {
        assert!(std::mem::align_of::<AtomicU64>() == std::mem::align_of::<u64>());
        assert!(std::mem::size_of::<AtomicU64>() == std::mem::size_of::<u64>());
    };
    // SAFETY: AtomicU64 has u64's size and bit validity, and the const
    // assertion above pins its alignment to u64's on this target. The
    // exclusive borrow means no non-atomic access overlaps the view.
    unsafe { &*(std::ptr::from_mut::<[u64]>(slice) as *const [AtomicU64]) }
}

/// Fill `out` row by row in parallel. `row_offsets` (monotone, first 0,
/// last `out.len()`) partitions `out` into one slice per row, and
/// `fill(row, slice)` writes row `row`'s slice.
///
/// Rows are grouped into contiguous chunks, and `out` is split into one
/// disjoint `&mut` subslice per chunk before the parallel pass, so each task
/// owns its output outright.
pub(super) fn par_fill_rows<T: Send>(
    out: &mut [T],
    row_offsets: &[EdgeOffset],
    fill: impl Fn(usize, &mut [T]) + Sync,
) {
    const ROWS_PER_CHUNK: usize = 4096;
    let rows = row_offsets.len().saturating_sub(1);
    assert_eq!(
        row_offsets.last().copied().unwrap_or(0),
        out.len() as EdgeOffset,
        "row offsets must span the output"
    );
    let mut chunks = Vec::with_capacity(rows.div_ceil(ROWS_PER_CHUNK));
    let mut rest = out;
    let mut start = 0;
    while start < rows {
        let end = (start + ROWS_PER_CHUNK).min(rows);
        let len = (row_offsets[end] - row_offsets[start]) as usize;
        let (head, tail) = std::mem::take(&mut rest).split_at_mut(len);
        chunks.push((start, end, head));
        rest = tail;
        start = end;
    }
    chunks.into_par_iter().for_each(|(start, end, chunk)| {
        let base = row_offsets[start];
        for row in start..end {
            let lo = (row_offsets[row] - base) as usize;
            let hi = (row_offsets[row + 1] - base) as usize;
            fill(row, &mut chunk[lo..hi]);
        }
    });
}

/// The canonical guarded neighbor-range lookup over hoisted CSR arrays.
///
/// Every neighbor accessor — [`Csr::neighbors`], [`Csr::degree`], and
/// the sampler hop loops via [`CsrView`] — routes through this one
/// function, so an out-of-range node or a corrupt offset pair on an
/// unproven graph yields an empty range everywhere, with identical
/// semantics.
#[inline(always)]
fn neighbor_range_guarded(
    offsets: &[EdgeOffset],
    num_nodes: usize,
    num_edges: usize,
    node: NodeId,
) -> Range<usize> {
    let idx = node as usize;
    if idx >= num_nodes {
        return 0..0;
    }
    // Safe indexing: bounds are verified by construction (offsets.len() == num_nodes + 1)
    let start = offsets[idx] as usize;
    let end = offsets[idx + 1] as usize;
    if start > end || end > num_edges {
        return 0..0;
    }
    start..end
}

/// Borrowed CSR view with the storage dispatch already resolved.
///
/// The sampler hop loops hoist one view per call (per edge type for the
/// hetero sampler) so the per-node inner loop indexes raw slices with no
/// per-access storage `match`, while the neighbor-range guard stays the
/// single canonical one shared with [`Csr::neighbors`].
#[derive(Clone, Copy)]
pub struct CsrView<'a> {
    offsets: &'a [EdgeOffset],
    edges: &'a [NodeId],
    num_nodes: usize,
    num_edges: usize,
}

impl<'a> CsrView<'a> {
    /// Number of nodes covered by the view.
    #[inline(always)]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// The hoisted offsets array (`num_nodes + 1` entries) — exposed for
    /// software prefetch of upcoming offset words.
    #[inline(always)]
    pub fn offsets(&self) -> &'a [EdgeOffset] {
        self.offsets
    }

    /// The hoisted edges array — exposed for software prefetch of upcoming
    /// neighbor lines and for slicing a [`CsrView::neighbor_range`].
    #[inline(always)]
    pub fn edges(&self) -> &'a [NodeId] {
        self.edges
    }

    /// Guarded neighbor range for `node`; empty for out-of-range nodes or
    /// corrupt offsets. Semantics identical to [`Csr::neighbors`].
    #[inline(always)]
    pub fn neighbor_range(&self, node: NodeId) -> Range<usize> {
        neighbor_range_guarded(self.offsets, self.num_nodes, self.num_edges, node)
    }

    /// Guarded neighbor slice for `node`; empty for out-of-range nodes or
    /// corrupt offsets. Semantics identical to [`Csr::neighbors`].
    #[inline(always)]
    pub fn neighbors(&self, node: NodeId) -> &'a [NodeId] {
        &self.edges[self.neighbor_range(node)]
    }
}

/// Adjacency from `num_nodes` rows into `num_dst_nodes` destinations, which
/// may be a different id space.
///
/// Every value satisfies the shape invariant — `offsets.len() == num_nodes +
/// 1`, `offsets[0] == 0`, `offsets[num_nodes] == num_edges`, every per-edge
/// array of length `num_edges`, both id spaces within [`MAX_NODES`].
/// Stronger invariants are recorded as a [`GraphValidationMode`] proof level
/// (see [`Csr::validated`]).
#[derive(Debug, Clone)]
pub struct Csr {
    /// `offsets.len() - 1` and `edges.len()`, kept inline for the hot path.
    num_nodes: usize,
    num_edges: usize,
    /// Size of the destination id space.
    num_dst_nodes: usize,
    offsets: Section<EdgeOffset>,
    edges: Section<NodeId>,
    weights: Option<Section<f32>>,
    /// Used for temporal sampling: only edges with timestamp < seed time are
    /// eligible.
    timestamps: Option<Section<f64>>,
    /// Strongest validation level this value has passed.
    proof: Proof,
}

/// The arrays a [`Csr`] is assembled from.
pub(crate) struct CsrParts {
    pub(crate) num_dst_nodes: usize,
    pub(crate) offsets: Section<EdgeOffset>,
    pub(crate) edges: Section<NodeId>,
    pub(crate) weights: Option<Section<f32>>,
    pub(crate) timestamps: Option<Section<f64>>,
}

impl CsrParts {
    /// Check the shape, then assemble a CSR proven up to `mode`.
    pub(crate) fn validate(self, mode: GraphValidationMode) -> Result<Csr> {
        let num_edges = self.edges.len();
        check_offsets_shape(&self.offsets, num_edges)?;
        anyhow::ensure!(
            self.num_dst_nodes <= MAX_NODES,
            "destination id space {} exceeds the u32 node-id limit {MAX_NODES}",
            self.num_dst_nodes
        );
        for (name, len) in [
            ("weights", self.weights.as_ref().map(|w| w.len())),
            ("timestamps", self.timestamps.as_ref().map(|t| t.len())),
        ] {
            anyhow::ensure!(
                len.is_none_or(|l| l == num_edges),
                "{name} length doesn't match num_edges {num_edges}"
            );
        }
        let csr = self.assemble(GraphValidationMode::HeaderOnly);
        csr.validate_with_mode(mode)?;
        Ok(csr)
    }

    /// Assemble a CSR from arrays whose construction proves every invariant
    /// (a builder, or a rearrangement of a `Full` CSR).
    pub(super) fn trusted(self) -> Csr {
        let csr = self.assemble(GraphValidationMode::Full);
        debug_assert!(check_offsets_shape(&csr.offsets, csr.num_edges).is_ok());
        csr
    }

    fn assemble(self, proven: GraphValidationMode) -> Csr {
        Csr {
            num_nodes: self.offsets.len() - 1,
            num_edges: self.edges.len(),
            num_dst_nodes: self.num_dst_nodes,
            offsets: self.offsets,
            edges: self.edges,
            weights: self.weights,
            timestamps: self.timestamps,
            proof: Proof::new(proven),
        }
    }
}

impl Csr {
    /// View the arrays at `layout` in `map`, proven up to `mode`.
    pub(crate) fn from_mapped(
        map: &Arc<Mmap>,
        layout: &CsrLayout,
        num_dst_nodes: usize,
        mode: GraphValidationMode,
    ) -> Result<Self> {
        CsrParts {
            num_dst_nodes,
            offsets: Section::mapped(map, layout.offsets())?,
            edges: Section::mapped(map, layout.edges())?,
            weights: layout
                .weights()
                .map(|r| Section::mapped(map, r))
                .transpose()?,
            timestamps: layout
                .timestamps()
                .map(|r| Section::mapped(map, r))
                .transpose()?,
        }
        .validate(mode)
    }

    /// Returns the number of nodes in the graph (CSR rows).
    #[inline(always)]
    pub const fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Size of the destination id space: once `Full`-validated, every edge
    /// destination is below it.
    #[inline(always)]
    pub const fn num_dst_nodes(&self) -> usize {
        self.num_dst_nodes
    }

    /// Returns the number of edges in the graph.
    #[inline(always)]
    pub const fn num_edges(&self) -> usize {
        self.num_edges
    }

    /// Strongest validation level this graph has passed.
    ///
    /// At `Full`, every destination is below [`Self::num_dst_nodes`] and
    /// every weight is finite and non-negative, so consumers need no
    /// per-edge check. [`Self::validate_with_mode`] raises the level (once
    /// per graph value) when a caller needs more.
    #[inline(always)]
    pub fn validated(&self) -> GraphValidationMode {
        self.proof.get()
    }

    /// Returns the degree (number of outgoing edges) of a node — always
    /// `self.neighbors(node).len()`.
    ///
    /// # Performance
    /// O(1) - single array lookup.
    #[inline(always)]
    pub fn degree(&self, node: NodeId) -> usize {
        self.neighbor_range(node).len()
    }

    /// Returns the degree of every node in one pass over the offsets array.
    ///
    /// Equivalent to calling [`Csr::degree`] for each node in
    /// `0..num_nodes`, but amortizes the per-call overhead — useful for FFI
    /// callers that would otherwise cross the boundary once per node. A
    /// degree past `u32::MAX` saturates.
    ///
    /// # Performance
    /// O(num_nodes) - a single sequential scan over the (possibly mmap'd)
    /// offsets array.
    pub fn degrees(&self) -> Vec<u32> {
        let num_edges = self.num_edges as EdgeOffset;
        self.offsets
            .windows(2)
            .map(|w| {
                if w[0] <= w[1] && w[1] <= num_edges {
                    u32::try_from(w[1] - w[0]).unwrap_or(u32::MAX)
                } else {
                    0
                }
            })
            .collect()
    }

    /// Returns the degree of each node in `nodes`, in input order.
    ///
    /// Unlike [`Self::degrees`], this touches only the requested nodes —
    /// the right shape for a sampling frontier or any batch of scattered
    /// IDs, where materializing all `num_nodes` degrees would dominate the
    /// work. The offsets lookups are a hardware gather where the CPU
    /// supports one, so the batch's cache misses overlap instead of
    /// serializing.
    ///
    /// Out-of-range nodes report degree 0, matching [`Self::degree`].
    pub fn degrees_of(&self, nodes: &[NodeId]) -> Vec<u32> {
        if self.validated() < GraphValidationMode::OffsetsOnly {
            // The gather reads raw offset pairs; without monotone offsets
            // it could disagree with the guarded `degree`.
            return nodes
                .iter()
                .map(|&n| u32::try_from(self.degree(n)).unwrap_or(u32::MAX))
                .collect();
        }
        let mut out = vec![0u32; nodes.len()];
        crate::internal::simd::gather_degrees(&self.offsets, nodes, &mut out);
        out
    }

    /// Returns the neighbor IDs for a given node as a slice.
    ///
    /// # Performance
    /// O(1) - just a slice lookup, no allocations.
    #[inline(always)]
    pub fn neighbors(&self, node: NodeId) -> &[NodeId] {
        &self.edges[self.neighbor_range(node)]
    }

    /// Returns the neighbor range for a node in the edges array.
    #[inline(always)]
    fn neighbor_range(&self, node: NodeId) -> Range<usize> {
        neighbor_range_guarded(&self.offsets, self.num_nodes, self.num_edges, node)
    }

    /// Returns a borrowed [`CsrView`] with the storage dispatch resolved
    /// once, for loops that access many nodes' neighbor lists.
    #[inline(always)]
    pub fn csr_view(&self) -> CsrView<'_> {
        CsrView {
            offsets: &self.offsets,
            edges: &self.edges,
            num_nodes: self.num_nodes,
            num_edges: self.num_edges,
        }
    }

    /// Returns the starting edge offset for a node (for computing global edge IDs).
    #[inline(always)]
    pub fn edge_offset(&self, node: NodeId) -> EdgeOffset {
        let idx = node as usize;
        if idx >= self.num_nodes {
            return 0;
        }
        self.offsets[idx]
    }

    /// Returns edge weights for a node's neighbors, if weights are available.
    #[inline(always)]
    pub fn neighbor_weights(&self, node: NodeId) -> Option<&[f32]> {
        self.weights().map(|w| &w[self.neighbor_range(node)])
    }

    /// Returns edge timestamps for a node's neighbors, if timestamps are set.
    #[inline(always)]
    pub fn neighbor_timestamps(&self, node: NodeId) -> Option<&[f64]> {
        self.timestamps().map(|ts| &ts[self.neighbor_range(node)])
    }

    /// Returns the full timestamps array, if set.
    #[inline(always)]
    pub fn timestamps(&self) -> Option<&[f64]> {
        self.timestamps.as_deref()
    }

    /// Returns whether timestamps are available.
    #[inline(always)]
    pub fn has_timestamps(&self) -> bool {
        self.timestamps.is_some()
    }

    /// Attach edge timestamps in CSR order: entry `i` belongs to
    /// [`Self::edges`]`[i]`, which is not the order edges were passed to a
    /// builder. Timestamps in input order go in the [`EdgeList`] instead.
    pub fn set_timestamps(&mut self, timestamps: Vec<f64>) -> Result<(), TimestampError> {
        if timestamps.len() != self.num_edges {
            return Err(TimestampError::LengthMismatch {
                got: timestamps.len(),
                expected: self.num_edges,
            });
        }
        if let Some(edge) = first_nan(&timestamps, false) {
            return Err(TimestampError::NotANumber { edge });
        }
        self.timestamps = Some(timestamps.into());
        Ok(())
    }

    /// Returns an iterator over (neighbor_id, optional_weight) pairs for a node.
    #[inline]
    pub fn neighbors_with_weights(
        &self,
        node: NodeId,
    ) -> impl Iterator<Item = (NodeId, Option<f32>)> + '_ {
        let neighbors = self.neighbors(node);
        let weights = self.neighbor_weights(node);

        neighbors.iter().enumerate().map(move |(i, &neighbor)| {
            let weight = weights.map(|w| w[i]);
            (neighbor, weight)
        })
    }

    /// Returns raw access to offsets array (for zero-copy serialization).
    #[inline(always)]
    pub fn offsets(&self) -> &[EdgeOffset] {
        &self.offsets
    }

    /// Returns raw access to edges array (for zero-copy serialization).
    #[inline(always)]
    pub fn edges(&self) -> &[NodeId] {
        &self.edges
    }

    /// Returns raw access to weights array (for zero-copy serialization).
    #[inline(always)]
    pub fn weights(&self) -> Option<&[f32]> {
        self.weights.as_deref()
    }

    /// Validates every graph invariant (`Full`).
    ///
    /// # Performance
    /// O(1) once the graph is `Full`-validated; otherwise one parallel pass
    /// over whatever is not yet proven.
    pub fn validate(&self) -> Result<()> {
        self.validate_with_mode(GraphValidationMode::Full)
    }

    /// Proves the graph up to `mode`, recording the result so a later call
    /// at or below the proven level returns immediately. Only the levels
    /// above the current proof are checked.
    pub fn validate_with_mode(&self, mode: GraphValidationMode) -> Result<()> {
        let proven = self.proof.get();
        if proven >= mode {
            return Ok(());
        }
        trace!(?proven, ?mode, "Validating graph structure");
        if proven < GraphValidationMode::OffsetsOnly {
            check_monotone(&self.offsets)?;
            self.proof.raise(GraphValidationMode::OffsetsOnly);
        }
        if mode == GraphValidationMode::Full {
            check_destinations(&self.edges, self.num_dst_nodes)?;
            if let Some(weights) = &self.weights {
                check_weights(weights, weights.is_mapped())?;
            }
            if let Some(ts) = &self.timestamps
                && let Some(edge) = first_nan(ts, ts.is_mapped())
            {
                return Err(TimestampError::NotANumber { edge }.into());
            }
            self.proof.raise(GraphValidationMode::Full);
        }
        Ok(())
    }

    /// Reverse every edge: `rows` rows, one per destination, listing sources
    /// in ascending order. Weights and timestamps move with their edges.
    ///
    /// Every destination must be below `rows`, and every non-empty row of
    /// `self` below `num_dst_nodes`.
    pub(super) fn transpose(&self, rows: usize, num_dst_nodes: usize) -> Self {
        build::transpose(self, rows, num_dst_nodes)
    }

    /// Reverse every edge of a `Full` CSR, leaving out weights and
    /// timestamps.
    pub(super) fn transpose_topology(&self) -> Self {
        build::transpose_topology(self)
    }

    /// Returns statistics about the graph structure.
    ///
    /// # Performance
    /// One scan over the offsets array, parallel for large graphs.
    pub fn stats(&self) -> GraphStats {
        let num_edges = self.num_edges as EdgeOffset;
        let degree = |w: &[EdgeOffset]| -> u64 {
            if w[0] <= w[1] && w[1] <= num_edges {
                w[1] - w[0]
            } else {
                0
            }
        };
        let offsets = self.offsets();
        let (max_degree, degree_sum) = if self.num_nodes > SCAN_CHUNK {
            offsets
                .par_windows(2)
                .map(|w| {
                    let d = degree(w);
                    (d, d)
                })
                .reduce(|| (0, 0), |(m1, s1), (m2, s2)| (m1.max(m2), s1 + s2))
        } else {
            offsets
                .windows(2)
                .map(degree)
                .fold((0, 0), |(m, s), d| (m.max(d), s + d))
        };

        let avg_degree = if self.num_nodes > 0 {
            degree_sum as f64 / self.num_nodes as f64
        } else {
            0.0
        };

        GraphStats {
            num_nodes: self.num_nodes,
            num_edges: self.num_edges,
            max_degree: max_degree as usize,
            avg_degree,
            has_weights: self.weights.is_some(),
        }
    }
}

/// A [`Csr`] whose rows and destinations are one id space.
#[derive(Debug, Clone)]
pub struct Graph(Csr);

impl Deref for Graph {
    type Target = Csr;

    #[inline(always)]
    fn deref(&self) -> &Csr {
        &self.0
    }
}

impl From<Graph> for Csr {
    fn from(graph: Graph) -> Self {
        graph.0
    }
}

impl Graph {
    /// Create an empty placeholder graph.
    ///
    /// Used for NVMe-backed samplers where the graph is file-backed
    /// and we don't need to keep it in memory.
    pub fn empty() -> Self {
        Self::trusted(vec![0], Vec::new(), None, None)
    }

    /// Creates a graph from CSR arrays, proving every invariant — shape,
    /// monotone offsets, destinations below `num_nodes`, finite non-negative
    /// weights — before the graph exists. The result is `Full`-validated.
    ///
    /// # Arguments
    /// * `num_nodes` - Number of nodes
    /// * `offsets` - CSR offset array (length = num_nodes + 1)
    /// * `edges` - CSR edges array (destination nodes)
    /// * `weights` - Optional edge weights
    pub fn from_csr_arrays(
        num_nodes: usize,
        offsets: Vec<EdgeOffset>,
        edges: Vec<NodeId>,
        weights: Option<Vec<f32>>,
    ) -> Result<Self> {
        anyhow::ensure!(
            offsets.len() == num_nodes + 1,
            "offsets length {} should be num_nodes + 1 = {}",
            offsets.len(),
            num_nodes + 1
        );
        let graph =
            Self::from_owned_parts(offsets, edges, weights, None, GraphValidationMode::Full)?;
        // The caller filled these arrays, so the hint can only queue them
        // for khugepaged.
        hint_hugepage(graph.offsets());
        hint_hugepage(graph.edges());
        Ok(graph)
    }

    /// Assemble a graph from owned arrays, proven up to `mode`.
    pub(crate) fn from_owned_parts(
        offsets: Vec<EdgeOffset>,
        edges: Vec<NodeId>,
        weights: Option<Vec<f32>>,
        timestamps: Option<Vec<f64>>,
        mode: GraphValidationMode,
    ) -> Result<Self> {
        CsrParts {
            num_dst_nodes: offsets.len().saturating_sub(1),
            offsets: offsets.into(),
            edges: edges.into(),
            weights: weights.map(Section::from),
            timestamps: timestamps.map(Section::from),
        }
        .validate(mode)
        .map(Self)
    }

    /// Owned CSR arrays proven up to `mode`, for building deliberately
    /// under-validated graphs in tests.
    #[cfg(test)]
    pub(crate) fn from_csr_vecs(
        num_nodes: usize,
        num_dst_nodes: usize,
        offsets: Vec<EdgeOffset>,
        edges: Vec<NodeId>,
        weights: Option<Vec<f32>>,
        mode: GraphValidationMode,
    ) -> Result<Self> {
        assert_eq!((num_nodes, num_nodes + 1), (num_dst_nodes, offsets.len()));
        Self::from_owned_parts(offsets, edges, weights, None, mode)
    }

    /// Build a graph from arrays whose construction already proves every
    /// invariant.
    pub(super) fn trusted(
        offsets: Vec<EdgeOffset>,
        edges: Vec<NodeId>,
        weights: Option<Vec<f32>>,
        timestamps: Option<Vec<f64>>,
    ) -> Self {
        Self(
            CsrParts {
                num_dst_nodes: offsets.len() - 1,
                offsets: offsets.into(),
                edges: edges.into(),
                weights: weights.map(Section::from),
                timestamps: timestamps.map(Section::from),
            }
            .trusted(),
        )
    }

    /// View the arrays at `layout` in `map`, proven up to `mode`.
    pub(crate) fn from_mapped(
        map: &Arc<Mmap>,
        layout: &CsrLayout,
        mode: GraphValidationMode,
    ) -> Result<Self> {
        Csr::from_mapped(map, layout, layout.rows(), mode).map(Self)
    }

    /// Creates a new CSR graph from `(source, destination)` tuples.
    ///
    /// # Arguments
    /// * `num_nodes` - Total number of nodes
    /// * `edges` - List of (source, destination) tuples
    /// * `weights` - Optional edge weights (must match edges length if provided)
    ///
    /// # Performance
    /// Counting sort, O(V + E) time. Neighbors keep their input order within
    /// each source.
    pub fn from_edges(
        num_nodes: usize,
        edges: &[(NodeId, NodeId)],
        weights: Option<&[f32]>,
    ) -> Result<Self> {
        build::from_tuples(num_nodes, edges, weights).map(Self)
    }

    /// Creates a new CSR graph from separate source and destination arrays.
    ///
    /// Structure-of-arrays entry point for callers that already hold `src`
    /// and `dst` as parallel arrays (numpy bindings, columnar imports) — it
    /// avoids materializing an interleaved `(src, dst)` tuple copy of the
    /// whole edge list before the build.
    pub fn from_src_dst(
        num_nodes: usize,
        src: &[NodeId],
        dst: &[NodeId],
        weights: Option<&[f32]>,
    ) -> Result<Self> {
        Self::from_edge_list(num_nodes, &EdgeList::new(src, dst, weights, None)?)
    }

    /// Creates a graph from an edge list, moving its weights and timestamps
    /// with their edges. Neighbors keep their input order within each source.
    pub fn from_edge_list(num_nodes: usize, edges: &EdgeList<'_>) -> Result<Self> {
        Ok(Self(build::from_edge_list(num_nodes, num_nodes, edges)?))
    }

    /// [`Self::from_edge_list`], also returning the edge order: `order[i]`
    /// is the input index of the edge stored at CSR position `i`. Sampled
    /// edge ids are CSR positions, so per-edge input data `attr` reads as
    /// `attr[order[edge_id]]`.
    pub fn from_edge_list_with_order(
        num_nodes: usize,
        edges: &EdgeList<'_>,
    ) -> Result<(Self, Vec<u64>)> {
        let (csr, order) = build::from_edge_list_with_order(num_nodes, num_nodes, edges)?;
        Ok((Self(csr), order))
    }

    /// Creates a bipartite CSR: rows are sources in `0..num_src`,
    /// destinations lie in `0..num_dst`. The shape of one edge type in a
    /// heterogeneous graph, where the two endpoint types have their own id
    /// spaces — sizing the rows by `num_src` alone keeps a 1M-source,
    /// 1B-destination relation at 8 MB of offsets instead of 8 GB.
    pub fn from_bipartite_src_dst(
        num_src: usize,
        num_dst: usize,
        src: &[NodeId],
        dst: &[NodeId],
        weights: Option<&[f32]>,
    ) -> Result<Csr> {
        build::from_edge_list(num_src, num_dst, &EdgeList::new(src, dst, weights, None)?)
    }

    /// [`Csr::set_timestamps`]: timestamps in CSR order.
    pub fn set_timestamps(&mut self, timestamps: Vec<f64>) -> Result<(), TimestampError> {
        self.0.set_timestamps(timestamps)
    }
}

/// Graph statistics for debugging and profiling.
#[derive(Debug, Clone)]
pub struct GraphStats {
    pub num_nodes: usize,
    pub num_edges: usize,
    pub max_degree: usize,
    pub avg_degree: f64,
    pub has_weights: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simple_graph() {
        // Graph: 0 -> 1, 2
        //        1 -> 2
        //        2 -> (no outgoing edges)
        let edges = vec![(0, 1), (0, 2), (1, 2)];
        let graph = Graph::from_edges(3, &edges, None).unwrap();

        assert_eq!(graph.num_nodes(), 3);
        assert_eq!(graph.num_edges(), 3);

        assert_eq!(graph.degree(0), 2);
        assert_eq!(graph.degree(1), 1);
        assert_eq!(graph.degree(2), 0);

        let empty: &[NodeId] = &[];
        assert_eq!(graph.neighbors(0), &[1u32, 2u32][..]);
        assert_eq!(graph.neighbors(1), &[2u32][..]);
        assert_eq!(graph.neighbors(2), empty);

        graph.validate().unwrap();
    }

    #[test]
    fn test_degrees_bulk() {
        let edges = vec![(0, 1), (0, 2), (1, 2), (3, 0)];
        let graph = Graph::from_edges(4, &edges, None).unwrap();

        assert_eq!(graph.degrees(), vec![2, 1, 0, 1]);
        let per_node: Vec<u32> = (0..graph.num_nodes() as NodeId)
            .map(|n| graph.degree(n) as u32)
            .collect();
        assert_eq!(graph.degrees(), per_node);

        let empty = Graph::from_edges(0, &[], None).unwrap();
        assert!(empty.degrees().is_empty());
    }

    #[test]
    fn test_weighted_graph() {
        let edges = vec![(0, 1), (0, 2), (1, 2)];
        let weights = vec![0.5, 1.0, 0.3];
        let graph = Graph::from_edges(3, &edges, Some(&weights)).unwrap();

        assert_eq!(graph.neighbor_weights(0), Some(&[0.5, 1.0][..]));
        assert_eq!(graph.neighbor_weights(1), Some(&[0.3][..]));

        graph.validate().unwrap();
    }

    #[test]
    fn test_empty_graph() {
        let graph = Graph::from_edges(0, &[], None).unwrap();
        assert_eq!(graph.num_nodes(), 0);
        assert_eq!(graph.num_edges(), 0);
        graph.validate().unwrap();
    }

    #[test]
    fn test_disconnected_nodes() {
        // Nodes 0 and 2 have no edges
        let edges = vec![(1, 3), (3, 1)];
        let graph = Graph::from_edges(4, &edges, None).unwrap();

        assert_eq!(graph.degree(0), 0);
        assert_eq!(graph.degree(1), 1);
        assert_eq!(graph.degree(2), 0);
        assert_eq!(graph.degree(3), 1);

        graph.validate().unwrap();
    }

    #[test]
    fn test_single_node_graph() {
        // Single node with no edges
        let graph = Graph::from_edges(1, &[], None).unwrap();
        assert_eq!(graph.num_nodes(), 1);
        assert_eq!(graph.num_edges(), 0);
        assert_eq!(graph.degree(0), 0);
        assert!(graph.neighbors(0).is_empty());
        graph.validate().unwrap();
    }

    #[test]
    fn test_single_node_self_loop() {
        // Single node with self-loop
        let edges = vec![(0, 0)];
        let graph = Graph::from_edges(1, &edges, None).unwrap();
        assert_eq!(graph.num_nodes(), 1);
        assert_eq!(graph.num_edges(), 1);
        assert_eq!(graph.degree(0), 1);
        assert_eq!(graph.neighbors(0), &[0u32][..]);
        graph.validate().unwrap();
    }

    #[test]
    fn test_hub_node() {
        // Node 0 is a hub with many outgoing edges
        let num_targets = 1000;
        let edges: Vec<(u32, u32)> = (1..=num_targets).map(|i| (0, i)).collect();
        let graph = Graph::from_edges(num_targets as usize + 1, &edges, None).unwrap();

        assert_eq!(graph.degree(0), num_targets as usize);
        assert_eq!(graph.neighbors(0).len(), num_targets as usize);

        // Other nodes have no outgoing edges
        for i in 1..=num_targets {
            assert_eq!(graph.degree(i), 0);
        }

        graph.validate().unwrap();
    }

    #[test]
    fn test_out_of_bounds_access() {
        let edges = vec![(0, 1), (1, 0)];
        let graph = Graph::from_edges(2, &edges, None).unwrap();

        // Access node >= num_nodes should return 0/empty, not panic
        assert_eq!(graph.degree(2), 0);
        assert_eq!(graph.degree(100), 0);
        assert_eq!(graph.degree(u32::MAX), 0);
        assert!(graph.neighbors(2).is_empty());
        assert!(graph.neighbors(100).is_empty());
        assert!(graph.neighbors(u32::MAX).is_empty());
        assert_eq!(graph.edge_offset(100), 0);
        assert!(graph.neighbor_weights(100).is_none()); // No weights on this graph
    }

    #[test]
    fn test_invalid_source_returns_error() {
        let edges = vec![(5, 0)];
        let result = Graph::from_edges(3, &edges, None);
        assert!(result.is_err());
        assert!(
            result
                .err()
                .unwrap()
                .to_string()
                .contains("source node 5 exceeds num_nodes 3")
        );
    }

    #[test]
    fn test_invalid_destination_names_the_edge() {
        let err = Graph::from_edges(3, &[(0, 1), (1, 7)], None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("destination node 7"), "got: {err}");
        assert!(err.contains("edge 1"), "got: {err}");
    }

    #[test]
    fn test_out_of_bounds_with_weights() {
        let edges = vec![(0, 1)];
        let weights = vec![1.0];
        let graph = Graph::from_edges(2, &edges, Some(&weights)).unwrap();

        // Out of bounds with weights should return empty slice
        assert!(graph.neighbor_weights(100).unwrap().is_empty());
    }

    #[test]
    fn test_set_timestamps_basic() {
        // Graph: 0 -> 1, 2; 1 -> 2; 2 -> (none)
        let edges = vec![(0, 1), (0, 2), (1, 2)];
        let mut graph = Graph::from_edges(3, &edges, None).unwrap();

        let timestamps = vec![100.0, 200.0, 300.0];
        graph.set_timestamps(timestamps).unwrap();

        assert!(graph.has_timestamps());
        assert_eq!(graph.neighbor_timestamps(0), Some(&[100.0, 200.0][..]));
        assert_eq!(graph.neighbor_timestamps(1), Some(&[300.0][..]));
        assert_eq!(graph.neighbor_timestamps(2), Some(&[][..]));
    }

    #[test]
    fn test_timestamps_parallel_to_edges() {
        // Build a graph with known CSR layout and verify timestamps align
        // Node 0: edges to 1, 2 (offsets 0..2)
        // Node 1: edge to 0 (offset 2..3)
        // Node 2: edges to 0, 1 (offsets 3..5)
        let edges = vec![(0, 1), (0, 2), (1, 0), (2, 0), (2, 1)];
        let mut graph = Graph::from_edges(3, &edges, None).unwrap();

        let timestamps = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        graph.set_timestamps(timestamps).unwrap();

        // Node 0 has 2 neighbors -> timestamps at positions 0, 1
        let ts0 = graph.neighbor_timestamps(0).unwrap();
        assert_eq!(ts0.len(), graph.degree(0));
        assert_eq!(ts0, &[1.0, 2.0]);

        // Node 1 has 1 neighbor -> timestamp at position 2
        let ts1 = graph.neighbor_timestamps(1).unwrap();
        assert_eq!(ts1.len(), graph.degree(1));
        assert_eq!(ts1, &[3.0]);

        // Node 2 has 2 neighbors -> timestamps at positions 3, 4
        let ts2 = graph.neighbor_timestamps(2).unwrap();
        assert_eq!(ts2.len(), graph.degree(2));
        assert_eq!(ts2, &[4.0, 5.0]);
    }

    #[test]
    fn test_set_timestamps_returns_error_on_mismatch() {
        let edges = vec![(0, 1), (0, 2), (1, 2)];
        let mut graph = Graph::from_edges(3, &edges, None).unwrap();
        assert_eq!(
            graph.set_timestamps(vec![1.0, 2.0]),
            Err(TimestampError::LengthMismatch {
                got: 2,
                expected: 3
            })
        );
        assert_eq!(
            graph.set_timestamps(vec![1.0, 2.0, f64::NAN]),
            Err(TimestampError::NotANumber { edge: 2 })
        );
        assert!(!graph.has_timestamps());
    }

    #[test]
    fn test_from_csr_arrays_rejects_bad_weights() {
        for bad in [f32::NAN, f32::INFINITY, -0.5] {
            let err = Graph::from_csr_arrays(2, vec![0, 2, 2], vec![1, 0], Some(vec![1.0, bad]))
                .unwrap_err()
                .to_string();
            assert!(err.contains("edge 1"), "got: {err}");
        }
    }

    /// The first failure is named wherever it falls against the scan's
    /// chunks, including the pair that straddles two of them.
    #[test]
    fn test_scans_name_the_first_failure() {
        let n = 3 * SCAN_CHUNK + 7;
        for at in [1, SCAN_CHUNK - 1, SCAN_CHUNK, SCAN_CHUNK + 1, n - 1] {
            let mut offsets: Vec<u64> = (1..=n as u64).collect();
            check_monotone(&offsets).unwrap();
            offsets[at] = 0;
            let err = check_monotone(&offsets).unwrap_err().to_string();
            assert!(err.contains(&format!("index {at}:")), "got: {err}");

            let mut edges = vec![1u32; n];
            edges[at] = 5;
            edges[n - 1] = 6;
            let edges = Section::from(edges);
            check_destinations(&edges, 7).unwrap();
            let err = check_destinations(&edges, 5).unwrap_err().to_string();
            assert!(err.contains(&format!("at edge {at} ")), "got: {err}");
        }
        check_monotone(&[]).unwrap();
        check_monotone(&[3]).unwrap();
    }

    #[test]
    fn test_timestamps_none_by_default() {
        let edges = vec![(0, 1), (1, 0)];
        let graph = Graph::from_edges(2, &edges, None).unwrap();

        assert!(!graph.has_timestamps());
        assert!(graph.neighbor_timestamps(0).is_none());
        assert!(graph.neighbor_timestamps(1).is_none());
    }

    /// Unsorted input takes the backward-scatter path, sorted input the
    /// parallel copy; both keep each source's neighbors in input order.
    #[test]
    fn test_build_keeps_input_order_on_both_fill_paths() {
        let unsorted = vec![(2, 5), (0, 3), (2, 1), (0, 4), (1, 0), (0, 1)];
        let w: Vec<f32> = (0..unsorted.len()).map(|i| i as f32).collect();
        let g = Graph::from_edges(6, &unsorted, Some(&w)).unwrap();
        assert_eq!(g.offsets(), &[0, 3, 4, 6, 6, 6, 6]);
        assert_eq!(g.neighbors(0), &[3, 4, 1]);
        assert_eq!(g.neighbor_weights(0), Some(&[1.0, 3.0, 5.0][..]));
        assert_eq!(g.neighbors(2), &[5, 1]);
        assert_eq!(g.neighbor_weights(2), Some(&[0.0, 2.0][..]));

        let mut sorted = unsorted.clone();
        sorted.sort_by_key(|&(s, _)| s);
        let g2 = Graph::from_edges(6, &sorted, None).unwrap();
        assert_eq!(g2.offsets(), g.offsets());
        assert_eq!(g2.edges(), g.edges());
    }

    /// A large unsorted edge list runs the parallel counting pass and must
    /// agree with a naive per-source bucketing.
    #[test]
    fn test_build_parallel_pass_matches_reference() {
        let n = 5_000u32;
        let edges: Vec<(u32, u32)> = (0..300_000u64)
            .map(|i| {
                let s = (i.wrapping_mul(2_654_435_761) % u64::from(n)) as u32;
                let d = (i.wrapping_mul(40_503) % u64::from(n)) as u32;
                (s, d)
            })
            .collect();
        let g = Graph::from_edges(n as usize, &edges, None).unwrap();
        let mut buckets = vec![Vec::new(); n as usize];
        for &(s, d) in &edges {
            buckets[s as usize].push(d);
        }
        for s in 0..n {
            assert_eq!(g.neighbors(s), &buckets[s as usize][..]);
        }
    }

    #[test]
    fn test_bipartite_rows_and_destination_space() {
        let g = Graph::from_bipartite_src_dst(2, 1_000, &[0, 1, 1], &[999, 5, 0], None).unwrap();
        assert_eq!(g.num_nodes(), 2);
        assert_eq!(g.num_dst_nodes(), 1_000);
        assert_eq!(g.offsets().len(), 3);
        assert_eq!(g.neighbors(0), &[999]);
        assert_eq!(g.validated(), GraphValidationMode::Full);
        assert!(Graph::from_bipartite_src_dst(2, 1_000, &[2], &[0], None).is_err());
        assert!(Graph::from_bipartite_src_dst(2, 1_000, &[0], &[1_000], None).is_err());
    }

    #[test]
    fn test_from_csr_arrays_checks_every_invariant() {
        // Valid.
        let g = Graph::from_csr_arrays(3, vec![0, 2, 2, 3], vec![1, 2, 0], None).unwrap();
        assert_eq!(g.validated(), GraphValidationMode::Full);
        // Non-monotone offsets.
        assert!(Graph::from_csr_arrays(3, vec![0, 3, 1, 3], vec![1, 2, 0], None).is_err());
        // Destination out of range.
        assert!(Graph::from_csr_arrays(3, vec![0, 2, 2, 2], vec![1, 99], None).is_err());
        // Last offset disagrees with the edge count.
        assert!(Graph::from_csr_arrays(3, vec![0, 1, 1, 1], vec![1, 2], None).is_err());
        // Offsets length disagrees with num_nodes.
        assert!(Graph::from_csr_arrays(3, vec![0, 2], vec![1, 2], None).is_err());
        // Nonzero first offset.
        assert!(Graph::from_csr_arrays(1, vec![1, 1], vec![], None).is_err());
        // Empty offsets.
        assert!(Graph::from_csr_arrays(0, vec![], vec![], None).is_err());
        // Weights of the wrong length.
        assert!(Graph::from_csr_arrays(2, vec![0, 1, 1], vec![1], Some(vec![])).is_err());
    }

    #[test]
    fn test_node_count_limit() {
        assert!(Graph::from_src_dst(MAX_NODES + 1, &[], &[], None).is_err());
    }

    #[test]
    fn test_validation_records_and_raises_proof() {
        let g = Graph::from_csr_vecs(
            3,
            3,
            vec![0, 2, 2, 3],
            vec![1, 2, 0],
            None,
            GraphValidationMode::HeaderOnly,
        )
        .unwrap();
        assert_eq!(g.validated(), GraphValidationMode::HeaderOnly);
        g.validate_with_mode(GraphValidationMode::OffsetsOnly)
            .unwrap();
        assert_eq!(g.validated(), GraphValidationMode::OffsetsOnly);
        let cloned = g.clone();
        g.validate().unwrap();
        assert_eq!(g.validated(), GraphValidationMode::Full);
        assert_eq!(cloned.validated(), GraphValidationMode::OffsetsOnly);
    }

    /// Guarded accessors agree with each other on an unproven, corrupt
    /// body: degree is the neighbor list's length and the bulk variants
    /// match it.
    #[test]
    fn test_degree_agrees_with_neighbors_on_corrupt_offsets() {
        let g = Graph::from_csr_vecs(
            3,
            3,
            vec![0, 4, 0, 12],
            vec![0; 12],
            None,
            GraphValidationMode::HeaderOnly,
        )
        .unwrap();
        for n in 0..3 {
            assert_eq!(g.degree(n), g.neighbors(n).len());
        }
        let per_node: Vec<u32> = (0..3).map(|n| g.degree(n) as u32).collect();
        assert_eq!(g.degrees(), per_node);
        assert_eq!(g.degrees_of(&[0, 1, 2]), per_node);
        assert!(
            g.validate_with_mode(GraphValidationMode::OffsetsOnly)
                .is_err()
        );
        assert_eq!(g.validated(), GraphValidationMode::HeaderOnly);
    }

    #[test]
    fn test_par_fill_rows_covers_every_row() {
        let mut prefix = vec![0u64; 10_001];
        for i in 1..prefix.len() {
            prefix[i] = prefix[i - 1] + (i as u64 % 5);
        }
        let total = *prefix.last().unwrap() as usize;
        let mut out = vec![u32::MAX; total];
        par_fill_rows(&mut out, &prefix, |row, slice| {
            assert_eq!(slice.len() as u64, prefix[row + 1] - prefix[row]);
            slice.fill(row as u32);
        });
        for row in 0..prefix.len() - 1 {
            let (lo, hi) = (prefix[row] as usize, prefix[row + 1] as usize);
            assert!(out[lo..hi].iter().all(|&v| v == row as u32));
        }
        assert!(out.iter().all(|&v| v != u32::MAX));
    }
}
