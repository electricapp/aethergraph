//! Dynamic graph: vertex array + per-vertex C-tree neighbor lists.
//!
//! Single-writer, multi-reader via functional C-trees. Edge inserts
//! path-copy the affected C-tree; the old version stays intact for any
//! reader still in it. The vertex array uses atomic stores for the root
//! pointer swap.
//!
//! Read path (sampling): zero allocations, lock-free.
//! Write path (edge insert): slots from a preallocated arena, one lock per
//! writer guard.

use crate::arena::Arena;
use crate::chunk::Chunk;
use crate::dirty::DirtyBitmap;
use crate::latest::Latest;
use crate::node::{Root, RootSlot};
use crate::pad::CachePadded;
use crate::snapshot::{Commit, Snapshot};
use crate::writer::{InsertError, WriterState};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use aether_epoch::{Epoch, EpochClock};

#[cfg(feature = "wal")]
use crate::wal::{EdgeRecord, WalError, WalWriter};
#[cfg(feature = "wal")]
use crate::writer::Writer;
#[cfg(feature = "wal")]
use std::path::Path;

/// Records replayed per batch insert (8 MiB of edges). Batching by source
/// builds each tree once per batch instead of once per edge.
#[cfg(feature = "wal")]
const REPLAY_BATCH: usize = 1 << 20;

/// Lock-free dynamic graph with O(log degree) edge insert and O(degree)
/// neighbor access.
///
/// Each vertex's neighbor list is a C-tree (balanced tree of sorted chunks)
/// stored in a preallocated arena. Edge inserts create new tree nodes via
/// path copying; the superseded nodes are recycled once no reader can still
/// be in them.
pub struct DynamicGraph {
    /// Per-vertex C-tree roots, swapped atomically.
    pub(crate) roots: Vec<RootSlot>,
    /// Arena for all C-tree nodes (chunks + interior nodes).
    pub(crate) arena: Arena,
    /// Edge count as of the last commit; padded so the update doesn't share
    /// a line with fields readers poll.
    pub(crate) num_edges: CachePadded<AtomicU64>,
    /// Dirty-node bitmap for historical embedding tracking.
    pub(crate) dirty: DirtyBitmap,
    /// Set when a guard could not commit; see
    /// [`WriterError::Poisoned`](crate::WriterError::Poisoned).
    pub(crate) failed: AtomicBool,
    /// Shared monotonic version clock, advanced once per commit.
    pub(crate) epoch: Arc<EpochClock>,
    /// Latest committed state, replaced by each commit.
    pub(crate) latest: Latest<Commit>,
    /// The writer's private state. Its lock is the single-writer guard.
    pub(crate) state: Mutex<WriterState>,
}

impl DynamicGraph {
    /// Largest arena a graph can have: 32 GiB.
    pub const MAX_ARENA_BYTES: usize = Arena::MAX_CAPACITY;

    /// Create a graph with `num_vertices` vertices and no edges.
    ///
    /// `arena_bytes` is the arena capacity, at most
    /// [`MAX_ARENA_BYTES`](Self::MAX_ARENA_BYTES). The OS commits memory as
    /// the arena fills, not here. Each insert path-copies its tree path, but
    /// the superseded nodes are recycled once no concurrent reader can still
    /// observe them, so steady-state consumption tracks live edges plus a
    /// bounded recycling lag rather than total inserts. [`compact`] repacks
    /// the trees and can change the capacity.
    ///
    /// [`compact`]: Self::compact
    ///
    /// The graph owns a private [`EpochClock`]. Use [`new_with_epoch`] to
    /// share a clock with another subsystem (e.g. a feature store).
    ///
    /// [`new_with_epoch`]: Self::new_with_epoch
    pub fn new(num_vertices: usize, arena_bytes: usize) -> Self {
        Self::new_with_epoch(num_vertices, arena_bytes, Arc::new(EpochClock::new()))
    }

    /// Create a graph that shares the given [`EpochClock`] with other
    /// subsystems. Each commit advances the clock.
    pub fn new_with_epoch(num_vertices: usize, arena_bytes: usize, epoch: Arc<EpochClock>) -> Self {
        // Vertex IDs are u32 throughout the API.
        assert!(
            num_vertices <= u32::MAX as usize,
            "num_vertices {num_vertices} exceeds u32::MAX"
        );
        let now = epoch.current();
        Self {
            roots: std::iter::repeat_with(|| RootSlot::new(Root::EMPTY))
                .take(num_vertices)
                .collect(),
            arena: Arena::new(arena_bytes),
            num_edges: CachePadded(AtomicU64::new(0)),
            dirty: DirtyBitmap::new(num_vertices),
            failed: AtomicBool::new(false),
            epoch,
            latest: Latest::new(Commit::empty(num_vertices, now)),
            state: Mutex::new(WriterState::new(num_vertices, now)),
        }
    }

    /// The writer's state, without its lock.
    pub(crate) fn state_mut(&mut self) -> &mut WriterState {
        self.state.get_mut().unwrap_or_else(PoisonError::into_inner)
    }

    /// Open a graph backed by an append-only write-ahead log. If the WAL
    /// at `path` already contains records (a previous run's edges), they
    /// are replayed into the in-memory state before this returns. If a crash
    /// left an unfinished commit at the end, the file is cut back to its
    /// last intact record; damage to records that were already durable is
    /// [`WalError::Corrupt`] and changes nothing.
    ///
    /// Replay runs under one writer guard, so `current_epoch()` advances
    /// exactly once for the whole recovery — treat the post-recovery
    /// epoch as a fresh starting point, not as comparable to any epoch
    /// value from before the restart.
    #[cfg(feature = "wal")]
    pub fn open_with_wal(
        path: impl AsRef<Path>,
        num_vertices: usize,
        arena_bytes: usize,
    ) -> Result<Self, WalError> {
        Self::open_with_wal_and_epoch(path, num_vertices, arena_bytes, Arc::new(EpochClock::new()))
    }

    /// Like [`open_with_wal`], but the graph shares the provided clock
    /// rather than minting a private one.
    ///
    /// [`open_with_wal`]: Self::open_with_wal
    #[cfg(feature = "wal")]
    pub fn open_with_wal_and_epoch(
        path: impl AsRef<Path>,
        num_vertices: usize,
        arena_bytes: usize,
        epoch: Arc<EpochClock>,
    ) -> Result<Self, WalError> {
        // The WAL is attached only after replay, so replayed records are
        // not logged again. It does not record the graph dimensions it was
        // written against: a mismatched `num_vertices` or an undersized
        // arena surfaces as an insert error and must abort recovery, or a
        // partial replay would present itself as a smaller but valid graph.
        let mut graph = Self::new_with_epoch(num_vertices, arena_bytes, epoch);
        let mut batch: Vec<(u32, u32)> = Vec::new();
        // Opened with the first batch: an empty WAL applies no records and
        // must not advance the epoch.
        let mut writer: Option<Writer<'_>> = None;
        let mut insert = |batch: &mut Vec<(u32, u32)>| {
            let w = writer.get_or_insert_with(|| graph.writer_or_panic());
            let done = w.insert_edges(batch).map_err(|e| match e {
                InsertError::VertexOutOfRange { src, dst } => WalError::RecordOutOfRange {
                    src,
                    dst,
                    num_vertices: num_vertices as u64,
                },
                InsertError::ArenaFull => WalError::ReplayArenaFull,
                InsertError::WalAppend => unreachable!("no WAL attached during replay"),
            });
            batch.clear();
            done.map(drop)
        };
        let (wal, _) = WalWriter::open_replaying(path, |EdgeRecord { src, dst }| {
            batch.push((src, dst));
            if batch.len() < REPLAY_BATCH {
                return Ok(());
            }
            insert(&mut batch)
        })?;
        if !batch.is_empty() {
            insert(&mut batch)?;
        }
        drop(writer);
        graph.state_mut().wal = Some(wal);
        Ok(graph)
    }

    /// Read the current epoch. Use this to pin a version before issuing a
    /// multi-source read; later calls into subsystems sharing the same
    /// [`EpochClock`] can be range-checked against this pin.
    #[inline]
    pub fn current_epoch(&self) -> Epoch {
        self.epoch.current()
    }

    /// Access the shared epoch clock. Other subsystems clone the `Arc` to
    /// observe writer commits.
    #[inline]
    pub fn epoch_clock(&self) -> &Arc<EpochClock> {
        &self.epoch
    }

    /// Has a writer guard failed to commit? See
    /// [`WriterError::Poisoned`](crate::WriterError::Poisoned).
    #[inline]
    pub fn is_poisoned(&self) -> bool {
        self.failed.load(Ordering::Acquire) || self.state.is_poisoned()
    }

    /// Number of vertices.
    #[inline(always)]
    pub fn num_vertices(&self) -> usize {
        self.roots.len()
    }

    /// Total edge count. Reflects committed writer guards: a live guard's
    /// inserts are folded in when it commits.
    #[inline(always)]
    pub fn num_edges(&self) -> u64 {
        self.num_edges.0.load(Ordering::Relaxed)
    }

    /// The live root of a vertex; call with a gate guard held. Out-of-range
    /// vertices read as empty rather than panicking — the sampler's inner
    /// loops shouldn't carry a panic edge for a bounds condition the caller
    /// can't hit with valid IDs.
    #[inline(always)]
    fn live_root(&self, vertex: u32) -> Root {
        self.roots
            .get(vertex as usize)
            .map_or(Root::EMPTY, RootSlot::load_gated)
    }

    /// Degree of a vertex.
    #[inline]
    pub fn degree(&self, vertex: u32) -> usize {
        let _gate = self.arena.read_guard();
        self.live_root(vertex).count(&self.arena)
    }

    /// Iterate a vertex's neighbors in sorted order. Calls `f` for each chunk.
    ///
    /// Zero allocations. The chunks are read directly from the arena.
    /// Safe to call concurrently with edge inserts — readers see a
    /// consistent neighbor list (the tree that was current when they read
    /// the root), and the traversal holds the reader gate so recycled
    /// slots can never be rewritten underneath it. Keep the callback
    /// short: gate time delays slot reuse for the writer.
    #[inline]
    pub fn for_each_chunk(&self, vertex: u32, f: impl FnMut(&Chunk)) {
        let _gate = self.arena.read_guard();
        self.live_root(vertex).for_each_chunk(&self.arena, f);
    }

    /// Collect all neighbors of `vertex` into `buf` (sorted).
    ///
    /// Clears `buf` first. For GNN sampling, use this to get a flat
    /// slice suitable for Floyd's algorithm.
    #[inline]
    pub fn neighbors_into(&self, vertex: u32, buf: &mut Vec<u32>) {
        buf.clear();
        let _gate = self.arena.read_guard();
        self.live_root(vertex).collect_into(&self.arena, buf);
    }

    /// Check if edge (src → dst) exists.
    #[inline]
    pub fn has_edge(&self, src: u32, dst: u32) -> bool {
        let _gate = self.arena.read_guard();
        self.live_root(src).contains(&self.arena, dst)
    }

    /// Arena usage stats.
    pub fn arena_used(&self) -> usize {
        self.arena.used()
    }

    pub fn arena_capacity(&self) -> usize {
        self.arena.capacity()
    }

    /// Drain all dirty node IDs, ascending, and clear the bitmap.
    ///
    /// Returns the vertices that committed edges have touched since the last
    /// drain or clear. To recompute anything from the result, read a
    /// snapshot acquired *after* the drain, or use
    /// [`drain_dirty_and_acquire`](Self::drain_dirty_and_acquire): an
    /// earlier snapshot may lack the edges behind the marks just cleared.
    pub fn drain_dirty(&self) -> Vec<u32> {
        self.dirty.marking().drain()
    }

    /// Drain the dirty vertices together with a snapshot that contains every
    /// edge behind them.
    pub fn drain_dirty_and_acquire(&self) -> (Vec<u32>, Snapshot<&Self>) {
        let dirty = self.drain_dirty();
        (dirty, self.acquire())
    }

    /// Number of vertices currently marked dirty.
    pub fn dirty_count(&self) -> usize {
        self.dirty.count_dirty()
    }

    /// Check if a vertex is dirty (gained committed edges since the last
    /// clear/drain).
    #[inline]
    pub fn is_dirty(&self, vertex: u32) -> bool {
        self.dirty.is_dirty(vertex)
    }

    /// Clear all dirty bits without collecting them.
    pub fn clear_dirty(&self) {
        self.dirty.marking().clear();
    }

    /// Build from edges in any order, duplicates allowed, through the
    /// batch insert path. An out-of-range edge is an error rather than
    /// dropped, and a full arena an error rather than a panic. `edges` is
    /// sorted in place.
    pub fn try_from_edges(
        num_vertices: usize,
        edges: &mut [(u32, u32)],
        arena_bytes: usize,
    ) -> Result<Self, InsertError> {
        let graph = Self::new(num_vertices, arena_bytes);
        graph.writer_or_panic().insert_edges(edges)?;
        Ok(graph)
    }

    /// Build from a batch of edges.
    ///
    /// Convenience for trusted input: duplicate edges are skipped and
    /// edges referencing vertices ≥ `num_vertices` are dropped. Use
    /// [`try_from_edges`](Self::try_from_edges) when those need to be
    /// surfaced. Panics if the arena fills up.
    pub fn from_edges(num_vertices: usize, edges: &[(u32, u32)], arena_bytes: usize) -> Self {
        let in_range = |&(s, d): &(u32, u32)| (s.max(d) as usize) < num_vertices;
        let mut edges: Vec<_> = edges.iter().copied().filter(in_range).collect();
        match Self::try_from_edges(num_vertices, &mut edges, arena_bytes) {
            Ok(graph) => graph,
            Err(e) => panic!("DynamicGraph::from_edges: {e} ({arena_bytes} bytes)"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CompactError, SortedDsts, WriterError};
    use std::collections::BTreeSet;

    #[test]
    fn empty_graph() {
        let g = DynamicGraph::new(100, 1 << 20);
        assert_eq!(g.num_vertices(), 100);
        assert_eq!(g.num_edges(), 0);
        assert_eq!(g.degree(0), 0);
        assert!(!g.has_edge(0, 1));
    }

    #[test]
    fn insert_and_query() {
        let g = DynamicGraph::new(100, 1 << 20);
        let mut w = g.writer_or_panic();
        assert!(w.insert_edge(0, 10).unwrap());
        assert!(w.insert_edge(0, 20).unwrap());
        assert!(w.insert_edge(0, 5).unwrap());
        drop(w);

        assert_eq!(g.degree(0), 3);
        assert!(g.has_edge(0, 10));
        assert!(g.has_edge(0, 20));
        assert!(g.has_edge(0, 5));
        assert!(!g.has_edge(0, 15));

        let mut buf = Vec::new();
        g.neighbors_into(0, &mut buf);
        assert_eq!(buf, vec![5, 10, 20]);
    }

    #[test]
    fn duplicate_edge() {
        let g = DynamicGraph::new(100, 1 << 20);
        let mut w = g.writer_or_panic();
        assert!(w.insert_edge(0, 10).unwrap());
        assert!(!w.insert_edge(0, 10).unwrap());
        drop(w);
        assert_eq!(g.degree(0), 1);
        assert_eq!(g.num_edges(), 1);
    }

    #[test]
    fn multiple_vertices() {
        let g = DynamicGraph::new(100, 1 << 20);
        let mut w = g.writer_or_panic();
        w.insert_edge(0, 10).unwrap();
        w.insert_edge(0, 20).unwrap();
        w.insert_edge(1, 30).unwrap();
        w.insert_edge(1, 40).unwrap();
        w.insert_edge(1, 50).unwrap();
        drop(w);

        assert_eq!(g.degree(0), 2);
        assert_eq!(g.degree(1), 3);
        assert_eq!(g.degree(2), 0);
    }

    #[test]
    fn high_degree_vertex() {
        let g = DynamicGraph::new(1000, 1 << 20);
        let mut w = g.writer_or_panic();
        for i in 0..500u32 {
            assert!(w.insert_edge(0, i).unwrap());
        }
        drop(w);
        assert_eq!(g.degree(0), 500);

        let mut buf = Vec::new();
        g.neighbors_into(0, &mut buf);
        assert_eq!(buf.len(), 500);
        for win in buf.windows(2) {
            assert!(win[0] < win[1]);
        }
    }

    #[test]
    fn from_edges_batch() {
        let edges: Vec<(u32, u32)> = vec![
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 0),
            (1, 2),
            (2, 0),
            (2, 1),
            (2, 3),
        ];
        let g = DynamicGraph::from_edges(4, &edges, 1 << 20);
        assert_eq!(g.degree(0), 3);
        assert_eq!(g.degree(1), 2);
        assert_eq!(g.degree(2), 3);
        assert_eq!(g.degree(3), 0);
    }

    #[test]
    fn small_batch_into_a_hub_costs_a_path_not_a_rebuild() {
        let g = DynamicGraph::new(40_000, 64 << 20);
        let hub: Vec<u32> = (5_000..35_000).collect();
        {
            let mut w = g.writer_or_panic();
            let n = w
                .insert_edges_sorted(0, SortedDsts::new(&hub).unwrap())
                .unwrap();
            assert_eq!(n, hub.len() as u64);
        }
        // Hold every superseded slot back so each new slot bumps a cursor.
        let reader = g.arena.read_guard();
        let before = g.arena_used();
        {
            let mut w = g.writer_or_panic();
            let n = w
                .insert_edges_sorted(0, SortedDsts::new(&[1, 2, 3]).unwrap())
                .unwrap();
            assert_eq!(n, 3);
        }
        let grew = g.arena_used() - before;
        assert!(
            grew < 4096,
            "3 edges into a 30k-edge hub wrote {grew} bytes"
        );
        drop(reader);
        let mut buf = Vec::new();
        g.neighbors_into(0, &mut buf);
        assert_eq!(buf.len(), hub.len() + 3);
        assert_eq!(&buf[..4], &[1, 2, 3, 5_000]);
        assert!(buf.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn batch_inserts_match_a_set_model_under_both_strategies() {
        const NV: u32 = 2_000;
        let g = DynamicGraph::new(NV as usize, 64 << 20);
        let mut model = vec![BTreeSet::new(); 8];
        let mut state = 0x9E37_79B9u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for round in 0..300u32 {
            let src = next() % 8;
            // Alternate tiny batches (path copy once the tree is large) with
            // wide ones (rebuild).
            let k = if round % 5 == 0 { 400 } else { 1 + next() % 6 };
            let mut dsts: Vec<u32> = (0..k).map(|_| next() % NV).collect();
            let sorted = SortedDsts::sort_dedup(&mut dsts);
            let want = sorted
                .as_slice()
                .iter()
                .filter(|&&d| model[src as usize].insert(d))
                .count() as u64;
            let mut w = g.writer_or_panic();
            assert_eq!(w.insert_edges_sorted(src, sorted).unwrap(), want);
        }
        let mut buf = Vec::new();
        for (v, set) in model.iter().enumerate() {
            g.neighbors_into(v as u32, &mut buf);
            assert!(buf.iter().eq(set.iter()), "vertex {v} diverged");
        }
        assert_eq!(
            g.num_edges(),
            model.iter().map(BTreeSet::len).sum::<usize>() as u64
        );
    }

    #[test]
    fn edge_batch_out_of_range_inserts_nothing() {
        let g = DynamicGraph::new(10, 1 << 20);
        let mut w = g.writer_or_panic();
        let mut edges = vec![(1, 2), (3, 4), (5, 99)];
        assert_eq!(
            w.insert_edges(&mut edges),
            Err(InsertError::VertexOutOfRange { src: 5, dst: 99 })
        );
        drop(w);
        assert_eq!(g.num_edges(), 0);
        assert_eq!(g.degree(1), 0);
    }

    #[test]
    fn edge_batch_sorts_and_dedups() {
        let mut edges = vec![(2, 1), (0, 3), (2, 1), (0, 1), (2, 0)];
        let g = DynamicGraph::try_from_edges(4, &mut edges, 1 << 20).unwrap();
        assert_eq!(g.num_edges(), 4);
        let mut buf = Vec::new();
        g.neighbors_into(2, &mut buf);
        assert_eq!(buf, vec![0, 1]);
        let mut bad = vec![(0, 1), (7, 0)];
        assert!(matches!(
            DynamicGraph::try_from_edges(4, &mut bad, 1 << 20),
            Err(InsertError::VertexOutOfRange { src: 7, dst: 0 })
        ));
    }

    #[test]
    fn sorted_dsts_rejects_unsorted_and_duplicate_input() {
        assert!(SortedDsts::new(&[1, 2, 3]).is_some());
        assert!(SortedDsts::new(&[]).is_some());
        assert!(SortedDsts::new(&[2, 1]).is_none());
        assert!(SortedDsts::new(&[5, 5]).is_none());
    }

    #[test]
    fn batch_out_of_range_names_a_real_edge() {
        let g = DynamicGraph::new(10, 1 << 20);
        let mut w = g.writer_or_panic();
        let dsts = SortedDsts::new(&[3, 12, 40]).unwrap();
        assert_eq!(
            w.insert_edges_sorted(0, dsts),
            Err(InsertError::VertexOutOfRange { src: 0, dst: 12 })
        );
        let dsts = SortedDsts::new(&[3]).unwrap();
        assert_eq!(
            w.insert_edges_sorted(10, dsts),
            Err(InsertError::VertexOutOfRange { src: 10, dst: 3 })
        );
        assert_eq!(
            w.insert_edges_sorted(10, SortedDsts::new(&[]).unwrap()),
            Ok(0)
        );
    }

    #[test]
    fn snapshot_csr_basic() {
        let g = DynamicGraph::new(4, 1 << 20);
        {
            let mut w = g.writer_or_panic();
            w.insert_edge(0, 1).unwrap();
            w.insert_edge(0, 2).unwrap();
            w.insert_edge(0, 3).unwrap();
            w.insert_edge(1, 0).unwrap();
            w.insert_edge(1, 2).unwrap();
            w.insert_edge(2, 0).unwrap();
        }

        let (offsets, edges) = g.snapshot_csr();
        assert_eq!(offsets.len(), 5);
        assert_eq!(offsets[0], 0);
        assert_eq!(offsets[1] - offsets[0], 3);
        assert_eq!(&edges[offsets[0] as usize..offsets[1] as usize], &[1, 2, 3]);
        assert_eq!(offsets[2] - offsets[1], 2);
        assert_eq!(&edges[offsets[1] as usize..offsets[2] as usize], &[0, 2]);
        assert_eq!(offsets[3] - offsets[2], 1);
        assert_eq!(&edges[offsets[2] as usize..offsets[3] as usize], &[0]);
        assert_eq!(offsets[4] - offsets[3], 0);
    }

    #[test]
    fn snapshot_csr_empty() {
        let g = DynamicGraph::new(3, 1 << 20);
        let (offsets, edges) = g.snapshot_csr();
        assert_eq!(offsets, vec![0, 0, 0, 0]);
        assert!(edges.is_empty());
    }

    #[test]
    fn dirty_tracking_basic() {
        let g = DynamicGraph::new(100, 1024);
        assert_eq!(g.dirty_count(), 0);
        let mut w = g.writer_or_panic();
        w.insert_edge(0, 1).unwrap();
        drop(w);
        assert!(g.is_dirty(0));
        assert!(g.is_dirty(1));
        assert!(!g.is_dirty(2));
        assert_eq!(g.dirty_count(), 2);
    }

    #[test]
    fn dirty_drain() {
        let g = DynamicGraph::new(100, 1024);
        {
            let mut w = g.writer_or_panic();
            w.insert_edge(0, 1).unwrap();
            w.insert_edge(2, 3).unwrap();
        }
        let mut dirty = g.drain_dirty();
        dirty.sort_unstable();
        assert_eq!(dirty, vec![0, 1, 2, 3]);
        assert_eq!(g.dirty_count(), 0);
    }

    #[test]
    fn dirty_duplicate_edge() {
        let g = DynamicGraph::new(100, 1024);
        let mut w = g.writer_or_panic();
        w.insert_edge(0, 1).unwrap();
        drop(w);
        g.clear_dirty();
        let mut w = g.writer_or_panic();
        w.insert_edge(0, 1).unwrap();
        drop(w);
        assert_eq!(g.dirty_count(), 0);
    }

    #[test]
    fn dirty_clear() {
        let g = DynamicGraph::new(100, 1024);
        let mut w = g.writer_or_panic();
        w.insert_edge(0, 1).unwrap();
        drop(w);
        g.clear_dirty();
        assert_eq!(g.dirty_count(), 0);
        assert!(!g.is_dirty(0));
    }

    #[test]
    fn dirty_marks_appear_with_the_commit() {
        let g = DynamicGraph::new(100_000, 16 << 20);
        let mut w = g.writer_or_panic();
        // Enough marks to overflow the guard's buffer.
        for i in 0..10_000 {
            w.insert_edge(i, i + 1).unwrap();
        }
        assert_eq!(g.dirty_count(), 0);
        w.commit().unwrap();
        let (dirty, snapshot) = g.drain_dirty_and_acquire();
        assert!(dirty.into_iter().eq(0..=10_000));
        assert_eq!(snapshot.num_edges(), 10_000);
        assert_eq!(g.dirty_count(), 0);
        // The next guard starts without them.
        g.writer_or_panic().insert_edge(50_000, 1).unwrap();
        assert_eq!(g.drain_dirty(), [1, 50_000]);
    }

    #[test]
    fn commit_returns_the_epoch_it_published() {
        let g = DynamicGraph::new(10, 1 << 20);
        let mut w = g.writer_or_panic();
        w.insert_edge(0, 1).unwrap();
        let epoch = w.commit().unwrap();
        assert_eq!(epoch, g.current_epoch());
        assert_eq!(g.acquire().epoch(), epoch);
    }

    #[test]
    fn waiting_for_the_writer_serializes_guards() {
        let g = DynamicGraph::new(100, 1 << 20);
        std::thread::scope(|s| {
            for t in 0..4 {
                let g = &g;
                s.spawn(move || {
                    for d in 0..25 {
                        let mut w = g.wait_writer().unwrap();
                        w.insert_edge(t, d).unwrap();
                        w.commit().unwrap();
                    }
                });
            }
        });
        assert_eq!(g.num_edges(), 100);
        assert_eq!(g.current_epoch().as_u64(), 100);
    }

    #[test]
    fn a_large_export_matches_the_per_vertex_reads() {
        // Past the size where the export runs on several threads, with a hub
        // that holds a large share of the edges.
        const NV: u32 = 1 << 16;
        let mut edges: Vec<(u32, u32)> = (0..NV).map(|d| (17, d)).collect();
        // Multiplying by an odd number permutes u32, so these are distinct.
        edges.extend((0..1_100_000u32).map(|i| {
            let i = i.wrapping_mul(2_654_435_761);
            (i % NV, i / NV)
        }));
        let g = DynamicGraph::try_from_edges(NV as usize, &mut edges, 64 << 20).unwrap();
        let (offsets, flat) = g.snapshot_csr();
        assert!(flat.len() > 1 << 20, "too small to split: {}", flat.len());
        assert_eq!(flat.len() as u64, g.num_edges());
        let mut buf = Vec::new();
        for v in 0..NV {
            g.neighbors_into(v, &mut buf);
            let range = offsets[v as usize] as usize..offsets[v as usize + 1] as usize;
            assert_eq!(flat[range], buf, "vertex {v}");
        }
        // Compaction splits the same way.
        let mut g = g;
        let mut before = Vec::new();
        g.compact().unwrap();
        for v in (0..NV).step_by(97).chain([17]) {
            g.neighbors_into(v, &mut before);
            let range = offsets[v as usize] as usize..offsets[v as usize + 1] as usize;
            assert_eq!(flat[range], before, "vertex {v} after compact");
        }
        assert_eq!(g.snapshot_csr(), (offsets, flat));
    }

    #[test]
    fn writer_is_exclusive() {
        let g = DynamicGraph::new(10, 1024);
        let w1 = g.writer().expect("first writer should succeed");
        assert!(
            matches!(g.writer(), Err(WriterError::Busy)),
            "second writer must be rejected with Busy"
        );
        drop(w1);
        assert!(g.writer().is_ok(), "writer slot should be free again");
    }

    #[test]
    fn writer_panic_poisons_graph() {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        use std::sync::Arc;

        let g = Arc::new(DynamicGraph::new(10, 1024));
        let g_for_panic = Arc::clone(&g);

        // Run an insert inside a writer that panics — the Writer's Drop
        // must observe std::thread::panicking() and poison the graph.
        let result = catch_unwind(AssertUnwindSafe(|| {
            let mut w = g_for_panic.writer().unwrap();
            let _ = w.insert_edge(0, 1);
            panic!("simulated mid-insert panic");
        }));
        assert!(result.is_err(), "the panic should have propagated");

        assert!(
            g.is_poisoned(),
            "graph must be poisoned after panicking writer"
        );
        assert!(
            matches!(g.writer(), Err(WriterError::Poisoned)),
            "no further writers should be issued after poisoning"
        );

        // Reads still work — they just observe whatever state existed at
        // last-consistent snapshot. `degree`/`has_edge` must not panic.
        let _ = g.degree(0);
        let _ = g.has_edge(0, 1);
    }

    #[test]
    fn ascending_high_degree_insert_completes() {
        // Streaming-ingest worst case: one hub vertex receiving
        // monotonically increasing neighbor IDs. Must stay balanced
        // (bounded depth, no stack overflow, sub-quadratic arena use).
        let g = DynamicGraph::new(100_000, 128 << 20);
        {
            let mut w = g.writer_or_panic();
            for i in 0..50_000u32 {
                assert!(w.insert_edge(0, i).unwrap());
            }
        }
        assert_eq!(g.degree(0), 50_000);
        let mut buf = Vec::new();
        g.neighbors_into(0, &mut buf);
        assert_eq!(buf.len(), 50_000);
        for w in buf.windows(2) {
            assert!(w[0] < w[1]);
        }
    }

    #[test]
    fn compact_reclaims_garbage_and_preserves_graph() {
        let mut g = DynamicGraph::new(5000, 16 << 20);
        {
            // A long-lived reader keeps every superseded slot unrecyclable,
            // so the inserts leave the garbage compaction exists for.
            let _reader = g.arena.read_guard();
            let mut w = g.writer_or_panic();
            for v in 0..64u32 {
                for d in 0..200u32 {
                    let _ = w.insert_edge(v, (d * 7 + v) % 5000);
                }
            }
        }
        let edges_before = g.num_edges();
        let mut snapshot_before: Vec<Vec<u32>> = Vec::new();
        for v in 0..64u32 {
            let mut buf = Vec::new();
            g.neighbors_into(v, &mut buf);
            snapshot_before.push(buf);
        }
        let used_before = g.arena_used();

        g.compact().unwrap();

        assert!(
            g.arena_used() < used_before / 4,
            "compact reclaimed too little: {} -> {}",
            used_before,
            g.arena_used()
        );
        assert_eq!(g.num_edges(), edges_before);
        for v in 0..64u32 {
            let mut buf = Vec::new();
            g.neighbors_into(v, &mut buf);
            assert_eq!(buf, snapshot_before[v as usize], "vertex {v} changed");
        }

        // Graph keeps accepting inserts after compaction.
        {
            let mut w = g.writer_or_panic();
            assert!(w.insert_edge(0, 4999).unwrap());
        }
        assert!(g.has_edge(0, 4999));
    }

    #[test]
    fn compact_with_capacity_grows_arena() {
        let mut g = DynamicGraph::new(1000, 1 << 20);
        {
            let mut w = g.writer_or_panic();
            for d in 0..1000u32 {
                let _ = w.insert_edge(0, d);
            }
        }
        g.compact_with_capacity(4 << 20).unwrap();
        assert_eq!(g.arena_capacity(), 4 << 20);
        assert_eq!(g.degree(0), 1000);
    }

    #[test]
    fn compact_too_small_fails_and_preserves_graph() {
        let mut g = DynamicGraph::new(2000, 1 << 20);
        {
            let mut w = g.writer_or_panic();
            for d in 0..2000u32 {
                let _ = w.insert_edge(0, d);
            }
        }
        // 2000 edges cannot fit in 256 bytes.
        assert_eq!(g.compact_with_capacity(256), Err(CompactError::ArenaFull));
        assert_eq!(g.degree(0), 2000, "failed compact must not lose data");
        assert_eq!(g.arena_capacity(), 1 << 20);
    }

    #[test]
    fn dirty_out_of_range_is_safe() {
        let g = DynamicGraph::new(10, 1024);
        // Out-of-range queries must not panic.
        assert!(!g.is_dirty(u32::MAX));
        assert!(!g.is_dirty(10));
    }

    #[test]
    fn insert_out_of_range_is_an_error() {
        let g = DynamicGraph::new(10, 1024);
        let mut w = g.writer_or_panic();
        assert_eq!(
            w.insert_edge(0, 10),
            Err(InsertError::VertexOutOfRange { src: 0, dst: 10 })
        );
        assert_eq!(
            w.insert_edge(10, 0),
            Err(InsertError::VertexOutOfRange { src: 10, dst: 0 })
        );
        drop(w);
        assert_eq!(g.num_edges(), 0);
        assert_eq!(g.dirty_count(), 0);
    }

    #[test]
    fn concurrent_read_during_write() {
        use std::sync::Arc;
        use std::thread;

        let g = Arc::new(DynamicGraph::new(1000, 1 << 22));

        let g_writer = Arc::clone(&g);
        let writer = thread::spawn(move || {
            let mut w = g_writer.writer_or_panic();
            for i in 0..1000u32 {
                let _ = w.insert_edge(0, i);
            }
        });

        let g_reader = Arc::clone(&g);
        let reader = thread::spawn(move || {
            let mut buf = Vec::new();
            for _ in 0..100 {
                g_reader.neighbors_into(0, &mut buf);
                for win in buf.windows(2) {
                    assert!(win[0] < win[1], "unsorted: {:?}", &buf[..20.min(buf.len())]);
                }
            }
        });

        writer.join().unwrap();
        reader.join().unwrap();
    }
}
