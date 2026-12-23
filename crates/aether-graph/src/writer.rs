//! The single-writer guard: edge inserts, WAL appends, commits.

use crate::arena::{RecycleStats, Recycler};
use crate::ctree::Update;
use crate::dirty::PendingMarks;
use crate::graph::DynamicGraph;
use crate::snapshot::LEAF_BITS;
use aether_epoch::Epoch;
use std::sync::atomic::Ordering;
use std::sync::{MutexGuard, TryLockError};

#[cfg(feature = "wal")]
use crate::wal::{WalError, WalWriter};

/// Scratch vectors above this many elements are shrunk back after a guard,
/// so one huge batch doesn't pin its buffers for the graph's lifetime.
const SCRATCH_KEEP: usize = 1 << 16;

/// Commits touching at most this many root-table leaves are applied under
/// the lock [`DynamicGraph::acquire`] takes (microseconds); larger ones are
/// built aside first.
const IN_PLACE_LEAVES: usize = 64;

/// Everything only the writer touches. The graph keeps it in one mutex, and
/// holding that lock is what makes a [`Writer`] the single writer.
pub(crate) struct WriterState {
    pub(crate) recycler: Recycler,
    update: Update,
    /// One source's destinations while [`Writer::insert_edges`] groups a
    /// batch.
    batch_dsts: Vec<u32>,
    marks: PendingMarks,
    leaves: TouchedLeaves,
    /// Optional write-ahead log. When present, every insert appends its
    /// records before publishing, and every commit fsyncs.
    #[cfg(feature = "wal")]
    pub(crate) wal: Option<WalWriter>,
}

impl WriterState {
    pub(crate) fn new(num_vertices: usize, epoch: Epoch) -> Self {
        Self {
            recycler: Recycler::new(epoch),
            update: Update::default(),
            batch_dsts: Vec::new(),
            marks: PendingMarks::new(num_vertices),
            leaves: TouchedLeaves::new(),
            #[cfg(feature = "wal")]
            wal: None,
        }
    }
}

/// Root-table leaves whose roots a guard stored — what its commit must
/// re-read. Repeats are skipped when adjacent (ingest is clustered by
/// source) and otherwise removed whenever the list doubles.
struct TouchedLeaves {
    leaves: Vec<u32>,
    dedup_at: usize,
}

impl TouchedLeaves {
    const DEDUP_START: usize = 1024;

    fn new() -> Self {
        Self {
            leaves: Vec::with_capacity(Self::DEDUP_START),
            dedup_at: Self::DEDUP_START,
        }
    }

    #[inline]
    fn push(&mut self, vertex: u32) {
        let leaf = vertex >> LEAF_BITS;
        if self.leaves.last() == Some(&leaf) {
            return;
        }
        if self.leaves.len() == self.dedup_at {
            self.sorted();
            self.dedup_at = (self.leaves.len() * 2).max(Self::DEDUP_START);
        }
        self.leaves.push(leaf);
    }

    /// The distinct leaves, ascending.
    fn sorted(&mut self) -> &[u32] {
        self.leaves.sort_unstable();
        self.leaves.dedup();
        &self.leaves
    }

    fn clear(&mut self) {
        self.leaves.clear();
        self.leaves.shrink_to(SCRATCH_KEEP);
        self.dedup_at = Self::DEDUP_START;
    }
}

impl DynamicGraph {
    /// Acquire the single-writer guard without waiting.
    ///
    /// Holding a `Writer` is the only way to insert edges.
    ///
    /// # Errors
    /// - [`WriterError::Busy`] if another `Writer` is currently held.
    /// - [`WriterError::Poisoned`] if an earlier guard could not commit: it
    ///   was dropped during a panic, or its WAL failed. Live reads may show
    ///   edges that were never committed, so the graph takes no further
    ///   writes; snapshots stay at the last commit. Recover by reopening
    ///   from the WAL or rebuilding.
    pub fn writer(&self) -> Result<Writer<'_>, WriterError> {
        match self.state.try_lock() {
            Ok(state) => self.start_guard(state),
            Err(TryLockError::WouldBlock) => Err(WriterError::Busy),
            Err(TryLockError::Poisoned(_)) => Err(WriterError::Poisoned),
        }
    }

    /// Acquire the single-writer guard, blocking while another is held.
    /// Deadlocks if this thread already holds one.
    ///
    /// # Errors
    /// [`WriterError::Poisoned`], as [`writer`](Self::writer).
    pub fn wait_writer(&self) -> Result<Writer<'_>, WriterError> {
        let state = self.state.lock().map_err(|_| WriterError::Poisoned)?;
        self.start_guard(state)
    }

    fn start_guard<'a>(
        &'a self,
        mut state: MutexGuard<'a, WriterState>,
    ) -> Result<Writer<'a>, WriterError> {
        // Under the lock: a failed guard sets the flag before releasing it.
        if self.failed.load(Ordering::Relaxed) {
            return Err(WriterError::Poisoned);
        }
        state.recycler.begin(&self.arena, self.epoch.current());
        Ok(Writer {
            graph: self,
            state,
            added: 0,
            finished: false,
            #[cfg(feature = "wal")]
            wal_error: None,
        })
    }

    /// Acquire the writer guard, panicking on any error.
    ///
    /// Convenience for tests and bulk-load paths that should not contend
    /// AND don't worry about poisoning. Production callers should match
    /// on [`Self::writer`].
    pub fn writer_or_panic(&self) -> Writer<'_> {
        match self.writer() {
            Ok(w) => w,
            Err(e) => panic!("DynamicGraph::writer failed: {e}"),
        }
    }
}

/// Single-writer guard for [`DynamicGraph`], created by
/// [`DynamicGraph::writer`]. Inserts are visible to live reads at once; they
/// reach snapshots, and the disk when a WAL is attached, together at
/// [`commit`](Self::commit).
///
/// Dropping the guard also commits, because edges that live readers have
/// seen cannot be taken back. But a drop has nobody to report to: if that
/// commit fails it logs the error and poisons the graph, so the next
/// [`DynamicGraph::writer`] call returns [`WriterError::Poisoned`]. Callers
/// that acknowledge writes must call `commit`. A guard dropped by a panic
/// commits nothing and poisons the graph.
#[must_use = "dropping a Writer commits, but only `commit` reports a failure"]
pub struct Writer<'a> {
    graph: &'a DynamicGraph,
    state: MutexGuard<'a, WriterState>,
    /// Edges inserted by this guard, folded into the shared counter once at
    /// commit.
    added: u64,
    finished: bool,
    /// The log failure that ended this guard; every later insert is refused
    /// and `commit` returns it.
    #[cfg(feature = "wal")]
    wal_error: Option<WalError>,
}

impl Writer<'_> {
    /// Insert a directed edge from `src` to `dst`.
    ///
    /// Returns `Ok(true)` if the edge was new, `Ok(false)` if it already
    /// existed. An `Err` changed nothing: no edge, no log record, no arena
    /// space. With a WAL attached, the record is appended before the edge
    /// becomes reader-visible.
    pub fn insert_edge(&mut self, src: u32, dst: u32) -> Result<bool, InsertError> {
        let nv = self.graph.num_vertices();
        if src as usize >= nv || dst as usize >= nv {
            return Err(InsertError::VertexOutOfRange { src, dst });
        }
        self.insert(src, &[dst]).map(|added| added == 1)
    }

    /// Insert a batch of edges given in any order, duplicates allowed.
    ///
    /// Every edge is range-checked before anything is inserted, so an
    /// out-of-range batch changes nothing. The batch is then sorted and
    /// grouped by source, and each source goes through
    /// [`insert_edges_sorted`](Self::insert_edges_sorted) once. An error
    /// after the check (a full arena, a WAL failure) leaves the sources
    /// before it inserted and published.
    ///
    /// Returns the number of edges actually new.
    pub fn insert_edges(&mut self, edges: &mut [(u32, u32)]) -> Result<u64, InsertError> {
        let nv = self.graph.num_vertices();
        if let Some(&(src, dst)) = edges
            .iter()
            .find(|&&(s, d)| s as usize >= nv || d as usize >= nv)
        {
            return Err(InsertError::VertexOutOfRange { src, dst });
        }
        edges.sort_unstable();
        let mut dsts = std::mem::take(&mut self.state.batch_dsts);
        let mut inserted = 0;
        let mut result = Ok(());
        for run in edges.chunk_by(|a, b| a.0 == b.0) {
            dsts.clear();
            dsts.extend(run.iter().map(|&(_, d)| d));
            dsts.dedup();
            match self.insert(run[0].0, &dsts) {
                Ok(n) => inserted += n,
                Err(e) => {
                    result = Err(e);
                    break;
                }
            }
        }
        dsts.clear();
        dsts.shrink_to(SCRATCH_KEEP);
        self.state.batch_dsts = dsts;
        result.map(|()| inserted)
    }

    /// Insert every edge `(src, dst)` for `dst` in `dsts`, all or nothing,
    /// publishing `src`'s new tree once.
    ///
    /// Costs a new copy of each tree path the batch lands on, or a packed
    /// rebuild of a subtree where that is no larger: one new edge on a
    /// million-neighbor hub copies one path, a batch as large as the
    /// existing degree rebuilds the tree in one pass.
    ///
    /// Returns the number of edges actually new (duplicates are skipped).
    /// An empty `dsts` is a no-op, whatever `src` is.
    pub fn insert_edges_sorted(
        &mut self,
        src: u32,
        dsts: SortedDsts<'_>,
    ) -> Result<u64, InsertError> {
        let dsts = dsts.0;
        let nv = self.graph.num_vertices();
        // Ascending: the first offender is the first one out of range.
        let bad = match dsts {
            [] => return Ok(0),
            [first, ..] if src as usize >= nv => Some(first),
            _ => dsts.get(dsts.partition_point(|&d| (d as usize) < nv)),
        };
        if let Some(&dst) = bad {
            return Err(InsertError::VertexOutOfRange { src, dst });
        }
        self.insert(src, dsts)
    }

    /// Add `dsts` (in range, strictly ascending) to `src`. Everything that
    /// can fail comes before the first write.
    fn insert(&mut self, src: u32, dsts: &[u32]) -> Result<u64, InsertError> {
        #[cfg(feature = "wal")]
        if self.wal_error.is_some() {
            return Err(InsertError::WalAppend);
        }
        let arena = &self.graph.arena;
        let slot = &self.graph.roots[src as usize];
        let root = slot.load_own();
        let state = &mut *self.state;

        let Some(plan) = state.update.plan(arena, root, dsts) else {
            return Ok(0);
        };
        let (mode, mut space) = state
            .recycler
            .reserve(arena, plan)
            .ok_or(InsertError::ArenaFull)?;

        #[cfg(feature = "wal")]
        if let Some(wal) = state.wal.as_mut()
            && let Err(e) = wal.append_edges(src, state.update.new_values())
        {
            tracing::error!(error = %e, "WAL append failed");
            self.wal_error = Some(e);
            return Err(InsertError::WalAppend);
        }

        let root = state.update.apply(&mut space, root, mode);
        space.publish(slot, root);

        state.leaves.push(src);
        state.marks.push(src);
        for &d in state.update.new_values() {
            state.marks.push(d);
        }
        let added = state.update.new_values().len() as u64;
        self.added += added;
        Ok(added)
    }

    /// Commit this guard's inserts: fsync the WAL if one is attached, then
    /// publish the snapshot, edge count and dirty marks under the next
    /// epoch, which is returned.
    ///
    /// # Errors
    /// The log could not be made durable. Nothing of this guard is in it,
    /// the epoch did not advance and no snapshot shows its edges, but live
    /// reads may, so the graph is poisoned.
    pub fn commit(mut self) -> Result<Epoch, CommitError> {
        self.finish()
    }

    fn finish(&mut self) -> Result<Epoch, CommitError> {
        self.finished = true;
        #[cfg(feature = "wal")]
        if let Err(e) = self.sync_wal() {
            self.poison();
            return Err(CommitError::Wal(e));
        }

        let Self { graph, state, .. } = self;
        let state = &mut **state;
        let num_edges = self.added + graph.num_edges.0.load(Ordering::Relaxed);
        graph.num_edges.0.store(num_edges, Ordering::Relaxed);

        let leaves = state.leaves.sorted();
        let aside = (leaves.len() > IN_PLACE_LEAVES).then(|| {
            let mut table = graph.latest.get().table.clone();
            table.update(leaves, &graph.roots);
            table
        });
        // Marks go out before the epoch moves, and no drain can run until
        // the snapshot is out too.
        let marking = graph.dirty.marking();
        state.marks.commit(&marking);
        let epoch = if leaves.is_empty() {
            graph.epoch.advance()
        } else {
            let epoch = graph.latest.publish(&mut state.recycler.held, |c| {
                match aside {
                    Some(table) => c.table = table,
                    None => c.table.update(leaves, &graph.roots),
                }
                c.num_edges = num_edges;
                c.epoch = graph.epoch.advance();
                c.epoch
            });
            state.recycler.committed(epoch);
            epoch
        };
        drop(marking);
        // Free what this commit released, so the next guard starts with a
        // warm free list.
        state.recycler.flush(&graph.arena);

        state.leaves.clear();
        state.update.shrink(SCRATCH_KEEP);
        tracing::trace!(epoch = epoch.as_u64(), "DynamicGraph writer committed");
        Ok(epoch)
    }

    #[cfg(feature = "wal")]
    fn sync_wal(&mut self) -> Result<(), WalError> {
        if let Some(e) = self.wal_error.take() {
            return Err(e);
        }
        self.state.wal.as_mut().map_or(Ok(()), WalWriter::sync)
    }

    /// End the graph's write life and take this guard's records back out of
    /// the log.
    fn poison(&mut self) {
        self.graph.failed.store(true, Ordering::Release);
        #[cfg(feature = "wal")]
        if let Some(wal) = self.state.wal.as_mut()
            && let Err(e) = wal.rollback()
        {
            tracing::error!(error = %e, "failed to roll the WAL back to the last commit");
        }
    }

    /// Arena recycling counters.
    pub fn recycle_stats(&self) -> RecycleStats {
        self.state.recycler.stats()
    }
}

impl Drop for Writer<'_> {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        if std::thread::panicking() {
            // Published roots always point at fully built trees, so live
            // reads stay sound, but the guard's work may be half done.
            self.poison();
            tracing::warn!("DynamicGraph writer panicked — graph poisoned");
        } else if let Err(e) = self.finish() {
            tracing::error!(error = %e, "commit on drop failed — graph poisoned");
        }
    }
}

/// Strictly ascending destinations for
/// [`Writer::insert_edges_sorted`], proven so at construction — the insert
/// path merges on the order without re-checking it.
#[derive(Clone, Copy, Debug)]
pub struct SortedDsts<'a>(&'a [u32]);

impl<'a> SortedDsts<'a> {
    /// `dsts` if it is strictly ascending, else `None`.
    pub fn new(dsts: &'a [u32]) -> Option<Self> {
        dsts.windows(2).all(|w| w[0] < w[1]).then_some(Self(dsts))
    }

    /// Sort and deduplicate `dsts` in place.
    pub fn sort_dedup(dsts: &'a mut Vec<u32>) -> Self {
        dsts.sort_unstable();
        dsts.dedup();
        Self(dsts)
    }

    pub fn as_slice(&self) -> &'a [u32] {
        self.0
    }
}

/// Reason [`DynamicGraph::writer`] cannot hand out a writer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriterError {
    /// Another `Writer` is currently held by some thread.
    Busy,
    /// An earlier `Writer` panicked or could not commit; no further writes
    /// are allowed.
    Poisoned,
}

impl std::fmt::Display for WriterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Busy => f.write_str("DynamicGraph already has a writer"),
            Self::Poisoned => f.write_str(
                "DynamicGraph is poisoned (an earlier write panicked or could not be committed); \
                 reopen it from its WAL or rebuild it",
            ),
        }
    }
}

impl std::error::Error for WriterError {}

/// Error from [`Writer::insert_edge`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InsertError {
    /// The arena cannot hold the update. Garbage this guard produced may
    /// become reusable once it commits; otherwise make room with
    /// [`DynamicGraph::compact_with_capacity`].
    ArenaFull,
    /// `src` or `dst` is not a vertex of this graph
    /// (≥ `num_vertices`). The edge was not inserted.
    VertexOutOfRange { src: u32, dst: u32 },
    /// The WAL append for this edge failed. The edge was not published, and
    /// the guard refuses further inserts; [`Writer::commit`] returns the
    /// I/O error.
    #[cfg(feature = "wal")]
    WalAppend,
}

impl std::fmt::Display for InsertError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ArenaFull => write!(f, "C-tree arena is full"),
            Self::VertexOutOfRange { src, dst } => {
                write!(f, "edge ({src}, {dst}) references a vertex out of range")
            }
            #[cfg(feature = "wal")]
            Self::WalAppend => write!(f, "WAL append failed; edge not inserted"),
        }
    }
}

impl std::error::Error for InsertError {}

/// Why [`Writer::commit`] failed. Impossible without a WAL.
#[derive(Debug)]
#[non_exhaustive]
pub enum CommitError {
    /// The log could not be written or fsynced.
    #[cfg(feature = "wal")]
    Wal(WalError),
}

impl std::fmt::Display for CommitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            #[cfg(feature = "wal")]
            Self::Wal(ref e) => write!(f, "commit failed, edges are not durable: {e}"),
            #[cfg(not(feature = "wal"))]
            _ => f.write_str("commit failed"),
        }
    }
}

impl std::error::Error for CommitError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match *self {
            #[cfg(feature = "wal")]
            Self::Wal(ref e) => Some(e),
            #[cfg(not(feature = "wal"))]
            _ => None,
        }
    }
}

#[cfg(all(test, feature = "wal"))]
mod wal_tests {
    use super::*;
    use crate::wal::{BUF_CAPACITY, RECORD_LEN, WalWriter, replay};
    use std::path::Path;

    fn inject_fault(w: &mut Writer<'_>) {
        let wal: &mut WalWriter = w.state.wal.as_mut().unwrap();
        wal.inject_write_fault(0);
    }

    fn sources(path: &Path) -> Vec<u32> {
        let mut srcs = Vec::new();
        replay(path, |r| {
            srcs.push(r.src);
            Ok(())
        })
        .unwrap();
        srcs
    }

    #[test]
    fn a_failed_commit_is_reported_and_leaves_the_last_commit() {
        for explicit in [true, false] {
            let tmp = tempfile::NamedTempFile::new().unwrap();
            {
                let g = DynamicGraph::open_with_wal(tmp.path(), 16, 1 << 20).unwrap();
                let mut w = g.writer().unwrap();
                w.insert_edge(1, 2).unwrap();
                let committed = w.commit().unwrap();

                let mut w = g.writer().unwrap();
                w.insert_edge(3, 4).unwrap();
                inject_fault(&mut w);
                if explicit {
                    assert!(matches!(w.commit(), Err(CommitError::Wal(_))));
                } else {
                    drop(w);
                }
                assert!(g.is_poisoned());
                assert!(matches!(g.writer(), Err(WriterError::Poisoned)));
                assert!(matches!(g.wait_writer(), Err(WriterError::Poisoned)));
                assert_eq!(g.current_epoch(), committed);
                assert_eq!((g.num_edges(), g.acquire().num_edges()), (1, 1));
                assert!(!g.acquire().has_edge(3, 4));
                assert!(!g.is_dirty(3));
            }
            assert_eq!(sources(tmp.path()), [1]);
        }
    }

    #[test]
    fn a_failed_append_ends_the_guard_and_persists_none_of_it() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        // Stage records until the batch below no longer fits beside them,
        // so appending it must first spill — the step the fault fails.
        let staged = (BUF_CAPACITY / RECORD_LEN - 4) as u32;
        {
            let g = DynamicGraph::open_with_wal(tmp.path(), 1 << 12, 64 << 20).unwrap();
            let mut w = g.writer().unwrap();
            for i in 0..staged {
                w.insert_edge(i % 1024, 1024 + i / 1024).unwrap();
            }
            inject_fault(&mut w);
            let used = g.arena_used();
            let batch: Vec<u32> = (2048..2112).collect();
            let got = w.insert_edges_sorted(3000, SortedDsts::new(&batch).unwrap());
            assert_eq!(got, Err(InsertError::WalAppend));
            assert_eq!(g.degree(3000), 0, "the failed batch was published");
            assert_eq!(g.arena_used(), used, "the failed batch took slots");
            assert_eq!(
                w.insert_edge(1, 2),
                Err(InsertError::WalAppend),
                "a guard whose WAL failed must refuse further inserts"
            );
            assert!(w.commit().is_err());
            assert!(g.is_poisoned());
        }
        assert_eq!(sources(tmp.path()), []);
    }

    #[test]
    fn a_panicked_guard_leaves_no_records_however_many_it_logged() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let g = DynamicGraph::open_with_wal(tmp.path(), 1 << 12, 64 << 20).unwrap();
        g.writer().unwrap().insert_edge(9, 9).unwrap();
        let spilling = 2 * (BUF_CAPACITY / RECORD_LEN) as u32;
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut w = g.writer().unwrap();
            for i in 0..spilling {
                w.insert_edge(i % 1024, 1024 + i / 1024).unwrap();
            }
            panic!("mid-guard");
        }));
        assert!(panicked.is_err() && g.is_poisoned());
        drop(g);
        assert_eq!(sources(tmp.path()), [9]);
    }
}
