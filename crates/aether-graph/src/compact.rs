//! Full-graph compaction: parallel rebuild into a fresh arena.

use crate::arena::{Arena, Recycler};
use crate::ctree::{Fill, build_tree};
use crate::graph::DynamicGraph;
use crate::latest::Latest;
use crate::node::{Root, RootSlot, Slots};
use crate::parallel::{for_each, split_by_edges, split_lengths, threads_for};
use crate::snapshot::Commit;

impl DynamicGraph {
    /// Rebuild every vertex's C-tree into a fresh arena.
    ///
    /// Recycling already reuses superseded nodes, so this is not needed for
    /// steady ingest. It repacks half-full chunks (afterwards usage is ~6–10
    /// bytes per edge) and, through
    /// [`compact_with_capacity`](Self::compact_with_capacity), changes the
    /// arena's size.
    ///
    /// `&mut self` rules out concurrent readers, writers and live
    /// [`Snapshot`](crate::Snapshot)s. Peak transient memory is the new arena
    /// plus a CSR copy (~12 bytes per live edge): the old arena is freed only
    /// after the rebuild succeeds, so a failed compaction leaves the graph
    /// untouched.
    pub fn compact(&mut self) -> Result<(), CompactError> {
        self.compact_with_capacity(self.arena.capacity())
    }

    /// Like [`compact`](Self::compact), but the rebuilt trees go into an
    /// arena of `new_capacity` bytes: how to keep ingesting after
    /// [`ArenaFull`](crate::InsertError::ArenaFull).
    ///
    /// The rebuild is parallel. A tree's slot cost follows from its degree,
    /// so each thread gets a contiguous vertex range of about equal edge
    /// count and a private slot region of exactly the right size, and the
    /// capacity check happens up front.
    ///
    /// # Panics
    /// Panics if `new_capacity` is 0 or exceeds [`MAX_ARENA_BYTES`]
    /// (the [`new`](Self::new) contract).
    ///
    /// [`MAX_ARENA_BYTES`]: Self::MAX_ARENA_BYTES
    pub fn compact_with_capacity(&mut self, new_capacity: usize) -> Result<(), CompactError> {
        if self.is_poisoned() {
            return Err(CompactError::Poisoned);
        }
        let (offsets, edges) = self.snapshot_csr();
        let degree = |v: usize| (offsets[v + 1] - offsets[v]) as usize;

        let ranges = split_by_edges(&offsets, threads_for(edges.len()));
        let mut total = Slots::default();
        let regions: Vec<(Slots, Slots)> = ranges
            .iter()
            .map(|r| {
                let cost = r.clone().map(|v| Slots::for_len(degree(v)));
                let cost = cost.fold(Slots::default(), |a, b| a + b);
                let at = total;
                total = total + cost;
                (at, cost)
            })
            .collect();
        if total.bytes() > new_capacity {
            return Err(CompactError::ArenaFull);
        }

        let arena = Arena::new(new_capacity);
        let mut roots = vec![Root::EMPTY; self.num_vertices()];
        let outputs = split_lengths(&mut roots, ranges.iter().map(ExactSizeIterator::len));
        let jobs = ranges.into_iter().zip(regions).zip(outputs).collect();
        for_each(jobs, |((range, (at, cost)), out)| {
            // SAFETY: the arena is fresh, the regions are consecutive and
            // sum to `total`, which fits, and are committed below.
            let mut region = unsafe { arena.region(at, cost) };
            for (v, root) in range.zip(out) {
                let vals = &edges[offsets[v] as usize..offsets[v + 1] as usize];
                if !vals.is_empty() {
                    *root = build_tree(&mut region, vals, Fill::Packed).into();
                }
            }
        });
        // SAFETY: every region writer is done, and each built exactly the
        // slots its trees cost.
        unsafe { arena.commit_regions(total) };

        // Rebuilt in full — only now replace the live state.
        let epoch = self.current_epoch();
        self.arena = arena;
        self.roots = roots.into_iter().map(RootSlot::new).collect();
        self.latest = Latest::new(Commit::of_roots(&self.roots, self.num_edges(), epoch));
        self.state_mut().recycler = Recycler::new(epoch);
        Ok(())
    }
}

/// Reason [`DynamicGraph::compact`] refused to run or failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactError {
    /// The graph is poisoned (see [`crate::WriterError::Poisoned`]);
    /// compacting would carry its uncommitted edges over.
    Poisoned,
    /// The rebuilt trees did not fit in the requested capacity. The
    /// graph is unchanged; retry with a larger capacity.
    ArenaFull,
}

impl std::fmt::Display for CompactError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Poisoned => f.write_str("cannot compact a poisoned graph"),
            Self::ArenaFull => f.write_str("compacted trees exceed the requested arena capacity"),
        }
    }
}

impl std::error::Error for CompactError {}
