//! A C-tree on its own, without a graph around it.

use crate::arena::{Arena, RecycleStats, Recycler};
use crate::ctree::Update;
use crate::node::{Root, RootSlot};
use crate::writer::InsertError;
use aether_epoch::Epoch;

/// A sorted set of `u32`s stored as one C-tree in a private arena: the
/// graph's neighbor-list engine as a safe, single-threaded container, for
/// fuzzing and property tests. Any `u32` is a legal member.
pub struct CTreeSet {
    arena: Arena,
    recycler: Recycler,
    update: Update,
    root: RootSlot,
}

impl CTreeSet {
    /// An empty set over an arena of `arena_bytes`.
    ///
    /// # Panics
    /// As [`DynamicGraph::new`](crate::DynamicGraph::new) for the arena size.
    pub fn new(arena_bytes: usize) -> Self {
        let arena = Arena::new(arena_bytes);
        let mut recycler = Recycler::new(Epoch::ZERO);
        recycler.begin(&arena, Epoch::ZERO);
        Self {
            arena,
            recycler,
            update: Update::default(),
            root: RootSlot::new(Root::EMPTY),
        }
    }

    /// Add `val`; `Ok(false)` if it was already there.
    pub fn insert(&mut self, val: u32) -> Result<bool, InsertError> {
        self.extend_sorted(&[val]).map(|added| added == 1)
    }

    /// Add every value of a strictly ascending slice, all or nothing.
    /// Returns how many were new.
    ///
    /// # Panics
    /// Panics if `vals` is not strictly ascending.
    pub fn extend_sorted(&mut self, vals: &[u32]) -> Result<usize, InsertError> {
        assert!(vals.is_sorted_by(|a, b| a < b), "values must be ascending");
        let root = self.root.load_own();
        let Some(plan) = self.update.plan(&self.arena, root, vals) else {
            return Ok(0);
        };
        let (mode, mut space) = self
            .recycler
            .reserve(&self.arena, plan)
            .ok_or(InsertError::ArenaFull)?;
        let root = self.update.apply(&mut space, root, mode);
        space.publish(&self.root, root);
        Ok(self.update.new_values().len())
    }

    pub fn contains(&self, val: u32) -> bool {
        self.root.load_own().contains(&self.arena, val)
    }

    pub fn len(&self) -> usize {
        self.root.load_own().count(&self.arena)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The members, ascending.
    pub fn to_vec(&self) -> Vec<u32> {
        let mut out = Vec::new();
        self.root.load_own().collect_into(&self.arena, &mut out);
        out
    }

    /// Arena recycling counters.
    pub fn recycle_stats(&self) -> RecycleStats {
        self.recycler.stats()
    }
}
