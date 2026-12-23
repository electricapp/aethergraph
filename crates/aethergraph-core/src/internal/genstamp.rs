//! Sampling scratch shared by every neighbor sampler.
//!
//! - [`NodeSet`] — a batch's nodes in discovery order, deduplicated by a
//!   [`GenDedup`] that resets with a counter bump instead of an O(n) clear.
//! - [`Picker`] — uniform index draws, with or without replacement.
//! - [`WyRand`] — the sampling PRNG.
//!
//! These calls sit inside per-edge loops, so they are all inlined.

use crate::graph::NodeId;
use crate::internal::prefetch::prefetch_read;
use crate::loader::{ALL_NEIGHBORS, planned_capacity};
use rustc_hash::{FxHashMap, FxHashSet};

/// How many frontier entries ahead the hop loops prefetch a node's offset
/// word; its first edge line follows at half this distance.
pub(crate) const FRONTIER_PREFETCH_DIST: usize = 4;

/// Dense generation-stamped dedup table mapping global node IDs to local
/// indices for one sampling pass.
///
/// Each slot packs the generation tag in the high 32 bits and the local
/// index in the low 32, so a dedup probe touches exactly one cache line
/// instead of two parallel arrays. Call [`GenSlots::begin`] before the first
/// probe of each pass: it invalidates every prior entry with a counter bump,
/// paying the O(n) `fill` only when the u32 generation wraps.
pub(crate) struct GenSlots {
    slots: Vec<u64>,
    generation: u32,
}

impl GenSlots {
    /// Table covering global IDs `0..len`, with no pass begun yet.
    pub(crate) fn new(len: usize) -> Self {
        Self {
            slots: vec![0u64; len],
            generation: 0,
        }
    }

    /// Pack a generation tag and local index into one dedup-slot word.
    #[inline(always)]
    const fn pack_slot(generation: u32, idx: u32) -> u64 {
        ((generation as u64) << 32) | idx as u64
    }

    /// Start a new sampling pass, invalidating all entries from prior passes.
    #[inline(always)]
    pub(crate) fn begin(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.slots.fill(0);
            self.generation = 1;
        }
    }

    /// Probe for `global`; on a miss, record it with local index
    /// `next_local`. Returns `(local index, inserted)`.
    #[inline(always)]
    pub(crate) fn probe_or_insert(&mut self, global: NodeId, next_local: u32) -> (u32, bool) {
        let i = global as usize;
        let slot = self.slots[i];
        if (slot >> 32) as u32 == self.generation {
            (slot as u32, false)
        } else {
            self.slots[i] = Self::pack_slot(self.generation, next_local);
            (next_local, true)
        }
    }

    /// Local index of `global` if it was recorded in the current pass.
    #[inline(always)]
    pub(crate) fn get(&self, global: NodeId) -> Option<u32> {
        let slot = *self.slots.get(global as usize)?;
        ((slot >> 32) as u32 == self.generation).then_some(slot as u32)
    }
}

/// Two-mode node dedup: a dense [`GenSlots`] table when the ID space is
/// small enough (one random array load per probe), or an `FxHashMap` when a
/// dense table would waste memory and cache on a sparse sample (the map pays
/// hash + bucket walk, ~3-5x slower per probe). The caller picks the mode at
/// construction; both expose the same probe/reset surface.
pub(crate) enum GenDedup {
    Dense(GenSlots),
    Map(FxHashMap<NodeId, u32>),
}

impl GenDedup {
    /// Start a new sampling pass (dense: generation bump; map: clear,
    /// keeping capacity).
    #[inline(always)]
    pub(crate) fn begin(&mut self) {
        match self {
            Self::Dense(slots) => slots.begin(),
            Self::Map(map) => map.clear(),
        }
    }

    /// Probe for `global`; on a miss, record it with local index
    /// `next_local`. Returns `(local index, inserted)`.
    #[inline(always)]
    pub(crate) fn probe_or_insert(&mut self, global: NodeId, next_local: u32) -> (u32, bool) {
        match self {
            Self::Dense(slots) => slots.probe_or_insert(global, next_local),
            Self::Map(map) => match map.entry(global) {
                std::collections::hash_map::Entry::Occupied(e) => (*e.get(), false),
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(next_local);
                    (next_local, true)
                }
            },
        }
    }

    /// Local index of `global` if it was recorded in the current pass.
    #[inline(always)]
    pub(crate) fn get(&self, global: NodeId) -> Option<u32> {
        match self {
            Self::Dense(slots) => slots.get(global),
            Self::Map(map) => map.get(&global).copied(),
        }
    }

    /// Hint that `global` is about to be probed.
    #[inline(always)]
    pub(crate) fn prefetch(&self, global: NodeId) {
        if let Self::Dense(slots) = self
            && let Some(slot) = slots.slots.get(global as usize)
        {
            prefetch_read(slot);
        }
    }
}

/// A batch's nodes in discovery order, and the local index of each.
pub(crate) struct NodeSet {
    dedup: GenDedup,
    ids: Vec<NodeId>,
}

impl NodeSet {
    /// A set over IDs `0..num_nodes`: a direct table up to `dense_max`
    /// nodes, a hash map past it.
    pub(crate) fn new(num_nodes: usize, dense_max: usize) -> Self {
        Self {
            dedup: if num_nodes <= dense_max {
                GenDedup::Dense(GenSlots::new(num_nodes))
            } else {
                GenDedup::Map(FxHashMap::default())
            },
            ids: Vec::new(),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.ids.clear();
        self.dedup.begin();
    }

    /// Forget which IDs are present but keep the nodes: IDs registered from
    /// here on get their own entries after them.
    pub(crate) fn isolate(&mut self) {
        self.dedup.begin();
    }

    /// Add `id` unless present. Returns `(local index, is new)`.
    #[inline(always)]
    pub(crate) fn register(&mut self, id: NodeId) -> (u32, bool) {
        let (local, is_new) = self.dedup.probe_or_insert(id, self.ids.len() as u32);
        if is_new {
            self.ids.push(id);
        }
        (local, is_new)
    }

    /// Local index of `id` when present.
    #[inline(always)]
    pub(crate) fn local(&self, id: NodeId) -> Option<u32> {
        self.dedup.get(id)
    }

    /// Hint that `id` is about to be registered.
    #[inline(always)]
    pub(crate) fn prefetch(&self, id: NodeId) {
        self.dedup.prefetch(id);
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.ids.len()
    }

    #[inline(always)]
    pub(crate) fn ids(&self) -> &[NodeId] {
        &self.ids
    }

    /// Hand the nodes over, leaving a buffer sized for a similar batch.
    pub(crate) fn take(&mut self, floor: usize) -> Vec<NodeId> {
        let next = Vec::with_capacity(planned_capacity(self.ids.len(), floor));
        std::mem::replace(&mut self.ids, next)
    }
}

/// Generation-stamped membership block for Floyd's sampling without
/// replacement over degrees <= 256. Call [`FloydStamps::begin`] once per
/// sampled node: reuse is a counter bump, not an O(n) clear; the `fill` runs
/// only when the u32 generation wraps.
pub(crate) struct FloydStamps {
    stamp: [u32; 256],
    generation: u32,
}

impl FloydStamps {
    pub(crate) fn new() -> Self {
        Self {
            stamp: [0u32; 256],
            generation: 0,
        }
    }

    /// Start a new per-node sample, invalidating all stamps from prior ones.
    #[inline(always)]
    pub(crate) fn begin(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.stamp.fill(0);
            self.generation = 1;
        }
    }

    /// Mark index `i` as taken. Returns `true` if it was not yet taken in
    /// the current sample.
    #[inline(always)]
    pub(crate) fn test_and_set(&mut self, i: usize) -> bool {
        if self.stamp[i] != self.generation {
            self.stamp[i] = self.generation;
            true
        } else {
            false
        }
    }
}

/// Draws this wide keep their own set: clearing a set costs its capacity,
/// so one hub's thousands of picks must not slow every later small draw.
const WIDE_DRAW: usize = 1024;

/// Uniform index draws from one seeded stream.
pub(crate) struct Picker {
    rng: WyRand,
    stamps: FloydStamps,
    taken: FxHashSet<usize>,
    taken_wide: FxHashSet<usize>,
}

impl Picker {
    pub(crate) fn new(seed: u64) -> Self {
        Self {
            rng: WyRand::new(seed),
            stamps: FloydStamps::new(),
            taken: FxHashSet::default(),
            taken_wide: FxHashSet::default(),
        }
    }

    #[inline]
    pub(crate) fn reseed(&mut self, seed: u64) {
        self.rng = WyRand::new(seed);
    }

    #[inline(always)]
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.rng.next_u64()
    }

    /// Uniform integer in `[0, n)` (multiply-shift), wide enough for any `n`.
    #[inline(always)]
    fn below(&mut self, n: usize) -> usize {
        let n = n as u64;
        if n <= 1 << 32 {
            ((u64::from(self.rng.next_u32()) * n) >> 32) as usize
        } else {
            ((u128::from(self.rng.next_u64()) * u128::from(n)) >> 64) as usize
        }
    }

    /// Pass `k` indices of `0..n` to `pick`: independent draws with
    /// `replace`, distinct ones without. [`ALL_NEIGHBORS`], or a distinct
    /// draw of at least `n`, passes every index once.
    #[inline(always)]
    pub(crate) fn draw(&mut self, n: usize, k: usize, replace: bool, mut pick: impl FnMut(usize)) {
        if k == ALL_NEIGHBORS || (!replace && k >= n) {
            (0..n).for_each(pick);
        } else if replace {
            if n > 0 {
                (0..k).for_each(|_| pick(self.below(n)));
            }
        } else if n <= 256 {
            self.stamps.begin();
            for i in (n - k)..n {
                let j = self.below(i + 1);
                pick(if self.stamps.test_and_set(j) {
                    j
                } else {
                    self.stamps.test_and_set(i);
                    i
                });
            }
        } else {
            // Floyd: O(k) at any degree.
            let mut taken = std::mem::take(if k > WIDE_DRAW {
                &mut self.taken_wide
            } else {
                &mut self.taken
            });
            taken.clear();
            for i in (n - k)..n {
                let j = self.below(i + 1);
                pick(if taken.insert(j) {
                    j
                } else {
                    taken.insert(i);
                    i
                });
            }
            *(if k > WIDE_DRAW {
                &mut self.taken_wide
            } else {
                &mut self.taken
            }) = taken;
        }
    }
}

/// Ultra-fast wyrand PRNG - simpler and faster than xoshiro for our use case.
/// Based on wyhash: https://github.com/wangyi-fudan/wyhash
#[derive(Clone)]
pub(crate) struct WyRand {
    state: u64,
}

impl WyRand {
    #[inline(always)]
    pub(crate) fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline(always)]
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0xa0761d6478bd642f);
        let t = u128::from(self.state).wrapping_mul(u128::from(self.state ^ 0xe7037ed1a0b428db));
        ((t >> 64) ^ t) as u64
    }

    #[inline(always)]
    pub(crate) fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gen_slots_dedup_within_and_across_passes() {
        let mut slots = GenSlots::new(8);
        slots.begin();
        assert_eq!(slots.probe_or_insert(3, 0), (0, true));
        assert_eq!(slots.probe_or_insert(5, 1), (1, true));
        assert_eq!(slots.probe_or_insert(3, 2), (0, false));

        // A new pass forgets everything.
        slots.begin();
        assert_eq!(slots.probe_or_insert(3, 0), (0, true));
    }

    #[test]
    fn gen_dedup_map_mode_matches_dense_mode() {
        let mut dense = GenDedup::Dense(GenSlots::new(16));
        let mut map = GenDedup::Map(FxHashMap::default());
        for d in [&mut dense, &mut map] {
            d.begin();
            assert_eq!(d.probe_or_insert(7, 0), (0, true));
            assert_eq!(d.probe_or_insert(2, 1), (1, true));
            assert_eq!(d.probe_or_insert(7, 2), (0, false));
            assert_eq!(d.get(7), Some(0));
            assert_eq!(d.get(3), None);
            d.begin();
            assert_eq!(d.get(7), None);
            assert_eq!(d.probe_or_insert(2, 0), (0, true));
        }
    }

    #[test]
    fn floyd_stamps_reset_on_begin() {
        let mut stamps = FloydStamps::new();
        stamps.begin();
        assert!(stamps.test_and_set(10));
        assert!(!stamps.test_and_set(10));
        stamps.begin();
        assert!(stamps.test_and_set(10));
    }

    #[test]
    fn floyd_stamps_survive_generation_wrap() {
        let mut stamps = FloydStamps::new();
        stamps.generation = u32::MAX;
        stamps.stamp[4] = u32::MAX;
        stamps.begin(); // wraps: fill(0), generation = 1
        assert_eq!(stamps.generation, 1);
        assert!(stamps.test_and_set(4));
    }

    #[test]
    fn gen_slots_survive_generation_wrap() {
        let mut slots = GenSlots::new(4);
        slots.generation = u32::MAX;
        slots.slots[2] = GenSlots::pack_slot(u32::MAX, 9);
        slots.begin(); // wraps: fill(0), generation = 1
        assert_eq!(slots.generation, 1);
        assert_eq!(slots.probe_or_insert(2, 0), (0, true));
    }

    /// Every index is equally likely in each draw mode, on both sides of the
    /// stamp/set boundary.
    #[test]
    fn draws_are_uniform_and_distinct_when_asked() {
        let mut picker = Picker::new(7);
        for (n, k, replace) in [
            (20, 5, false),
            (20, 5, true),
            (300, 30, false),
            (300, 30, true),
        ] {
            let rounds = 60_000 / k;
            let mut hits = vec![0u32; n];
            for _ in 0..rounds {
                let mut seen = FxHashSet::default();
                let mut count = 0;
                picker.draw(n, k, replace, |i| {
                    hits[i] += 1;
                    seen.insert(i);
                    count += 1;
                });
                assert_eq!(count, k);
                assert!(replace || seen.len() == k, "n={n} k={k}: repeated index");
            }
            // Chi-square against uniform; the bound is far past the 1e-6 tail.
            let expected = (rounds * k) as f64 / n as f64;
            let chi2: f64 = hits
                .iter()
                .map(|&h| (f64::from(h) - expected).powi(2) / expected)
                .sum();
            assert!(
                chi2 < 2.0 * n as f64 + 60.0,
                "n={n} k={k} replace={replace}: chi2 {chi2:.0}"
            );
        }
    }

    #[test]
    fn asking_for_everything_yields_each_index_once() {
        let mut picker = Picker::new(1);
        for (n, k, replace) in [(5, ALL_NEIGHBORS, true), (5, 9, false), (0, 3, true)] {
            let mut got = Vec::new();
            picker.draw(n, k, replace, |i| got.push(i));
            assert_eq!(got, (0..n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn isolated_nodes_get_their_own_entries() {
        for dense_max in [0, 16] {
            let mut set = NodeSet::new(16, dense_max);
            set.clear();
            assert_eq!(set.register(3), (0, true));
            assert_eq!(set.register(3), (0, false));
            set.isolate();
            assert_eq!(set.local(3), None);
            assert_eq!(set.register(3), (1, true));
            assert_eq!(set.ids(), &[3, 3]);
        }
    }

    #[test]
    fn wyrand_is_deterministic_per_seed() {
        let mut a = WyRand::new(42);
        let mut b = WyRand::new(42);
        for _ in 0..16 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        assert_eq!(WyRand::new(7).next_u32(), WyRand::new(7).next_u64() as u32);
    }
}
