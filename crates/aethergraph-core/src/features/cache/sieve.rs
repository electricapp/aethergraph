//! SIEVE eviction for one cache tier (GPU or CPU).
//!
//! Entries sit in one insertion-ordered queue. Each carries a `visited`
//! bit that a hit sets. Eviction walks a *hand* from the oldest entry
//! toward the newest: a visited entry has its bit cleared and is stepped
//! over, an unvisited one is evicted. The hand keeps its position between
//! evictions and retained entries do not move — that lazy promotion is
//! what separates SIEVE from CLOCK, and it is why a node has to survive a
//! full sweep to stay resident.
//!
//! The property that matters for sampling: one-hit-wonders (nodes touched
//! by a single batch and never again) are inserted at the head and reach
//! the hand still unvisited, so they leave without ever displacing a hub.
//! Under a power-law degree distribution most sampled nodes are exactly
//! that, so the cache stops churning on them.

use super::slab::RowSlab;
use crate::graph::NodeId;
use ahash::AHashMap;
use rustc_hash::FxHashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Sentinel for "no entry" in the intrusive queue links.
const NIL: u32 = u32::MAX;

/// One cached row's place in the queue.
///
/// Indexed by the entry's slab row, so the queue needs no allocator of its
/// own — [`RowSlab`] already recycles those indices.
struct Link {
    node: NodeId,
    /// Set on a hit. Atomic because the hit path runs under the tier's READ
    /// lock; a hit needing the write lock would serialize every concurrent
    /// loader on one lock.
    visited: AtomicBool,
    /// Resident but outside the queue, so eviction never meets it.
    pinned: bool,
    /// Toward the tail (older).
    prev: u32,
    /// Toward the head (newer).
    next: u32,
}

impl Link {
    fn vacant() -> Self {
        Self {
            node: 0,
            visited: AtomicBool::new(false),
            pinned: false,
            prev: NIL,
            next: NIL,
        }
    }
}

/// A resident row, as [`SieveCache::get`] found it.
pub(super) struct Hit<'a> {
    pub(super) row: &'a [f32],
    pub(super) pinned: bool,
    /// An earlier hit had already marked the entry since the hand last
    /// passed it.
    pub(super) revisited: bool,
}

/// SIEVE-evicted cache for a single tier.
///
/// `get()` is O(1), takes `&self`, and is called under a read lock.
/// Eviction is O(1) amortized: the hand clears each bit it steps over, and
/// only evictable entries are in the queue it walks.
pub(super) struct SieveCache {
    capacity: usize,
    /// Node to slab row, which is also its index into `links`.
    cache: AHashMap<NodeId, u32>,
    /// Row storage for resident entries.
    slab: RowSlab,
    /// Queue links, indexed by slab row.
    links: Vec<Link>,
    /// Newest entry; inserts land here.
    head: u32,
    /// Oldest entry; the hand wraps back to here.
    tail: u32,
    /// Next eviction candidate. Deliberately NOT reset by inserts or
    /// retentions — it resumes where the previous eviction left it.
    hand: u32,
    /// Static frequencies from a warmup pass.
    warmup_freq: Option<Arc<AHashMap<NodeId, u32>>>,
    /// Nodes never evicted once resident.
    pinned: FxHashSet<NodeId>,
    evictions: u64,
}

impl SieveCache {
    pub(super) fn new(
        capacity: usize,
        dim: usize,
        warmup_freq: Option<Arc<AHashMap<NodeId, u32>>>,
    ) -> Self {
        Self {
            capacity,
            cache: AHashMap::with_capacity(capacity),
            slab: RowSlab::new(dim),
            links: Vec::with_capacity(capacity),
            head: NIL,
            tail: NIL,
            hand: NIL,
            warmup_freq,
            pinned: FxHashSet::default(),
            evictions: 0,
        }
    }

    /// Shared-access hit path: one map probe, and one relaxed store the
    /// first time a hit finds the entry unmarked.
    pub(super) fn get(&self, node: NodeId) -> Option<Hit<'_>> {
        let &row = self.cache.get(&node)?;
        let link = &self.links[row as usize];
        let revisited = link.visited.load(Ordering::Relaxed);
        if !revisited {
            link.visited.store(true, Ordering::Relaxed);
        }
        Some(Hit {
            row: self.slab.row(row),
            pinned: link.pinned,
            revisited,
        })
    }

    /// Store `node`'s row, evicting at capacity. An evicted row goes to
    /// `demote` before its slot is reused.
    ///
    /// Returns `false`, storing nothing, when every resident entry is
    /// pinned or the tier has no capacity.
    #[must_use]
    pub(super) fn insert(
        &mut self,
        node: NodeId,
        features: &[f32],
        demote: impl FnOnce(NodeId, &[f32]),
    ) -> bool {
        debug_assert_eq!(features.len(), self.slab.dim);
        if let Some(&row) = self.cache.get(&node) {
            self.links[row as usize]
                .visited
                .store(true, Ordering::Relaxed);
            self.slab.row_mut(row).copy_from_slice(features);
            return true;
        }
        if self.cache.len() >= self.capacity && !self.evict(demote) {
            return false;
        }

        let row = self.slab.alloc();
        self.slab.row_mut(row).copy_from_slice(features);
        if self.links.len() <= row as usize {
            self.links.resize_with(row as usize + 1, Link::vacant);
        }
        // A node the warmup pass saw enters already visited, so it gets one
        // sweep of grace instead of competing with cold arrivals on its
        // first pass.
        let warm = self
            .warmup_freq
            .as_ref()
            .and_then(|freq| freq.get(&node))
            .is_some_and(|&f| f > 0);
        let pinned = self.pinned.contains(&node);
        let link = &mut self.links[row as usize];
        link.node = node;
        link.visited = AtomicBool::new(warm);
        link.pinned = pinned;
        if !pinned {
            self.push_head(row);
        }
        self.cache.insert(node, row);
        true
    }

    /// Drop `node` from the tier, if resident. Returns whether it was.
    pub(super) fn remove(&mut self, node: NodeId) -> bool {
        let Some(row) = self.cache.remove(&node) else {
            return false;
        };
        if !self.links[row as usize].pinned {
            self.unlink(row);
        }
        self.slab.release(row);
        true
    }

    /// Move `node`'s row into `into` and drop it from the tier. Returns
    /// whether it was resident.
    pub(super) fn take(&mut self, node: NodeId, into: &mut [f32]) -> bool {
        let Some(&row) = self.cache.get(&node) else {
            return false;
        };
        into.copy_from_slice(self.slab.row(row));
        self.remove(node)
    }

    /// Advance the hand to the first unvisited entry, evict it, and pass it
    /// to `demote`. Returns whether there was anything to evict.
    ///
    /// The hand clears each bit it steps over and nothing sets one during
    /// the walk, so a second lap always finds a victim.
    fn evict(&mut self, demote: impl FnOnce(NodeId, &[f32])) -> bool {
        loop {
            if self.hand == NIL {
                self.hand = self.tail;
            }
            if self.hand == NIL {
                return false;
            }
            let cur = self.hand;
            let link = &mut self.links[cur as usize];
            if std::mem::take(link.visited.get_mut()) {
                self.hand = link.next;
                continue;
            }

            let node = link.node;
            demote(node, self.slab.row(cur));
            self.evictions += 1;
            self.remove(node);
            return true;
        }
    }

    /// Remove `r` from the queue, mending its neighbours' links. A hand
    /// parked on it steps to the next entry.
    fn unlink(&mut self, r: u32) {
        let (prev, next) = {
            let link = &self.links[r as usize];
            (link.prev, link.next)
        };
        if self.hand == r {
            self.hand = next;
        }
        if prev != NIL {
            self.links[prev as usize].next = next;
        } else {
            self.tail = next;
        }
        if next != NIL {
            self.links[next as usize].prev = prev;
        } else {
            self.head = prev;
        }
        let link = &mut self.links[r as usize];
        link.prev = NIL;
        link.next = NIL;
    }

    /// Splice `r` in as the newest entry.
    fn push_head(&mut self, r: u32) {
        let old_head = self.head;
        {
            let link = &mut self.links[r as usize];
            link.prev = old_head;
            link.next = NIL;
        }
        if old_head != NIL {
            self.links[old_head as usize].next = r;
        } else {
            self.tail = r;
        }
        self.head = r;
    }

    /// Never evict `node`, whether it is resident now or arrives later.
    pub(super) fn pin(&mut self, node: NodeId) {
        if self.pinned.insert(node)
            && let Some(&row) = self.cache.get(&node)
        {
            self.unlink(row);
            self.links[row as usize].pinned = true;
        }
    }

    /// Make `node` evictable again, as the newest entry.
    #[cfg(test)]
    pub(super) fn unpin(&mut self, node: NodeId) {
        if self.pinned.remove(&node)
            && let Some(&row) = self.cache.get(&node)
        {
            self.links[row as usize].pinned = false;
            self.push_head(row);
        }
    }

    /// Rows evicted since the tier was built.
    pub(super) fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Whether `node` is resident, without counting as a hit.
    pub(super) fn contains(&self, node: NodeId) -> bool {
        self.cache.contains_key(&node)
    }

    pub(super) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(super) fn len(&self) -> usize {
        self.cache.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cache(capacity: usize) -> SieveCache {
        SieveCache::new(capacity, 1, None)
    }

    fn insert(c: &mut SieveCache, node: NodeId) -> Option<NodeId> {
        let mut victim = None;
        let stored = c.insert(node, &[node as f32], |v, row| {
            assert_eq!(row, &[v as f32], "victim handed over with its own row");
            victim = Some(v);
        });
        assert!(stored, "unexpected refusal");
        victim
    }

    #[test]
    fn evicts_in_insertion_order_when_nothing_was_hit() {
        let mut c = cache(3);
        for n in 0..3 {
            assert_eq!(insert(&mut c, n), None);
        }
        // Oldest first, since no entry was ever visited.
        assert_eq!(insert(&mut c, 3), Some(0));
        assert_eq!(insert(&mut c, 4), Some(1));
    }

    /// The whole point of the policy: a hit buys an entry one sweep, and
    /// the cold neighbour is taken instead.
    #[test]
    fn a_hit_defers_eviction_to_the_next_unvisited_entry() {
        let mut c = cache(3);
        for n in 0..3 {
            insert(&mut c, n);
        }
        assert!(c.get(0).is_some());

        // 0 is visited, so the hand clears its bit and takes 1 instead.
        assert_eq!(insert(&mut c, 3), Some(1));
        assert!(c.get(0).is_some(), "0 should have survived");
    }

    /// Retained entries stay where they are — they are not promoted to the
    /// head as LRU would. The hand therefore leaves a survivor *behind*
    /// it, and keeps working through newer entries; the survivor is not
    /// reconsidered until the hand wraps. This is the lazy-promotion
    /// half of the policy, and it is why a hit is cheap: nothing is
    /// relinked on the hit path.
    #[test]
    fn a_survivor_stays_put_behind_the_hand() {
        let mut c = cache(3);
        for n in 0..3 {
            insert(&mut c, n);
        }
        c.get(0);

        // The hand clears 0's bit, steps over it, and takes 1. From here
        // it is positioned past 0 and chases the newer entries.
        assert_eq!(insert(&mut c, 3), Some(1));
        assert_eq!(insert(&mut c, 4), Some(2));
        assert_eq!(insert(&mut c, 5), Some(3));
        assert!(c.get(0).is_some(), "survivor should sit behind the hand");
    }

    /// When every resident entry has been hit, the sweep clears all the
    /// bits, runs off the head, wraps to the oldest, and evicts there — so
    /// a uniformly-hot cache degrades to FIFO rather than refusing to
    /// evict or spinning.
    #[test]
    fn a_full_sweep_clears_bits_then_wraps_to_the_oldest() {
        let mut c = cache(3);
        for n in 0..3 {
            insert(&mut c, n);
        }
        for n in 0..3 {
            assert!(c.get(n).is_some());
        }

        assert_eq!(insert(&mut c, 3), Some(0));
        assert!(c.get(1).is_some());
        assert!(c.get(2).is_some());
    }

    /// With no hits at all the hand advances one entry per eviction from
    /// the oldest end, so the policy degenerates to FIFO.
    #[test]
    fn degenerates_to_fifo_without_hits() {
        let mut c = cache(3);
        for n in 0..3 {
            insert(&mut c, n);
        }
        for (step, expected) in [(3u32, 0u32), (4, 1), (5, 2), (6, 3)] {
            assert_eq!(insert(&mut c, step), Some(expected));
        }
    }

    #[test]
    fn pinned_entries_are_stepped_over() {
        let mut c = cache(3);
        for n in 0..3 {
            insert(&mut c, n);
        }
        c.pin(0);

        assert_eq!(insert(&mut c, 3), Some(1));
        assert!(c.get(0).is_some(), "pinned node must stay resident");
    }

    /// Pinned rows are not in the queue at all, so a nearly fully pinned
    /// tier evicts without walking them.
    #[test]
    fn pinned_entries_are_outside_the_queue() {
        let mut c = cache(1000);
        for n in 0..999 {
            c.pin(n);
        }
        for n in 0..1000 {
            insert(&mut c, n);
        }
        assert_eq!((c.head, c.tail), (c.cache[&999], c.cache[&999]));
        for n in 1000..1100 {
            assert_eq!(insert(&mut c, n), Some(n - 1));
        }
        assert_eq!(c.len(), 1000);
        assert!(c.remove(5), "a pinned row can still be dropped");
        assert_eq!(insert(&mut c, 2000), None);
        assert_eq!(insert(&mut c, 2001), Some(1099));
    }

    /// Pinning a resident entry takes it out of the queue even when the
    /// hand is parked on it.
    #[test]
    fn pinning_under_the_hand_moves_the_hand() {
        let mut c = cache(3);
        for n in 0..3 {
            insert(&mut c, n);
        }
        assert_eq!(insert(&mut c, 3), Some(0));
        assert_eq!(c.hand, c.cache[&1]);
        c.pin(1);
        assert_eq!(insert(&mut c, 4), Some(2));
        assert!(c.get(1).unwrap().pinned);
    }

    #[test]
    fn a_second_hit_reports_revisited_until_the_hand_passes() {
        let mut c = cache(2);
        insert(&mut c, 0);
        insert(&mut c, 1);
        assert!(!c.get(0).unwrap().revisited);
        assert!(c.get(0).unwrap().revisited);
        // The sweep clears 0 and evicts 1.
        assert_eq!(insert(&mut c, 2), Some(1));
        assert!(!c.get(0).unwrap().revisited);
    }

    #[test]
    fn take_returns_the_row_and_frees_the_slot() {
        let mut c = cache(2);
        insert(&mut c, 7);
        let mut row = [0.0];
        assert!(c.take(7, &mut row));
        assert_eq!((row, c.len()), ([7.0], 0));
        assert!(!c.take(7, &mut row));
    }

    #[test]
    fn refuses_when_every_entry_is_pinned() {
        let mut c = cache(2);
        insert(&mut c, 0);
        insert(&mut c, 1);
        c.pin(0);
        c.pin(1);

        assert!(!c.insert(9, &[9.0], |_, _| panic!("nothing to evict")));
        assert_eq!(c.len(), 2);
    }

    #[test]
    fn unpinning_restores_evictability() {
        let mut c = cache(2);
        insert(&mut c, 0);
        insert(&mut c, 1);
        c.pin(0);
        c.pin(1);
        assert!(!c.insert(9, &[9.0], |_, _| panic!("nothing to evict")));

        c.unpin(0);
        assert_eq!(insert(&mut c, 9), Some(0));
    }

    #[test]
    fn warm_nodes_enter_with_a_sweep_of_grace() {
        let mut warmup = AHashMap::new();
        warmup.insert(0u32, 50);
        let mut c = SieveCache::new(3, 1, Some(Arc::new(warmup)));
        for n in 0..3 {
            insert(&mut c, n);
        }

        // 0 entered visited, so the first sweep clears it and takes 1.
        assert_eq!(insert(&mut c, 3), Some(1));
        assert!(c.get(0).is_some());
    }

    #[test]
    fn reinsert_updates_row_without_growing_the_queue() {
        let mut c = cache(2);
        insert(&mut c, 0);
        assert!(c.insert(0, &[42.0], |_, _| panic!("already resident")));
        assert_eq!(c.len(), 1);
        assert_eq!(c.get(0).unwrap().row, &[42.0]);
    }

    /// Hit rate on a skewed key distribution, which is what neighbour
    /// sampling produces: a few hub nodes are requested constantly while a
    /// long tail is touched once and never again.
    ///
    /// Run with `--nocapture` to see the rate; the assertion is a floor
    /// that catches a policy regression rather than a tuned target.
    #[test]
    fn hit_rate_on_a_skewed_workload() {
        const CAPACITY: usize = 1_000;
        const KEYS: u64 = 20_000;
        const REQUESTS: usize = 200_000;

        let mut c = cache(CAPACITY);
        // Deterministic Zipf-like draw: cube a uniform sample so low
        // (hot) keys dominate, without pulling in an RNG dependency.
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut hits = 0usize;
        // A clairvoyant cache pinned to the CAPACITY hottest keys would
        // serve exactly the requests that land in that range, so this is
        // the ceiling any policy can reach on this trace. Comparing
        // against it keeps the assertion meaningful when the distribution
        // is tuned, instead of hard-coding a rate that silently stops
        // meaning anything.
        let mut oracle_hits = 0usize;

        for _ in 0..REQUESTS {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let u = (state >> 11) as f64 / (1u64 << 53) as f64;
            let key = ((u * u * u) * KEYS as f64) as u32 % KEYS as u32;

            if (key as usize) < CAPACITY {
                oracle_hits += 1;
            }
            if c.get(key).is_some() {
                hits += 1;
            } else {
                insert(&mut c, key);
            }
        }

        let rate = hits as f64 / REQUESTS as f64;
        let oracle = oracle_hits as f64 / REQUESTS as f64;
        let efficiency = rate / oracle;
        println!(
            "sieve hit rate: {rate:.4} ({hits}/{REQUESTS}); \
             oracle {oracle:.4}; efficiency {efficiency:.3}"
        );
        assert!(
            efficiency > 0.75,
            "hit rate {rate:.4} is only {efficiency:.3} of the {oracle:.4} ceiling"
        );
    }

    /// Removal frees the slot and the row, keeps the queue intact, and moves
    /// a hand parked on the removed entry to its neighbour.
    #[test]
    fn remove_unlinks_and_frees_the_slot() {
        let mut c = cache(3);
        for n in 0..3 {
            insert(&mut c, n);
        }
        // Evicting 1 leaves the hand on 2, so removing 2 is the
        // parked-hand case.
        c.get(0);
        assert_eq!(insert(&mut c, 3), Some(1));
        assert_eq!(c.hand, c.cache[&2]);
        assert!(c.remove(2));
        assert!(!c.remove(2), "second removal is a no-op");
        assert_eq!(c.len(), 2);
        assert!(c.get(2).is_none());

        // The freed slot is reused without evicting anyone.
        assert_eq!(insert(&mut c, 4), None);
        assert_eq!(c.len(), 3);

        let mut seen = 0usize;
        let mut cur = c.tail;
        while cur != NIL {
            seen += 1;
            cur = c.links[cur as usize].next;
        }
        assert_eq!(seen, c.len());
    }

    /// Slab rows are recycled, and the queue is indexed by row — so a long
    /// churn must not corrupt the links or leak entries.
    #[test]
    fn sustained_churn_keeps_the_queue_consistent() {
        let mut c = cache(8);
        for n in 0..500u32 {
            insert(&mut c, n);
            if n % 3 == 0 {
                c.get(n);
            }
            assert!(c.len() <= 8, "capacity exceeded at {n}");
        }

        // Every resident node must be reachable by walking the queue from
        // the tail, exactly once.
        let mut seen = 0usize;
        let mut cur = c.tail;
        while cur != NIL {
            seen += 1;
            assert!(seen <= c.len(), "queue contains a cycle or stale link");
            cur = c.links[cur as usize].next;
        }
        assert_eq!(seen, c.len(), "queue and map disagree on residency");
    }
}
