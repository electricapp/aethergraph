//! C-tree: weight-balanced tree of sorted chunks for one vertex's neighbors.
//!
//! Functional (immutable) — an update builds new nodes along the paths it
//! touches and shares the rest; the old tree stays valid for concurrent
//! readers.
//!
//! Tree shape:
//! - Leaf: a single [`Chunk`] (64 bytes, ≤15 neighbors)
//! - Interior: split key + left/right child links + total count
//!
//! Every insert, of one neighbor or a million, is one [`Update`]:
//!
//! 1. [`plan`](Update::plan) walks the paths the new values fall on without
//!    writing anything. It finds which values are really new and exactly
//!    how many slots the new nodes take.
//! 2. The caller reserves those slots, so everything that can fail (a full
//!    arena, a log write) happens before a node is built.
//! 3. [`apply`](Update::apply) builds, and cannot fail.
//!
//! Balance: scapegoat scheme with α = 2/3. A path deeper than
//! `log_{3/2}(count)` proves that some node on it has a child heavier than
//! 2/3 of its weight; the update rebuilds the highest such node into a
//! perfectly balanced subtree. That bounds depth at O(log count) for any
//! insertion order (ascending neighbor IDs are the common streaming case)
//! at amortized O(log count) copying. The same rebuild replaces path
//! copying wherever a batch touches so much of a subtree that a packed
//! rebuild takes no more space.

use crate::arena::{Arena, Reservation, SlotSink};
use crate::chunk::{CHUNK_CAP, Chunk};
use crate::node::{ChunkIdx, Interior, InteriorIdx, NodeIdx, NodePtr, Root, Slots};
use std::mem::MaybeUninit;

/// Hint the CPU to pull the line containing `ptr` toward L1. Prefetch is a
/// pure hint — any address is architecturally safe — so this wraps the
/// per-arch instruction without touching memory.
#[inline(always)]
fn prefetch_read<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: prefetch has no memory effects; any address is safe.
    unsafe {
        core::arch::x86_64::_mm_prefetch(ptr as *const i8, core::arch::x86_64::_MM_HINT_T0)
    };
    // Miri cannot interpret inline asm; the hint has no semantics to lose.
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    // SAFETY: prfm has no memory effects; any address is safe.
    unsafe {
        core::arch::asm!(
            "prfm pldl1keep, [{p}]",
            p = in(reg) ptr.cast::<u8>(),
            options(nostack, preserves_flags),
        );
    };
    #[cfg(not(any(target_arch = "x86_64", all(target_arch = "aarch64", not(miri)))))]
    let _ = ptr;
}

/// Hard bound on interior nodes from a root to a leaf; sizes the readers'
/// stack. Balance keeps depth within one of log_{3/2}(count), so under 56
/// for any u32 count. An update that has to skip rebalancing for lack of
/// space checks the bound instead.
pub(crate) const MAX_DEPTH: usize = 64;

/// Is `depth` past the α-height bound floor(log_{3/2}(len))?
#[inline]
fn too_deep(depth: usize, len: usize) -> bool {
    /// 1 / log2(3/2)
    const LEVELS_PER_DOUBLING: f64 = 1.709_511_291_351_454;
    let len = len.max(2);
    // The integer test settles nearly every insert without the log.
    depth > len.ilog2() as usize && depth > ((len as f64).log2() * LEVELS_PER_DOUBLING) as usize
}

// ---------------------------------------------------------------------------
// Reads
// ---------------------------------------------------------------------------

/// Elements under `at`.
#[inline]
fn size_of_subtree(arena: &Arena, at: NodePtr) -> usize {
    match at.idx() {
        NodeIdx::Leaf(i) => arena.chunk(i).len(),
        NodeIdx::Interior(i) => arena.interior(i).count as usize,
    }
}

/// The leaf where `val` belongs. Calls `f` for each interior above it.
#[inline]
fn descend(arena: &Arena, mut at: NodePtr, val: u32, mut f: impl FnMut(InteriorIdx)) -> ChunkIdx {
    loop {
        match at.idx() {
            NodeIdx::Leaf(i) => return i,
            NodeIdx::Interior(i) => {
                let node = arena.interior(i);
                at = if val < node.split_key {
                    node.left
                } else {
                    node.right
                };
                f(i);
            }
        }
    }
}

impl Root {
    /// Number of neighbors.
    #[inline]
    pub(crate) fn count(self, arena: &Arena) -> usize {
        self.node().map_or(0, |at| size_of_subtree(arena, at))
    }

    /// Is `val` a neighbor?
    #[inline]
    pub(crate) fn contains(self, arena: &Arena, val: u32) -> bool {
        self.node()
            .is_some_and(|at| arena.chunk(descend(arena, at, val, |_| ())).contains(val))
    }

    /// Append all neighbors to `buf`, in order.
    #[inline]
    pub(crate) fn collect_into(self, arena: &Arena, buf: &mut Vec<u32>) {
        buf.reserve(self.count(arena));
        self.for_each_chunk(arena, |chunk| buf.extend_from_slice(chunk.as_slice()));
    }

    /// Visit the chunks in order. Zero allocations.
    ///
    /// Iterative: an explicit stack keeps the read path independent of
    /// thread stack size.
    #[inline]
    pub(crate) fn for_each_chunk(self, arena: &Arena, mut f: impl FnMut(&Chunk)) {
        let Some(mut at) = self.node() else {
            return;
        };
        // Most vertices are one chunk; skip the traversal stack for them.
        if let NodeIdx::Leaf(i) = at.idx() {
            return f(arena.chunk(i));
        }
        // Uninitialized: zeroing 256 bytes per scan would dwarf the work on
        // small trees. Entries are pushed before they are popped.
        let mut stack = [MaybeUninit::<NodePtr>::uninit(); MAX_DEPTH];
        let mut sp = 0usize;
        loop {
            let chunk = loop {
                match at.idx() {
                    NodeIdx::Interior(i) => {
                        let node = arena.interior(i);
                        stack[sp].write(node.right);
                        sp += 1;
                        at = node.left;
                    }
                    NodeIdx::Leaf(i) => break arena.chunk(i),
                }
            };
            let Some(top) = sp.checked_sub(1) else {
                return f(chunk);
            };
            // SAFETY: every entry below `sp` was written on the way down.
            at = unsafe { stack[top].assume_init() };
            sp = top;
            // The pending right subtree is the next dependent miss; hint it
            // while the callback consumes the current chunk.
            match at.idx() {
                NodeIdx::Leaf(i) => prefetch_read(arena.chunk_ptr(i)),
                NodeIdx::Interior(i) => prefetch_read(arena.interior_ptr(i)),
            }
            f(chunk);
        }
    }
}

// ---------------------------------------------------------------------------
// Updates
// ---------------------------------------------------------------------------

/// What an update costs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Plan {
    /// Slots for the update with rebalancing.
    pub(crate) balanced: Slots,
    /// Slots for path copying alone, for an arena too full to rebalance.
    /// `None` when that would exceed [`MAX_DEPTH`], or is what `balanced`
    /// already does.
    pub(crate) unbalanced: Option<Slots>,
}

/// Which of a [`Plan`]'s two costs was reserved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Balanced,
    Unbalanced,
}

/// One insert of a sorted batch into one tree, with the buffers it reuses.
#[derive(Default)]
pub(crate) struct Update {
    /// The batch's values that were not in the tree.
    new: Vec<u32>,
    /// Per interior node on a touched path, in pre-order: rebuild it?
    /// Nodes under a rebuilt one have no entry; empty means none is.
    rebuild: Vec<bool>,
    /// Set by the plan when a lone value needs no rebalancing: its leaf, with
    /// the interiors above it in `path`, from the root down.
    leaf: Option<ChunkIdx>,
    path: Vec<InteriorIdx>,
    /// Elements of a subtree under reconstruction.
    elems: Vec<u32>,
}

/// What planning learned about one subtree.
#[derive(Clone, Copy)]
struct Touched {
    size: usize,
    added: usize,
    balanced: Slots,
    unbalanced: Slots,
    /// Interiors from the root down to the deepest touched leaf, if every
    /// path is copied.
    depth: usize,
}

impl Update {
    /// The values the last plan found to be new, ascending.
    pub(crate) fn new_values(&self) -> &[u32] {
        &self.new
    }

    /// Plan adding `vals` (strictly ascending) to the tree at `root`.
    /// `None` if every one is already there.
    pub(crate) fn plan(&mut self, arena: &Arena, root: Root, vals: &[u32]) -> Option<Plan> {
        self.new.clear();
        self.rebuild.clear();
        self.leaf = None;
        let Some(at) = root.node() else {
            self.new.extend_from_slice(vals);
            let slots = Slots::for_len(vals.len());
            return (!vals.is_empty()).then_some(Plan {
                balanced: slots,
                unbalanced: Some(slots),
            });
        };
        let len = root.count(arena) + vals.len();
        if let [val] = *vals {
            // One value touches one path, so there is nothing to recurse
            // over unless that path has to be rebalanced.
            self.path.clear();
            let leaf = descend(arena, at, val, |i| self.path.push(i));
            let chunk = arena.chunk(leaf);
            if chunk.contains(val) {
                return None;
            }
            let split = usize::from(chunk.is_full());
            let depth = self.path.len();
            if !too_deep(depth + split, len) {
                self.new.push(val);
                self.leaf = Some(leaf);
                let slots = Slots {
                    chunks: 1 + split,
                    interiors: depth + split,
                };
                return Some(Plan {
                    balanced: slots,
                    unbalanced: None,
                });
            }
        }
        let t = self.plan_node(arena, at, vals, 0, len);
        (t.added > 0).then_some(Plan {
            balanced: t.balanced,
            unbalanced: (t.depth <= MAX_DEPTH).then_some(t.unbalanced),
        })
    }

    /// Plan the subtree at `at`, `above` interiors below the root of a tree
    /// that will hold up to `len` elements.
    fn plan_node(
        &mut self,
        arena: &Arena,
        at: NodePtr,
        vals: &[u32],
        above: usize,
        len: usize,
    ) -> Touched {
        let node = match at.idx() {
            NodeIdx::Leaf(i) => {
                let chunk = arena.chunk(i);
                let before = self.new.len();
                self.new
                    .extend(vals.iter().copied().filter(|&v| !chunk.contains(v)));
                let added = self.new.len() - before;
                let slots = if added == 0 {
                    Slots::default()
                } else {
                    Slots::for_len(chunk.len() + added)
                };
                return Touched {
                    size: chunk.len(),
                    added,
                    balanced: slots,
                    unbalanced: slots,
                    depth: above + slots.chunks.max(1).next_power_of_two().ilog2() as usize,
                };
            }
            NodeIdx::Interior(i) => arena.interior(i),
        };
        let mine = self.rebuild.len();
        self.rebuild.push(false);
        let (lo, hi) = split(vals, node.split_key);
        let size = node.count as usize;
        let mut side = |at, vals: &[u32]| {
            (!vals.is_empty()).then(|| self.plan_node(arena, at, vals, above + 1, len))
        };
        let left = side(node.left, lo);
        let right = side(node.right, hi);
        // An unvisited side costs nothing, and its size follows from the
        // visited one's without reading it.
        let unvisited =
            |other: Option<Touched>| Touched::unchanged(size - other.map_or(0, |t| t.size));
        let l = left.unwrap_or_else(|| unvisited(right));
        let r = right.unwrap_or_else(|| unvisited(left));

        let added = l.added + r.added;
        if added == 0 {
            self.rebuild.truncate(mine);
            return Touched::unchanged(size);
        }
        let me = Slots {
            chunks: 0,
            interiors: 1,
        };
        let copied = l.balanced + r.balanced + me;
        let packed = Slots::for_len(size + added);
        let depth = l.depth.max(r.depth);
        let heavier = (l.size + l.added).max(r.size + r.added);
        // Lone inserts split leaves instead of repacking neighbors: the next
        // insert would find them full again.
        let rebuild = if added > 1 && packed.bytes() <= copied.bytes() {
            true
        } else {
            too_deep(depth, len) && 3 * heavier > 2 * (size + added)
        };
        if rebuild {
            self.rebuild.truncate(mine + 1);
            self.rebuild[mine] = true;
        }
        Touched {
            size,
            added,
            balanced: if rebuild { packed } else { copied },
            unbalanced: l.unbalanced + r.unbalanced + me,
            depth,
        }
    }

    /// Build the planned tree in `space`, which must hold the plan's cost
    /// for `mode`, and note there which slots it replaces. The old tree is
    /// untouched.
    pub(crate) fn apply(&mut self, space: &mut Reservation<'_>, root: Root, mode: Mode) -> Root {
        self.elems.clear();
        let mut build = Build {
            space,
            rebuild: match mode {
                Mode::Balanced => self.rebuild.iter(),
                Mode::Unbalanced => [].iter(),
            },
            elems: &mut self.elems,
        };
        let new = match (root.node(), self.leaf) {
            (None, _) => build_tree(build.space, &self.new, Fill::Packed),
            (Some(_), Some(leaf)) => build.path(&self.path, leaf, self.new[0]),
            (Some(at), None) => build.node(at, &self.new),
        };
        debug_assert!(build.space.is_used_up(), "plan and build disagree");
        new.into()
    }

    /// Release buffers past `keep` elements, so one huge batch doesn't pin
    /// them for the graph's lifetime.
    pub(crate) fn shrink(&mut self, keep: usize) {
        for v in [&mut self.new, &mut self.elems] {
            v.clear();
            v.shrink_to(keep);
        }
    }
}

impl Touched {
    fn unchanged(size: usize) -> Self {
        Self {
            size,
            added: 0,
            balanced: Slots::default(),
            unbalanced: Slots::default(),
            depth: 0,
        }
    }
}

/// Split ascending `vals` at an interior node's key.
#[inline]
fn split(vals: &[u32], key: u32) -> (&[u32], &[u32]) {
    vals.split_at(vals.partition_point(|&v| v < key))
}

/// The build half of an update: retraces the plan's walk, which only visits
/// nodes that gain a value.
struct Build<'a, 'r> {
    space: &'a mut Reservation<'r>,
    rebuild: std::slice::Iter<'a, bool>,
    elems: &'a mut Vec<u32>,
}

impl Build<'_, '_> {
    /// The root of a copy of `path` with `v` added to the leaf below it.
    fn path(&mut self, path: &[InteriorIdx], leaf: ChunkIdx, v: u32) -> NodePtr {
        let mut at = self.leaf(leaf, &[v]);
        for &i in path.iter().rev() {
            self.space.replaces_interior(i);
            let mut node = *self.space.arena().interior(i);
            if v < node.split_key {
                node.left = at;
            } else {
                node.right = at;
            }
            node.count += 1;
            at = self.space.put_interior(node).into();
        }
        at
    }

    /// The chunk at `i` with `new` added, split if it overflows.
    fn leaf(&mut self, i: ChunkIdx, new: &[u32]) -> NodePtr {
        self.space.replaces_chunk(i);
        let chunk = self.space.arena().chunk(i);
        if let [v] = *new
            && !chunk.is_full()
        {
            let chunk = chunk.with(v);
            return self.space.put_chunk(chunk).into();
        }
        self.elems.extend_from_slice(chunk.as_slice());
        self.rebuilt(new, Fill::Even)
    }

    /// The node at `at` with `new` (non-empty, none present) added.
    fn node(&mut self, at: NodePtr, new: &[u32]) -> NodePtr {
        let i = match at.idx() {
            NodeIdx::Leaf(i) => return self.leaf(i, new),
            NodeIdx::Interior(i) => i,
        };
        if self.rebuild.next() == Some(&true) {
            self.take_elems(at);
            return self.rebuilt(new, Fill::Packed);
        }
        let old = *self.space.arena().interior(i);
        self.space.replaces_interior(i);
        let (lo, hi) = split(new, old.split_key);
        let mut left = old.left;
        if !lo.is_empty() {
            left = self.node(left, lo);
        }
        let mut right = old.right;
        if !hi.is_empty() {
            right = self.node(right, hi);
        }
        let copied = Interior {
            left,
            right,
            count: old.count + new.len() as u32,
            split_key: old.split_key,
        };
        self.space.put_interior(copied).into()
    }

    /// Move the subtree at `at` into `elems`, replacing all its nodes.
    fn take_elems(&mut self, at: NodePtr) {
        match at.idx() {
            NodeIdx::Leaf(i) => {
                self.space.replaces_chunk(i);
                let chunk = self.space.arena().chunk(i);
                self.elems.extend_from_slice(chunk.as_slice());
            }
            NodeIdx::Interior(i) => {
                self.space.replaces_interior(i);
                let Interior { left, right, .. } = *self.space.arena().interior(i);
                self.take_elems(left);
                self.take_elems(right);
            }
        }
    }

    /// Build a subtree over `elems` with `new` merged in, emptying `elems`.
    fn rebuilt(&mut self, new: &[u32], fill: Fill) -> NodePtr {
        // Merge from the back, in place, until `new` is used up.
        let mut from = self.elems.len();
        self.elems.resize(from + new.len(), 0);
        let mut rest = new;
        while let Some((&v, before)) = rest.split_last() {
            let to = from + rest.len() - 1;
            if from > 0 && self.elems[from - 1] > v {
                from -= 1;
                self.elems[to] = self.elems[from];
            } else {
                self.elems[to] = v;
                rest = before;
            }
        }
        let at = build_tree(self.space, self.elems, fill);
        self.elems.clear();
        at
    }
}

/// How [`build_tree`] spreads elements over its leaves.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fill {
    /// Every leaf but the last is full: fewest lines per scan, for subtrees
    /// built whole.
    Packed,
    /// Leaves are equally full, for one overflowing leaf that will likely
    /// be hit again.
    Even,
}

/// Build a balanced tree over `vals` (strictly ascending, non-empty) in
/// exactly [`Slots::for_len`] slots. Both sides of every interior get
/// within one leaf of half the leaves.
pub(crate) fn build_tree<S: SlotSink>(sink: &mut S, vals: &[u32], fill: Fill) -> NodePtr {
    let leaves = vals.len().div_ceil(CHUNK_CAP);
    if leaves <= 1 {
        return sink.put_chunk(Chunk::from_sorted_unchecked(vals)).into();
    }
    let mid = match fill {
        Fill::Packed => (leaves / 2) * CHUNK_CAP,
        Fill::Even => vals.len() * (leaves / 2) / leaves,
    };
    let (lo, hi) = vals.split_at(mid);
    let node = Interior {
        left: build_tree(sink, lo, fill),
        right: build_tree(sink, hi, fill),
        count: vals.len() as u32,
        split_key: hi[0],
    };
    sink.put_interior(node).into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::Recycler;
    use crate::node::RootSlot;
    use aether_epoch::Epoch;
    use proptest::prelude::*;
    use std::collections::BTreeSet;

    /// One tree over a private arena, keeping every version readable unless
    /// `recycle` is set.
    struct Tree {
        arena: Arena,
        rec: Recycler,
        update: Update,
        slot: RootSlot,
        recycle: bool,
        /// Force path copying alone.
        unbalanced: bool,
    }

    impl Tree {
        fn new(capacity: usize) -> Self {
            Self {
                arena: Arena::new(capacity),
                rec: Recycler::new(Epoch::ZERO),
                update: Update::default(),
                slot: RootSlot::new(Root::EMPTY),
                recycle: false,
                unbalanced: false,
            }
        }

        fn root(&self) -> Root {
            self.slot.load_own()
        }

        /// Slots written, or `None` if the update was refused.
        fn add(&mut self, vals: &[u32]) -> Option<Slots> {
            let root = self.root();
            let Some(mut plan) = self.update.plan(&self.arena, root, vals) else {
                return Some(Slots::default());
            };
            if self.unbalanced && self.update.leaf.is_none() {
                plan.balanced = plan.unbalanced?;
            }
            let (mode, mut space) = self.rec.reserve(&self.arena, plan)?;
            let (mode, cost) = match mode {
                Mode::Balanced if !self.unbalanced => (mode, plan.balanced),
                Mode::Balanced => (Mode::Unbalanced, plan.balanced),
                Mode::Unbalanced => (mode, plan.unbalanced?),
            };
            let new = self.update.apply(&mut space, root, mode);
            if self.recycle {
                space.publish(&self.slot, new);
            } else {
                drop(space);
                self.slot.store(new);
            }
            Some(cost)
        }

        fn elems(&self, root: Root) -> Vec<u32> {
            let mut out = Vec::new();
            root.collect_into(&self.arena, &mut out);
            out
        }

        /// Check every structural invariant; returns (elements, depth).
        fn check(&self) -> (usize, usize) {
            fn walk(arena: &Arena, at: NodePtr) -> (Vec<u32>, usize) {
                match at.idx() {
                    NodeIdx::Leaf(i) => (arena.chunk(i).as_slice().to_vec(), 0),
                    NodeIdx::Interior(i) => {
                        let node = *arena.interior(i);
                        let (mut l, dl) = walk(arena, node.left);
                        let (r, dr) = walk(arena, node.right);
                        assert!(!l.is_empty() && !r.is_empty());
                        assert!(*l.last().unwrap() < node.split_key && node.split_key <= r[0]);
                        assert_eq!(node.count as usize, l.len() + r.len());
                        l.extend(r);
                        (l, 1 + dl.max(dr))
                    }
                }
            }
            let Some(at) = self.root().node() else {
                return (0, 0);
            };
            let (elems, depth) = walk(&self.arena, at);
            if !self.unbalanced {
                // A rebuild may leave a path one past the bound.
                assert!(!too_deep(depth.saturating_sub(1), elems.len()), "{depth}");
            }
            assert!(elems.is_sorted_by(|a, b| a < b));
            assert_eq!(elems, self.elems(self.root()));
            assert_eq!(elems.len(), self.root().count(&self.arena));
            assert!(depth <= MAX_DEPTH);
            (elems.len(), depth)
        }
    }

    fn chunks(tree: &Tree) -> usize {
        let mut n = 0;
        tree.root().for_each_chunk(&tree.arena, |_| n += 1);
        n
    }

    #[test]
    fn single_inserts_in_any_order_stay_balanced() {
        const N: u32 = 20_000;
        // 7919 is coprime to N, so this visits every value once.
        let orders: [fn(u32) -> u32; 3] = [|i| i, |i| N - 1 - i, |i| i * 7919 % N];
        for order in orders {
            let mut t = Tree::new(64 << 20);
            t.recycle = true;
            for i in 0..N {
                t.add(&[order(i)]).unwrap();
            }
            let (len, depth) = t.check();
            assert_eq!(len, N as usize);
            // log_{3/2}(20_000) = 24.4
            assert!(depth <= 25, "depth {depth}");
            assert!(chunks(&t) <= N as usize / 7, "leaves are half full");
            assert!((0..N).all(|v| t.root().contains(&t.arena, v)));
            assert!(!t.root().contains(&t.arena, N));
        }
    }

    #[test]
    fn a_duplicate_costs_nothing() {
        let mut t = Tree::new(1 << 20);
        t.add(&(0..100).collect::<Vec<_>>()).unwrap();
        let before = t.arena.used();
        assert_eq!(t.add(&[0, 50, 99]), Some(Slots::default()));
        assert_eq!(t.arena.used(), before);
    }

    #[test]
    fn a_whole_build_is_packed() {
        let mut t = Tree::new(16 << 20);
        let vals: Vec<u32> = (0..50_000).map(|i| i * 2).collect();
        assert_eq!(t.add(&vals), Some(Slots::for_len(vals.len())));
        let (len, depth) = t.check();
        assert_eq!(len, vals.len());
        assert_eq!(chunks(&t), vals.len().div_ceil(CHUNK_CAP));
        assert!(depth <= 13, "depth {depth}");
    }

    #[test]
    fn a_small_batch_copies_paths_and_a_large_one_rebuilds() {
        let mut t = Tree::new(16 << 20);
        let vals: Vec<u32> = (0..30_000).map(|i| i * 4).collect();
        t.add(&vals).unwrap();
        // Three neighbors sharing one leaf: one path.
        let cost = t.add(&[1, 2, 3]).unwrap();
        assert!(cost.chunks == 2 && cost.interiors <= 14, "{cost:?}");
        t.check();
        let more: Vec<u32> = (0..30_000).map(|i| i * 4 + 2).collect();
        let cost = t.add(&more).unwrap();
        // 2 is already in.
        assert_eq!(cost, Slots::for_len(30_000 + 2 + 30_000));
        t.check();
    }

    #[test]
    fn a_full_arena_refuses_without_side_effects() {
        let mut t = Tree::new(2 << 10);
        let mut n = 0;
        while t.add(&[n]).is_some() {
            n += 1;
        }
        let used = t.arena.used();
        for v in n..n + 100 {
            assert_eq!(t.add(&[v]), None);
        }
        assert_eq!(t.arena.used(), used);
        assert_eq!(t.check().0, n as usize);
    }

    #[test]
    fn path_copying_alone_stops_at_the_depth_bound() {
        let mut t = Tree::new(64 << 20);
        t.recycle = true;
        t.unbalanced = true;
        let mut n = 0;
        while t.add(&[n]).is_some() {
            n += 1;
        }
        let (len, depth) = t.check();
        assert_eq!((len, depth), (n as usize, MAX_DEPTH));
        // Another path still has room, and with rebalancing so does this one.
        t.unbalanced = false;
        t.add(&[n]).unwrap();
        assert!(t.check().1 < MAX_DEPTH);
    }

    /// Batches of ascending, clustered or scattered values.
    fn batches() -> impl Strategy<Value = Vec<BTreeSet<u32>>> {
        let vals = prop_oneof![0..200u32, 0..5_000u32, any::<u32>()];
        let batch = prop::collection::btree_set(vals, 1..60);
        prop::collection::vec(batch, 1..40)
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn updates_match_a_set_and_keep_old_versions(batches in batches()) {
            let mut t = Tree::new(32 << 20);
            let mut model = BTreeSet::new();
            let mut versions = vec![(t.root(), model.clone())];
            for batch in &batches {
                let vals: Vec<u32> = batch.iter().copied().collect();
                let used = t.arena.used();
                let cost = t.add(&vals).unwrap();
                // Nothing is recycled here, so the plan's cost is visible.
                prop_assert_eq!(t.arena.used() - used, cost.bytes());
                let new = batch.difference(&model).copied();
                prop_assert!(new.eq(t.update.new_values().iter().copied()));
                model.extend(batch);
                t.check();
                versions.push((t.root(), model.clone()));
            }
            for (root, want) in versions {
                prop_assert!(t.elems(root).iter().eq(want.iter()));
            }
        }

        #[test]
        fn unbalanced_updates_match_a_set(batches in batches()) {
            let mut t = Tree::new(32 << 20);
            t.recycle = true;
            t.unbalanced = true;
            let mut model = BTreeSet::new();
            for batch in &batches {
                let vals: Vec<u32> = batch.iter().copied().collect();
                if t.add(&vals).is_some() {
                    model.extend(batch);
                }
                t.check();
            }
            prop_assert!(t.elems(t.root()).iter().eq(model.iter()));
        }
    }

    #[test]
    fn even_and_packed_builds_cost_the_same() {
        for len in 1..400u32 {
            for fill in [Fill::Even, Fill::Packed] {
                let arena = Arena::new(1 << 16);
                let mut rec = Recycler::new(Epoch::ZERO);
                let plan = Plan {
                    balanced: Slots::for_len(len as usize),
                    unbalanced: None,
                };
                let (_, mut space) = rec.reserve(&arena, plan).unwrap();
                let vals: Vec<u32> = (0..len).collect();
                let root = Root::from(build_tree(&mut space, &vals, fill));
                assert!(space.is_used_up(), "{len} elements");
                let mut leaves = Vec::new();
                root.for_each_chunk(&arena, |c| leaves.push(c.len()));
                assert_eq!(leaves.iter().sum::<usize>(), len as usize);
                if fill == Fill::Even {
                    let (min, max) = (leaves.iter().min(), leaves.iter().max());
                    assert!(max.unwrap() - min.unwrap() <= 1, "{leaves:?}");
                }
            }
        }
    }
}
