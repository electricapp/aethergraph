//! Pinned, immutable snapshots of a [`DynamicGraph`].
//!
//! A commit re-reads the root-table leaves its guard touched and publishes
//! the result as the graph's latest: in place when no reader holds the
//! previous commit, else copy-on-write, sharing every untouched subtree.
//! [`DynamicGraph::acquire`] clones a reference to that latest; holding it
//! keeps every arena slot the commit can reach out of the recycler.
//!
//! Because those slots cannot be rewritten, snapshot reads need no reader
//! gate: a sampler pins once per step, then reads with zero per-vertex
//! synchronization while ingest commits underneath it.

use crate::chunk::Chunk;
use crate::graph::DynamicGraph;
use crate::node::{Root, RootSlot};
use crate::parallel::{for_each, split_by_edges, split_lengths, threads_for};
use aether_epoch::Epoch;
use std::sync::Arc;

/// Roots per leaf (1 KiB).
pub(crate) const LEAF_BITS: u32 = 8;
const LEAF: usize = 1 << LEAF_BITS;
/// Children per interior table node (2 KiB of pointers).
const FAN_BITS: u32 = 8;
const FAN: usize = 1 << FAN_BITS;

type Leaf = [Root; LEAF];
/// Covers `LEAF * FAN` vertices.
type Mid = [Arc<Leaf>; FAN];
/// Covers `LEAF * FAN * FAN` vertices; at most `FAN` of them span u32 ids.
type Upper = [Arc<Mid>; FAN];

/// Persistent radix table of C-tree roots:
/// `top[v >> 24][(v >> 16) & 255][(v >> 8) & 255][v & 255]`.
///
/// A clone shares every node, and an update copies only shared nodes on the
/// paths to the leaves it touches. Slots past `num_vertices` are empty and
/// never read.
#[derive(Clone)]
pub(crate) struct RootTable {
    top: Vec<Arc<Upper>>,
}

impl RootTable {
    /// All-empty table for `num_vertices` vertices; unused subtrees share
    /// one node per level.
    fn empty(num_vertices: usize) -> Self {
        let leaf: Arc<Leaf> = Arc::new([Root::EMPTY; LEAF]);
        let mid: Arc<Mid> = Arc::new(std::array::from_fn(|_| Arc::clone(&leaf)));
        let upper: Arc<Upper> = Arc::new(std::array::from_fn(|_| Arc::clone(&mid)));
        let uppers = num_vertices.div_ceil(LEAF * FAN * FAN).max(1);
        Self {
            top: vec![upper; uppers],
        }
    }

    #[inline(always)]
    fn get(&self, v: usize) -> Root {
        let upper = &self.top[v >> (LEAF_BITS + 2 * FAN_BITS)];
        let mid = &upper[(v >> (LEAF_BITS + FAN_BITS)) & (FAN - 1)];
        let leaf = &mid[(v >> LEAF_BITS) & (FAN - 1)];
        leaf[v & (LEAF - 1)]
    }

    /// Re-read the leaves in `touched` (ascending, unique leaf indices) from
    /// the live `roots`. Nodes nobody shares are written in place.
    pub(crate) fn update(&mut self, touched: &[u32], roots: &[RootSlot]) {
        const MID: u32 = FAN_BITS;
        const UPPER: u32 = 2 * FAN_BITS;
        for in_upper in touched.chunk_by(|a, b| a >> UPPER == b >> UPPER) {
            let upper = Arc::make_mut(&mut self.top[(in_upper[0] >> UPPER) as usize]);
            for in_mid in in_upper.chunk_by(|a, b| a >> MID == b >> MID) {
                let mid = Arc::make_mut(&mut upper[(in_mid[0] >> MID) as usize & (FAN - 1)]);
                for &l in in_mid {
                    let leaf = &mut mid[l as usize & (FAN - 1)];
                    match Arc::get_mut(leaf) {
                        Some(own) => read_leaf(own, l, roots),
                        None => {
                            let mut fresh = [Root::EMPTY; LEAF];
                            read_leaf(&mut fresh, l, roots);
                            *leaf = Arc::new(fresh);
                        }
                    }
                }
            }
        }
    }
}

/// Fill `leaf` with leaf `l` of the live roots. Writer thread only.
fn read_leaf(leaf: &mut Leaf, l: u32, roots: &[RootSlot]) {
    let start = (l as usize) << LEAF_BITS;
    let end = (start + LEAF).min(roots.len());
    for (dst, r) in leaf.iter_mut().zip(&roots[start..end]) {
        *dst = r.load_own();
    }
}

/// The graph's state as of one writer commit.
#[derive(Clone)]
pub(crate) struct Commit {
    pub(crate) epoch: Epoch,
    pub(crate) num_edges: u64,
    pub(crate) table: RootTable,
}

impl Commit {
    /// Commit of a graph without edges.
    pub(crate) fn empty(num_vertices: usize, epoch: Epoch) -> Self {
        Self {
            epoch,
            num_edges: 0,
            table: RootTable::empty(num_vertices),
        }
    }

    /// Commit of the current `roots`.
    pub(crate) fn of_roots(roots: &[RootSlot], num_edges: u64, epoch: Epoch) -> Self {
        let mut commit = Self::empty(roots.len(), epoch);
        let leaves: Vec<u32> = (0..roots.len().div_ceil(LEAF) as u32).collect();
        commit.table.update(&leaves, roots);
        commit.num_edges = num_edges;
        commit
    }

    pub(crate) fn epoch(&self) -> Epoch {
        self.epoch
    }
}

mod sealed {
    /// How a [`Snapshot`](super::Snapshot) refers to its graph. Sealed:
    /// reads are sound only if every call yields the same graph.
    pub trait GraphRef: Clone {
        fn graph(&self) -> &crate::DynamicGraph;
    }

    impl GraphRef for &crate::DynamicGraph {
        #[inline(always)]
        fn graph(&self) -> &crate::DynamicGraph {
            self
        }
    }

    impl GraphRef for std::sync::Arc<crate::DynamicGraph> {
        #[inline(always)]
        fn graph(&self) -> &crate::DynamicGraph {
            self
        }
    }
}
use sealed::GraphRef;

/// An immutable view of a graph as of one commit.
///
/// Holds its graph, by borrow ([`DynamicGraph::acquire`]) or by `Arc`
/// ([`DynamicGraph::acquire_owned`]), so it cannot be read against another
/// one, and the graph cannot be compacted while a snapshot is live. Cheap
/// to clone.
#[derive(Clone)]
#[must_use = "a snapshot defers arena recycling for as long as it lives"]
pub struct Snapshot<G: GraphRef> {
    graph: G,
    /// Holds this commit's slots out of the recycler; released on drop.
    commit: Arc<Commit>,
}

impl<G: GraphRef> Snapshot<G> {
    /// Epoch of the commit this snapshot reflects.
    #[inline]
    pub fn epoch(&self) -> Epoch {
        self.commit.epoch
    }

    #[inline]
    pub fn num_vertices(&self) -> usize {
        self.graph.graph().num_vertices()
    }

    /// Edge count as of this commit.
    #[inline]
    pub fn num_edges(&self) -> u64 {
        self.commit.num_edges
    }

    /// Root for `vertex`; out-of-range reads as empty.
    #[inline(always)]
    fn root_of(&self, vertex: u32) -> Root {
        let v = vertex as usize;
        if v >= self.num_vertices() {
            return Root::EMPTY;
        }
        self.commit.table.get(v)
    }

    /// Degree of `vertex` at this snapshot's epoch.
    #[inline]
    pub fn degree(&self, vertex: u32) -> usize {
        self.root_of(vertex).count(&self.graph.graph().arena)
    }

    /// Iterate `vertex`'s neighbors in sorted order, one chunk at a time.
    #[inline]
    pub fn for_each_chunk(&self, vertex: u32, f: impl FnMut(&Chunk)) {
        self.root_of(vertex)
            .for_each_chunk(&self.graph.graph().arena, f);
    }

    /// Collect `vertex`'s neighbors (sorted) into `buf`, clearing it first.
    #[inline]
    pub fn neighbors_into(&self, vertex: u32, buf: &mut Vec<u32>) {
        buf.clear();
        self.root_of(vertex)
            .collect_into(&self.graph.graph().arena, buf);
    }

    /// Does edge (src → dst) exist at this snapshot's epoch?
    #[inline]
    pub fn has_edge(&self, src: u32, dst: u32) -> bool {
        self.root_of(src).contains(&self.graph.graph().arena, dst)
    }

    /// Copy this commit into raw CSR arrays `(offsets, edges)`: vertex `v`'s
    /// neighbors are `edges[offsets[v]..offsets[v + 1]]`, and `offsets` has
    /// `num_vertices + 1` entries. O(V + E), over several threads when the
    /// graph is large.
    pub fn snapshot_csr(&self) -> (Vec<u64>, Vec<u32>) {
        let arena = &self.graph.graph().arena;
        let table = &self.commit.table;
        let n = self.num_vertices();
        let threads = threads_for(n + self.num_edges() as usize);

        let mut offsets = vec![0u64; n + 1];
        let step = n.div_ceil(threads).max(1);
        let parts = offsets[1..].chunks_mut(step).enumerate().collect();
        for_each(parts, |(i, out): (usize, &mut [u64])| {
            for (v, degree) in (i * step..).zip(out) {
                *degree = table.get(v).count(arena) as u64;
            }
        });
        let mut sum = 0;
        for o in &mut offsets {
            sum += *o;
            *o = sum;
        }

        let mut edges = vec![0u32; sum as usize];
        let ranges = split_by_edges(&offsets, threads);
        let lengths = ranges
            .iter()
            .map(|r| (offsets[r.end] - offsets[r.start]) as usize);
        let outputs = split_lengths(&mut edges, lengths);
        let jobs = ranges.into_iter().zip(outputs).collect();
        for_each(jobs, |(range, mut out)| {
            for v in range {
                table.get(v).for_each_chunk(arena, |chunk| {
                    let vals = chunk.as_slice();
                    let slot = out.split_off_mut(..vals.len());
                    slot.expect("counted above").copy_from_slice(vals);
                });
            }
        });
        (offsets, edges)
    }
}

impl DynamicGraph {
    /// The latest committed snapshot. Strictly serializable: reflects every
    /// commit up to its [`epoch`](Snapshot::epoch) and nothing of any open
    /// guard. Works on a poisoned graph (the last clean commit stands).
    pub fn acquire(&self) -> Snapshot<&Self> {
        Snapshot {
            graph: self,
            commit: self.latest.get(),
        }
    }

    /// [`acquire`](Self::acquire) for a snapshot that must outlive the
    /// borrow: it keeps the graph alive itself.
    pub fn acquire_owned(self: &Arc<Self>) -> Snapshot<Arc<Self>> {
        Snapshot {
            graph: Arc::clone(self),
            commit: self.latest.get(),
        }
    }

    /// Copy the latest commit into raw CSR arrays; see
    /// [`Snapshot::snapshot_csr`]. Call once per epoch, not per batch.
    pub fn snapshot_csr(&self) -> (Vec<u64>, Vec<u32>) {
        self.acquire().snapshot_csr()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::ChunkIdx;

    fn root(i: usize) -> Root {
        crate::node::NodePtr::from(ChunkIdx(i as u32)).into()
    }

    fn slots(roots: impl IntoIterator<Item = Root>) -> Vec<RootSlot> {
        roots.into_iter().map(RootSlot::new).collect()
    }

    fn table(live: &[RootSlot]) -> RootTable {
        Commit::of_roots(live, 0, Epoch::ZERO).table
    }

    #[test]
    fn table_reads_every_vertex_across_levels() {
        // Spans two mids and a partial last leaf.
        let n = LEAF * FAN + 3 * LEAF + 17;
        let live = slots((0..n).map(|v| root(v ^ 0x5A5A)));
        let t = table(&live);
        for v in 0..n {
            assert_eq!(t.get(v), root(v ^ 0x5A5A), "vertex {v}");
        }
    }

    #[test]
    fn update_of_a_shared_table_copies_only_the_touched_paths() {
        let n = 2 * LEAF * FAN;
        let live = slots((0..n).map(|_| Root::EMPTY));
        let base = table(&live);
        live[5].store(root(50));
        live[LEAF * FAN + 9].store(root(90));
        let touched = [0, (LEAF * FAN + 9) as u32 >> LEAF_BITS];
        let mut next = base.clone();
        next.update(&touched, &live);
        assert_eq!(next.get(5), root(50));
        assert_eq!(next.get(LEAF * FAN + 9), root(90));
        assert_eq!(base.get(5), Root::EMPTY, "the base table is immutable");
        // An untouched leaf is the same allocation in both tables.
        let (b, x) = (&base.top[0][0][1], &next.top[0][0][1]);
        assert!(Arc::ptr_eq(b, x));
        let (b, x) = (&base.top[0][0][0], &next.top[0][0][0]);
        assert!(!Arc::ptr_eq(b, x));
    }

    #[test]
    fn update_of_an_unshared_table_stays_in_place() {
        let live = slots((0..3 * LEAF).map(|_| Root::EMPTY));
        let mut t = table(&live);
        let nodes = |t: &RootTable| {
            let (upper, mid) = (&t.top[0], &t.top[0][0]);
            let leaf = &mid[1];
            (Arc::as_ptr(upper), Arc::as_ptr(mid), Arc::as_ptr(leaf))
        };
        let before = nodes(&t);
        live[LEAF + 1].store(root(7));
        t.update(&[1], &live);
        assert_eq!(t.get(LEAF + 1), root(7));
        assert_eq!(nodes(&t), before);
    }

    #[test]
    fn update_spans_upper_nodes() {
        // Past 2^24 vertices the top level holds more than one upper node.
        let n = LEAF * FAN * FAN + LEAF + 5;
        let live = slots((0..n).map(|_| Root::EMPTY));
        let mut t = RootTable::empty(n);
        assert_eq!(t.top.len(), 2);
        live[3].store(root(30));
        live[n - 1].store(root(99));
        t.update(&[0, ((n - 1) >> LEAF_BITS) as u32], &live);
        assert_eq!(t.get(3), root(30));
        assert_eq!(t.get(n - 1), root(99));
        assert_eq!(t.get(LEAF * FAN * FAN), Root::EMPTY);
    }
}
