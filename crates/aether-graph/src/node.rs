//! C-tree node handles and the interior node layout.
//!
//! Each handle is its own type, so a chunk index cannot be used as an
//! interior index, and a possibly empty root cannot be used as a node.

use crate::chunk::{CHUNK_CAP, Chunk};
use std::ops::Add;
use std::sync::atomic::{AtomicU32, Ordering};

/// Bytes per chunk slot (low region).
pub(crate) const CHUNK_SLOT: usize = 64;
/// Bytes per interior slot (high region).
pub(crate) const INTERIOR_SLOT: usize = 16;

const _: () = assert!(size_of::<Chunk>() == CHUNK_SLOT && align_of::<Chunk>() == CHUNK_SLOT);
const _: () = assert!(size_of::<Interior>() == INTERIOR_SLOT);
const _: () = assert!(align_of::<Interior>() <= INTERIOR_SLOT);

/// Slot index in the arena's chunk region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChunkIdx(pub(crate) u32);

/// Slot index in the arena's interior region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InteriorIdx(pub(crate) u32);

/// Link to a live node of either kind. Bit 31 set means interior; the
/// arena never hands out an index that reaches it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct NodePtr(u32);

/// A [`NodePtr`], decoded.
pub(crate) enum NodeIdx {
    Leaf(ChunkIdx),
    Interior(InteriorIdx),
}

const INTERIOR_BIT: u32 = 1 << 31;

impl NodePtr {
    #[inline(always)]
    pub(crate) fn idx(self) -> NodeIdx {
        if self.0 & INTERIOR_BIT == 0 {
            NodeIdx::Leaf(ChunkIdx(self.0))
        } else {
            NodeIdx::Interior(InteriorIdx(self.0 & !INTERIOR_BIT))
        }
    }
}

impl From<ChunkIdx> for NodePtr {
    #[inline(always)]
    fn from(i: ChunkIdx) -> Self {
        Self(i.0)
    }
}

impl From<InteriorIdx> for NodePtr {
    #[inline(always)]
    fn from(i: InteriorIdx) -> Self {
        Self(i.0 | INTERIOR_BIT)
    }
}

/// Root of one vertex's tree; empty when the vertex has no neighbors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct Root(u32);

impl Root {
    /// The all-ones pattern is an interior index the arena never reaches.
    pub(crate) const EMPTY: Self = Self(u32::MAX);

    #[inline(always)]
    pub(crate) fn node(self) -> Option<NodePtr> {
        (self != Self::EMPTY).then_some(NodePtr(self.0))
    }
}

impl From<NodePtr> for Root {
    #[inline(always)]
    fn from(p: NodePtr) -> Self {
        Self(p.0)
    }
}

/// One vertex's published root.
pub(crate) struct RootSlot(AtomicU32);

impl RootSlot {
    pub(crate) fn new(root: Root) -> Self {
        Self(AtomicU32::new(root.0))
    }

    /// Load for a traversal, with a [`ReadGuard`](crate::gate::ReadGuard)
    /// already live. SeqCst (a plain load on x86, `ldar` on ARMv8) completes
    /// the gate's pairing with the writer's fence; Acquire alone would not
    /// order it after the gate entry.
    #[inline(always)]
    pub(crate) fn load_gated(&self) -> Root {
        Root(self.0.load(Ordering::SeqCst))
    }

    /// Load by the writer, which made every prior store.
    #[inline(always)]
    pub(crate) fn load_own(&self) -> Root {
        Root(self.0.load(Ordering::Relaxed))
    }

    /// Publish `root`; the nodes under it become visible with it.
    #[inline(always)]
    pub(crate) fn store(&self, root: Root) {
        self.0.store(root.0, Ordering::Release);
    }
}

/// Interior node of the C-tree. 16 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Interior {
    pub(crate) left: NodePtr,
    pub(crate) right: NodePtr,
    /// Neighbors in this subtree.
    pub(crate) count: u32,
    /// Everything in `left` is below this, everything in `right` is not.
    pub(crate) split_key: u32,
}

/// A number of arena slots of each kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Slots {
    pub(crate) chunks: usize,
    pub(crate) interiors: usize,
}

impl Slots {
    /// Exactly what a built tree over `len > 0` elements occupies: the
    /// fewest leaves that hold them, and one fewer interiors.
    #[inline]
    pub(crate) fn for_len(len: usize) -> Self {
        let chunks = len.div_ceil(CHUNK_CAP);
        Self {
            chunks,
            interiors: chunks.saturating_sub(1),
        }
    }

    pub(crate) fn bytes(self) -> usize {
        self.chunks * CHUNK_SLOT + self.interiors * INTERIOR_SLOT
    }
}

impl Add for Slots {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            chunks: self.chunks + rhs.chunks,
            interiors: self.interiors + rhs.interiors,
        }
    }
}
