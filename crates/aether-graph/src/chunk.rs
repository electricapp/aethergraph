//! Cache-line-sized sorted chunk of neighbor IDs.
//!
//! 64 bytes = exactly one cache line on x86_64 and aarch64.
//! Holds up to 15 sorted u32 neighbor IDs. ~90% of vertices in
//! a power-law graph fit in a single chunk.
//!
//! Chunks are always sorted. Binary search for contains/insert position.
//! No heap allocation — chunks live inside arena-allocated tree nodes.

/// Maximum neighbors per chunk. 15 × 4 = 60 bytes + 1-byte count + 3 pad = 64.
pub const CHUNK_CAP: usize = 15;

/// Fills the lanes past `count`, so a search can compare all of them.
const UNUSED: u32 = u32::MAX;

/// A sorted, cache-line-sized array of neighbor IDs.
///
/// Immutable after creation (functional style — an insert builds a new
/// chunk). Laid out for single cache-line access.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Chunk {
    /// Number of valid entries in `data`.
    count: u8,
    _pad: [u8; 3],
    /// Sorted neighbor IDs, then [`UNUSED`].
    data: [u32; CHUNK_CAP],
}

impl Chunk {
    /// Empty chunk.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            count: 0,
            _pad: [0; 3],
            data: [UNUSED; CHUNK_CAP],
        }
    }

    /// Create a chunk from a sorted slice.
    ///
    /// # Panics
    /// Panics if `sorted.len() > CHUNK_CAP`. The slice is also expected to be
    /// strictly ascending — sorted with no duplicates (debug-asserted).
    #[inline]
    pub fn from_sorted(sorted: &[u32]) -> Self {
        assert!(
            sorted.len() <= CHUNK_CAP,
            "chunk: input len {} exceeds CHUNK_CAP {}",
            sorted.len(),
            CHUNK_CAP
        );
        Self::from_sorted_unchecked(sorted)
    }

    /// `from_sorted` for internal callers whose lengths are structurally
    /// bounded — the length check is a debug assertion so per-leaf
    /// construction during compaction carries no extra panic edge.
    #[inline]
    pub(crate) fn from_sorted_unchecked(sorted: &[u32]) -> Self {
        debug_assert!(
            sorted.len() <= CHUNK_CAP,
            "chunk: input len {} exceeds CHUNK_CAP {}",
            sorted.len(),
            CHUNK_CAP
        );
        debug_assert!(is_sorted(sorted), "chunk input must be strictly sorted");
        let mut c = Self::empty();
        c.count = sorted.len() as u8;
        c.data[..sorted.len()].copy_from_slice(sorted);
        c
    }

    /// Valid neighbor slice.
    #[inline(always)]
    pub fn as_slice(&self) -> &[u32] {
        &self.data[..self.count as usize]
    }

    /// Number of neighbors.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.count as usize
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline(always)]
    pub fn is_full(&self) -> bool {
        self.count as usize == CHUNK_CAP
    }

    /// Search for `val`. Returns Ok(index) if found, Err(insert_pos) if not.
    ///
    /// Counts the smaller lanes over the whole chunk: it sits in one loaded
    /// cache line, and unused lanes are never smaller, so this is a couple
    /// of packed compares with no per-lane bound.
    #[inline]
    pub fn search(&self, val: u32) -> Result<usize, usize> {
        let smaller: u32 = self.data.iter().map(|&lane| u32::from(lane < val)).sum();
        let pos = smaller as usize;
        // The bound tells a stored `u32::MAX` from an unused lane.
        if self.as_slice().get(pos) == Some(&val) {
            Ok(pos)
        } else {
            Err(pos)
        }
    }

    /// Does this chunk contain `val`?
    #[inline]
    pub fn contains(&self, val: u32) -> bool {
        self.search(val).is_ok()
    }

    /// Insert `val` into a new chunk (sorted). Returns None if already present.
    ///
    /// # Panics
    /// Panics if the chunk is full — caller must split first.
    #[inline]
    pub fn insert(&self, val: u32) -> Option<Self> {
        self.search(val).err().map(|pos| self.with_at(pos, val))
    }

    /// This chunk plus `val`, which must be absent, with room to spare.
    #[inline]
    pub(crate) fn with(&self, val: u32) -> Self {
        let (Ok(pos) | Err(pos)) = self.search(val);
        self.with_at(pos, val)
    }

    #[inline]
    fn with_at(&self, pos: usize, val: u32) -> Self {
        let n = self.count as usize;
        let mut new = *self;
        new.count += 1;
        new.data.copy_within(pos..n, pos + 1);
        new.data[pos] = val;
        new
    }

    /// Split chunk into two halves. Returns (left, right).
    /// Left gets the first half, right gets the second half.
    #[inline]
    pub fn split(&self) -> (Self, Self) {
        let (left, right) = self.as_slice().split_at(self.len() / 2);
        (
            Self::from_sorted_unchecked(left),
            Self::from_sorted_unchecked(right),
        )
    }

    /// Merge two sorted chunks into one.
    ///
    /// Requires the two inputs' key ranges to be disjoint — chunks are
    /// strictly sorted with unique keys, so a shared boundary key would
    /// become a duplicate (debug-asserted).
    ///
    /// # Panics
    /// Panics if the combined length exceeds `CHUNK_CAP`.
    pub fn merge(a: &Self, b: &Self) -> Self {
        let (lo, hi) = if a.data[0] <= b.data[0] {
            (a, b)
        } else {
            (b, a)
        };
        let mut c = *lo;
        c.count += hi.count;
        c.data[lo.len()..lo.len() + hi.len()].copy_from_slice(hi.as_slice());
        debug_assert!(
            is_sorted(c.as_slice()),
            "Chunk::merge inputs must have disjoint key ranges",
        );
        c
    }

    /// Smallest value in chunk (for split keys).
    #[inline(always)]
    pub fn min(&self) -> u32 {
        debug_assert!(!self.is_empty());
        self.data[0]
    }

    /// Largest value in chunk.
    #[inline(always)]
    pub fn max(&self) -> u32 {
        debug_assert!(!self.is_empty());
        self.data[self.count as usize - 1]
    }
}

#[inline]
fn is_sorted(s: &[u32]) -> bool {
    s.windows(2).all(|w| w[0] < w[1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_chunk() {
        let c = Chunk::empty();
        assert_eq!(c.len(), 0);
        assert!(c.is_empty());
        assert!(!c.is_full());
    }

    #[test]
    fn from_sorted() {
        let c = Chunk::from_sorted(&[10, 20, 30]);
        assert_eq!(c.len(), 3);
        assert_eq!(c.as_slice(), &[10, 20, 30]);
    }

    #[test]
    fn insert_maintains_sort() {
        let c = Chunk::from_sorted(&[10, 30, 50]);
        let c2 = c.insert(20).unwrap();
        assert_eq!(c2.as_slice(), &[10, 20, 30, 50]);
        let c3 = c2.insert(5).unwrap();
        assert_eq!(c3.as_slice(), &[5, 10, 20, 30, 50]);
        let c4 = c3.insert(100).unwrap();
        assert_eq!(c4.as_slice(), &[5, 10, 20, 30, 50, 100]);
    }

    #[test]
    fn insert_duplicate_returns_none() {
        let c = Chunk::from_sorted(&[10, 20, 30]);
        assert!(c.insert(20).is_none());
    }

    #[test]
    fn split_and_merge() {
        let c = Chunk::from_sorted(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let (left, right) = c.split();
        assert_eq!(left.as_slice(), &[1, 2, 3, 4]);
        assert_eq!(right.as_slice(), &[5, 6, 7, 8]);
        let merged = Chunk::merge(&left, &right);
        assert_eq!(merged.as_slice(), c.as_slice());
    }

    #[test]
    fn fill_to_capacity() {
        let mut c = Chunk::empty();
        for i in 0..CHUNK_CAP as u32 {
            c = c.insert(i * 10).unwrap();
        }
        assert!(c.is_full());
        assert_eq!(c.len(), CHUNK_CAP);
    }

    #[test]
    fn search() {
        let c = Chunk::from_sorted(&[10, 20, 30, 40, 50]);
        assert_eq!(c.search(30), Ok(2));
        assert_eq!(c.search(25), Err(2));
        assert_eq!(c.search(5), Err(0));
        assert_eq!(c.search(55), Err(5));
    }

    #[test]
    fn largest_u32_is_an_ordinary_value() {
        let c = Chunk::from_sorted(&[10, 20]);
        assert_eq!(c.search(u32::MAX), Err(2));
        let c = c.insert(u32::MAX).unwrap();
        assert_eq!(c.as_slice(), &[10, 20, u32::MAX]);
        assert_eq!(c.search(u32::MAX), Ok(2));
        assert_eq!(c.search(30), Err(2));
        assert!(c.insert(u32::MAX).is_none());
    }
}
