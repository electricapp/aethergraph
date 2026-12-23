//! Historical embedding cache for GNNAutoScale-style incremental training.
//!
//! Caches intermediate-layer embeddings per node. At each training step,
//! only nodes in the dirty set are recomputed -- the rest use cached values.
//! This turns a 230M-node problem into a ~100K-node problem per batch.

use rustc_hash::FxHashSet;

/// Per-node state, 12 bytes; all-zero is "never touched".
#[derive(Debug, Clone, Copy, Default)]
struct Entry {
    /// Row in the row store, plus one; 0 before the first write.
    row: u32,
    /// Generation the usable embedding was computed for; 0 if there is none.
    computed: u32,
    /// Generation that last changed the node's neighborhood.
    changed: u32,
}

impl Entry {
    /// The row, if it holds a usable embedding.
    #[inline]
    fn usable(self) -> Option<usize> {
        (self.computed != 0).then(|| self.row as usize - 1)
    }
}

/// A zero-filled array whose pages are committed on first write.
///
/// On Unix the full length is *reserved* as one anonymous mapping, so
/// resident memory tracks touched pages while indexing stays a single
/// `base + i`, with no growth copies. 118 GB of virtual space for 230M × 128
/// dims costs nothing until rows are written.
#[cfg(unix)]
#[derive(Debug)]
struct Reserved<T> {
    base: std::ptr::NonNull<T>,
    len: usize,
}

/// Types for which all-zero bytes are a valid value.
#[cfg(unix)]
trait Zeroable: Copy {}
#[cfg(unix)]
impl Zeroable for f32 {}
#[cfg(unix)]
impl Zeroable for Entry {}

#[cfg(unix)]
// SAFETY: the mapping is owned by this value and reached only through the
// usual borrows of it.
unsafe impl<T: Send> Send for Reserved<T> {}
#[cfg(unix)]
// SAFETY: see Send.
unsafe impl<T: Sync> Sync for Reserved<T> {}

#[cfg(unix)]
impl<T: Zeroable> Reserved<T> {
    fn new(len: usize) -> Self {
        const { assert!(align_of::<T>() <= 4096 && size_of::<T>() > 0) };
        let bytes = Self::bytes(len);
        // MAP_NORESERVE skips commit charging for the reservation; macOS
        // overcommits anonymous memory by default, and Miri has no such flag.
        #[cfg(all(target_os = "linux", not(miri)))]
        let noreserve = libc::MAP_NORESERVE;
        #[cfg(not(all(target_os = "linux", not(miri))))]
        let noreserve = 0;
        // SAFETY: anonymous private mapping with no file backing; length is
        // non-zero.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | noreserve,
                -1,
                0,
            )
        };
        assert!(
            raw != libc::MAP_FAILED,
            "EmbeddingCache: failed to reserve {bytes} bytes of virtual space"
        );
        Self {
            base: std::ptr::NonNull::new(raw.cast()).expect("mmap returned null"),
            len,
        }
    }
}

#[cfg(unix)]
impl<T> Reserved<T> {
    fn bytes(len: usize) -> usize {
        len.checked_mul(size_of::<T>())
            .expect("reservation size overflows usize")
            .max(4096)
    }
}

#[cfg(unix)]
impl<T> std::ops::Deref for Reserved<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        // SAFETY: `new` mapped `len` elements; untouched pages read as zero,
        // which is a valid `T` (`Zeroable`).
        unsafe { std::slice::from_raw_parts(self.base.as_ptr(), self.len) }
    }
}

#[cfg(unix)]
impl<T> std::ops::DerefMut for Reserved<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as `deref`, and `&mut self` guarantees exclusivity.
        unsafe { std::slice::from_raw_parts_mut(self.base.as_ptr(), self.len) }
    }
}

#[cfg(unix)]
impl<T> Drop for Reserved<T> {
    fn drop(&mut self) {
        // SAFETY: base and length came from the successful mmap in `new`.
        unsafe {
            libc::munmap(self.base.as_ptr().cast(), Self::bytes(self.len));
        }
    }
}

/// Lazily committed embedding rows, padded so rows of odd dims don't
/// straddle cache lines. Non-Unix targets allocate them in blocks.
#[derive(Debug)]
struct RowStore {
    #[cfg(unix)]
    rows: Reserved<f32>,
    #[cfg(not(unix))]
    blocks: Vec<Vec<f32>>,
    /// Embedding dimension.
    dim: usize,
    /// Row stride in f32s.
    stride: usize,
}

/// Rows per storage block in the non-Unix fallback.
#[cfg(not(unix))]
const BLOCK_ROWS: usize = 4096;

impl RowStore {
    #[cfg_attr(not(unix), allow(unused_variables))]
    fn new(num_rows: usize, dim: usize) -> Self {
        let stride = dim
            .checked_next_multiple_of(16)
            .expect("embedding dim overflows usize");
        Self {
            #[cfg(unix)]
            rows: Reserved::new(
                num_rows
                    .checked_mul(stride)
                    .expect("row store size overflows usize"),
            ),
            #[cfg(not(unix))]
            blocks: Vec::new(),
            dim,
            stride,
        }
    }

    #[inline]
    fn row(&self, r: usize) -> &[f32] {
        #[cfg(unix)]
        let (block, r) = (&self.rows[..], r);
        #[cfg(not(unix))]
        let (block, r) = (&self.blocks[r / BLOCK_ROWS][..], r % BLOCK_ROWS);
        &block[r * self.stride..][..self.dim]
    }

    #[inline]
    fn row_mut(&mut self, r: usize) -> &mut [f32] {
        #[cfg(unix)]
        let (block, r) = (&mut self.rows[..], r);
        #[cfg(not(unix))]
        let (block, r) = {
            while self.blocks.len() <= r / BLOCK_ROWS {
                self.blocks.push(vec![0.0; BLOCK_ROWS * self.stride]);
            }
            (&mut self.blocks[r / BLOCK_ROWS][..], r % BLOCK_ROWS)
        };
        &mut block[r * self.stride..][..self.dim]
    }
}

/// Per-layer embedding cache.
///
/// Stores one embedding vector per *computed* node for a single GNN
/// layer. Storage is sparse and lazy: address space for the full matrix is
/// reserved but committed per page on first write, and rows are handed out
/// in write order, so resident size is about `touched_nodes × stride × 4`
/// bytes plus 12 bytes per node on touched index pages.
///
/// An embedding is usable until its node's neighborhood changes; that is
/// the one notion of staleness here. How long ago it was computed is
/// available separately, from [`computed_at`](Self::computed_at).
#[derive(Debug)]
pub struct EmbeddingCache {
    store: RowStore,
    /// Rows handed out so far. Rows are never freed.
    rows: usize,
    /// Indexed by node.
    #[cfg(unix)]
    entries: Reserved<Entry>,
    #[cfg(not(unix))]
    entries: Vec<Entry>,
    /// Bumped by [`advance_epoch`](Self::advance_epoch); starts at 1.
    generation: u32,
}

impl EmbeddingCache {
    /// Create a cache for up to `num_nodes` nodes with `dim`-dimensional
    /// embeddings. No per-node memory is committed until a node is
    /// written.
    ///
    /// # Panics
    /// Panics if `dim == 0`, or if `num_nodes` exceeds the u32 id range.
    pub fn new(num_nodes: usize, dim: usize) -> Self {
        assert!(dim > 0, "embedding dim must be > 0");
        assert!(
            num_nodes <= u32::MAX as usize,
            "num_nodes {num_nodes} exceeds u32::MAX"
        );
        Self {
            store: RowStore::new(num_nodes, dim),
            rows: 0,
            #[cfg(unix)]
            entries: Reserved::new(num_nodes),
            #[cfg(not(unix))]
            entries: vec![Entry::default(); num_nodes],
            generation: 1,
        }
    }

    #[inline]
    fn entry(&self, node: u32) -> Entry {
        self.entries.get(node as usize).copied().unwrap_or_default()
    }

    /// The usable cached embedding for `node`: `None` when it was never
    /// computed, or its neighborhood changed since.
    #[inline]
    pub fn get_if_computed(&self, node: u32) -> Option<&[f32]> {
        self.entry(node).usable().map(|row| self.store.row(row))
    }

    /// Write an embedding computed for the current generation.
    ///
    /// # Panics
    /// Panics if `node >= num_nodes` or `embedding.len() != dim`.
    pub fn update(&mut self, node: u32, embedding: &[f32]) {
        self.update_from(node, embedding, self.generation);
    }

    /// Write an embedding computed for `generation`, unless the node's
    /// neighborhood has changed since then. Returns whether it was written.
    ///
    /// # Panics
    /// As [`update`](Self::update).
    pub fn update_from(&mut self, node: u32, embedding: &[f32], generation: u32) -> bool {
        let num_nodes = self.entries.len();
        let Some(entry) = self.entries.get_mut(node as usize) else {
            panic!("EmbeddingCache: node {node} out of range (num_nodes {num_nodes})");
        };
        assert_eq!(embedding.len(), self.store.dim, "embedding length");
        if generation < entry.changed {
            return false;
        }
        if entry.row == 0 {
            self.rows += 1;
            // At most one row per node, and nodes fit u32.
            entry.row = self.rows as u32;
        }
        entry.computed = generation;
        let row = entry.row as usize - 1;
        self.store.row_mut(row).copy_from_slice(embedding);
        true
    }

    /// Must `node` be recomputed? True for a node that was never computed,
    /// was invalidated since, or is out of range.
    #[inline]
    pub fn is_stale(&self, node: u32) -> bool {
        self.entry(node).usable().is_none()
    }

    /// Generation `node`'s usable embedding was computed for.
    #[inline]
    pub fn computed_at(&self, node: u32) -> Option<u32> {
        let at = self.entry(node).computed;
        (at != 0).then_some(at)
    }

    /// `node`'s neighborhood changed as of the current generation: drop its
    /// embedding from service, and refuse one computed for an earlier
    /// generation. Out-of-range nodes are ignored.
    pub fn invalidate(&mut self, node: u32) {
        if let Some(entry) = self.entries.get_mut(node as usize) {
            entry.changed = self.generation;
            entry.computed = 0;
        }
    }

    /// Increment the generation counter (call at epoch boundary).
    ///
    /// # Panics
    /// Panics after `u32::MAX` epochs.
    pub fn advance_epoch(&mut self) {
        self.generation = self.generation.checked_add(1).expect("epochs fit u32");
    }

    /// Nodes from `candidates` that are in `dirty` or
    /// [stale](Self::is_stale), in `candidates` order. Out-of-range
    /// candidates are dropped.
    pub fn stale_nodes(&self, candidates: &[u32], dirty: &[u32]) -> Vec<u32> {
        let dirty: FxHashSet<u32> = dirty.iter().copied().collect();
        candidates
            .iter()
            .copied()
            .filter(|&n| (n as usize) < self.entries.len())
            .filter(|&n| self.is_stale(n) || dirty.contains(&n))
            .collect()
    }

    /// Embedding dimension.
    #[inline]
    pub fn dim(&self) -> usize {
        self.store.dim
    }

    /// Number of addressable nodes.
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.entries.len()
    }

    /// Current generation counter.
    #[inline]
    pub fn generation(&self) -> u32 {
        self.generation
    }

    /// Number of nodes with allocated rows (memory ≈ this × dim × 4 bytes).
    #[inline]
    pub fn computed_nodes(&self) -> usize {
        self.rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_basic() {
        let mut cache = EmbeddingCache::new(10, 4);
        let emb = [1.0, 2.0, 3.0, 4.0];
        cache.update(0, &emb);
        assert_eq!(cache.get_if_computed(0), Some(&emb[..]));
        assert!(!cache.is_stale(0));
        assert!(cache.is_stale(1));
        assert!(cache.is_stale(u32::MAX));
    }

    #[test]
    fn staleness_is_what_get_reports() {
        let mut cache = EmbeddingCache::new(10, 4);
        cache.update(0, &[1.0; 4]);
        cache.update(1, &[2.0; 4]);
        cache.advance_epoch();
        cache.invalidate(1);
        for node in 0..10 {
            assert_eq!(cache.is_stale(node), cache.get_if_computed(node).is_none());
        }
        assert!(!cache.is_stale(0), "an unchanged node stays usable");
        assert_eq!(cache.computed_at(0), Some(1));
        assert_eq!(cache.generation(), 2);
        assert_eq!(cache.computed_at(5), None);
    }

    #[test]
    fn stale_nodes_keeps_order_and_drops_out_of_range() {
        let mut cache = EmbeddingCache::new(5, 2);
        for i in 0..5u32 {
            cache.update(i, &[i as f32; 2]);
        }
        cache.advance_epoch();
        cache.invalidate(4);
        // 4 is stale, 0 is dirty, 2 is neither, 9 does not exist.
        assert_eq!(cache.stale_nodes(&[4, 2, 9, 0], &[9, 0]), vec![4, 0]);
    }

    #[test]
    fn allocation_is_lazy_and_proportional_to_touched_nodes() {
        // A billion-node cache costs nothing until nodes are written.
        let mut cache = EmbeddingCache::new(1_000_000_000, 128);
        assert_eq!(cache.computed_nodes(), 0);
        for n in 0..100u32 {
            cache.update(n * 1_000_000, &[1.0; 128]);
        }
        assert_eq!(cache.computed_nodes(), 100);
        assert!(cache.get_if_computed(5).is_none());
        assert!(cache.get_if_computed(0).is_some());
    }

    #[test]
    fn invalidate_hides_node_until_update() {
        let mut cache = EmbeddingCache::new(10, 4);
        cache.update(0, &[1.0; 4]);
        assert!(cache.get_if_computed(0).is_some());
        cache.invalidate(0);
        assert!(cache.get_if_computed(0).is_none());
        cache.update(0, &[2.0; 4]);
        assert_eq!(cache.get_if_computed(0), Some(&[2.0f32; 4][..]));
        // Rows are reused, and unknown nodes ignored.
        assert_eq!(cache.computed_nodes(), 1);
        cache.invalidate(10);
    }

    #[test]
    fn an_embedding_older_than_the_last_change_is_refused() {
        let mut cache = EmbeddingCache::new(10, 1);
        let before = cache.generation();
        cache.advance_epoch();
        // Node 3 has no row yet; the change must be remembered anyway.
        cache.invalidate(3);
        assert!(!cache.update_from(3, &[1.0], before));
        assert!(cache.is_stale(3));
        assert!(cache.update_from(4, &[1.0], before), "node 4 never changed");
        assert!(cache.update_from(3, &[2.0], cache.generation()));
        assert_eq!(cache.get_if_computed(3), Some(&[2.0][..]));
    }

    #[test]
    fn a_wrong_length_leaves_the_node_uncomputed() {
        let mut cache = EmbeddingCache::new(10, 4);
        let bad = std::panic::AssertUnwindSafe(|| cache.update(0, &[1.0; 3]));
        assert!(std::panic::catch_unwind(bad).is_err());
        assert!(cache.is_stale(0));
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn update_out_of_range_panics() {
        let mut cache = EmbeddingCache::new(10, 4);
        cache.update(10, &[0.0; 4]);
    }
}
