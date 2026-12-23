//! Dirty-vertex tracking for historical embedding maintenance.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Dirty-node bitmap for historical embedding tracking: one bit per vertex,
/// set when a commit adds an edge at it, cleared by a drain.
///
/// Marks and drains exclude each other through [`marking`](Self::marking),
/// which a commit holds from its first mark until its snapshot is out. A
/// drained vertex's edges are therefore in any snapshot acquired after the
/// drain. Queries stay lock-free.
pub(crate) struct DirtyBitmap {
    words: Vec<AtomicU64>,
    marking: Mutex<()>,
}

/// Marks buffered before they are folded into a guard's own bitmap.
const MARK_BUF: usize = 8192;

/// One guard's marks, kept off the shared bitmap until it commits.
///
/// Marks are buffered, sorted, then folded in one ascending pass: marking
/// edge by edge would cost two random-line writes per insert, each a likely
/// DRAM + TLB miss on a multi-hundred-MB bitmap.
pub(crate) struct PendingMarks {
    buf: Vec<u32>,
    words: Vec<u64>,
    /// Indices of the nonzero `words`.
    touched: Vec<u32>,
}

impl PendingMarks {
    pub(crate) fn new(num_vertices: usize) -> Self {
        Self {
            buf: Vec::with_capacity(MARK_BUF),
            words: vec![0; num_vertices.div_ceil(64)],
            touched: Vec::with_capacity(MARK_BUF),
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, vertex: u32) {
        if self.buf.len() == MARK_BUF {
            self.fold();
        }
        self.buf.push(vertex);
    }

    fn fold(&mut self) {
        self.buf.sort_unstable();
        for group in self.buf.chunk_by(|a, b| a / 64 == b / 64) {
            let i = group[0] / 64;
            let word = &mut self.words[i as usize];
            if *word == 0 {
                self.touched.push(i);
            }
            *word |= group.iter().fold(0, |m, v| m | 1 << (v % 64));
        }
        self.buf.clear();
    }

    /// Move every mark to the shared bitmap.
    pub(crate) fn commit(&mut self, shared: &Marking<'_>) {
        self.fold();
        for i in self.touched.drain(..) {
            let mask = std::mem::take(&mut self.words[i as usize]);
            let word = &shared.words[i as usize];
            // Load + store: `shared` is the bitmap's only mutator.
            word.store(word.load(Ordering::Relaxed) | mask, Ordering::Release);
        }
        self.touched.shrink_to(1 << 16);
    }
}

/// Permission to change the bitmap.
pub(crate) struct Marking<'a> {
    words: &'a [AtomicU64],
    _lock: MutexGuard<'a, ()>,
}

impl DirtyBitmap {
    pub(crate) fn new(num_vertices: usize) -> Self {
        Self {
            words: std::iter::repeat_with(|| AtomicU64::new(0))
                .take(num_vertices.div_ceil(64))
                .collect(),
            marking: Mutex::new(()),
        }
    }

    pub(crate) fn marking(&self) -> Marking<'_> {
        Marking {
            words: &self.words,
            // The lock guards no data that a panic could leave half-written.
            _lock: self.marking.lock().unwrap_or_else(PoisonError::into_inner),
        }
    }

    /// Check if a vertex is dirty. Returns `false` if `vertex` is out of bounds.
    #[inline]
    pub(crate) fn is_dirty(&self, vertex: u32) -> bool {
        self.words
            .get(vertex as usize / 64)
            .is_some_and(|w| w.load(Ordering::Acquire) >> (vertex % 64) & 1 != 0)
    }

    /// Count set bits across all words.
    pub(crate) fn count_dirty(&self) -> usize {
        self.words
            .iter()
            .map(|w| w.load(Ordering::Acquire).count_ones() as usize)
            .sum()
    }
}

impl Marking<'_> {
    /// Collect all dirty vertices, ascending, and clear them.
    pub(crate) fn drain(&self) -> Vec<u32> {
        let mut result = Vec::new();
        for (i, w) in self.words.iter().enumerate() {
            let base = i as u32 * 64;
            let mut bits = w.load(Ordering::Relaxed);
            if bits == 0 {
                continue;
            }
            w.store(0, Ordering::Release);
            while bits != 0 {
                result.push(base + bits.trailing_zeros());
                bits &= bits - 1; // clear lowest set bit
            }
        }
        result
    }

    /// Clear all dirty bits.
    pub(crate) fn clear(&self) {
        for w in self.words {
            w.store(0, Ordering::Release);
        }
    }
}
