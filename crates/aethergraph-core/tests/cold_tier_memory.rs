//! Heap held by a cold-tier gather, measured with a counting allocator.

#![cfg(feature = "zstd-tier")]

use aethergraph_core::features::ColdTier;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: both methods forward to `System` with the caller's layout.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let live = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
        PEAK.fetch_max(live, Ordering::Relaxed);
        // SAFETY: the caller upholds `GlobalAlloc::alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        // SAFETY: `ptr` came from `alloc` above with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Scattered rows touch nearly every block of the tier. Memory must follow
/// the rows returned, not the blocks decompressed on the way.
#[test]
fn a_scattered_gather_does_not_hold_every_block_it_touches() {
    const MIB: usize = 1 << 20;
    let row_bytes = 512;
    let num_rows = 64 * MIB / row_bytes;
    let data: Vec<u8> = (0..num_rows * row_bytes)
        .map(|i| (i / row_bytes % 251) as u8)
        .collect();
    let tier = ColdTier::build(&data, row_bytes, 1).unwrap();

    let rows: Vec<u32> = (0..4096u32).map(|i| i * 31 % num_rows as u32).collect();
    let before = LIVE.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let got = tier.gather_rows(&rows).unwrap();
    let extra = PEAK.load(Ordering::Relaxed) - before;

    for (&row, got) in rows.iter().zip(got.chunks_exact(row_bytes)) {
        assert!(got.iter().all(|&b| b == (row % 251) as u8), "row {row}");
    }
    assert!(
        extra < 8 * MIB,
        "a {} MiB gather held {} MiB",
        got.len() / MIB,
        extra / MIB
    );
}
