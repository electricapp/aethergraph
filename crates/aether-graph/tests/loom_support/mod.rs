//! Loom's stand-ins for the crate's `sync` module, so a loom test can
//! compile the shipped source files as they are.

pub(crate) use loom::sync::atomic::{Ordering, fence};
pub(crate) use loom::sync::{Arc, Mutex};

/// Loom orders SeqCst accesses only as AcqRel, but models SeqCst fences
/// fully. A SeqCst RMW followed by one is the same thing for a store-buffer
/// pairing.
pub(crate) struct AtomicU64(loom::sync::atomic::AtomicU64);

impl AtomicU64 {
    pub(crate) fn new(v: u64) -> Self {
        Self(loom::sync::atomic::AtomicU64::new(v))
    }

    pub(crate) fn load(&self, order: Ordering) -> u64 {
        self.0.load(order)
    }

    pub(crate) fn store(&self, v: u64, order: Ordering) {
        self.0.store(v, order);
    }

    pub(crate) fn fetch_add(&self, v: u64, order: Ordering) -> u64 {
        let old = self.0.fetch_add(v, order);
        if order == Ordering::SeqCst {
            fence(Ordering::SeqCst);
        }
        old
    }

    pub(crate) fn fetch_sub(&self, v: u64, order: Ordering) -> u64 {
        self.0.fetch_sub(v, order)
    }
}
