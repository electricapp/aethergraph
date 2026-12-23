//! The reader gate: which arena slots a live traversal may still hold.
//!
//! Atomics come from `crate::sync`, so the loom test compiles this very
//! file against loom's.

use crate::pad::CachePadded;
use crate::sync::{AtomicU64, Ordering, fence};
use std::cell::Cell;

/// The writer's phase counter, as a point retired slots can wait for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Phase(u64);

impl Phase {
    /// The phase by which a slot unpublished during `self` is unobservable.
    pub(crate) fn grace(self) -> Self {
        Self(self.0 + 2)
    }
}

/// One stripe of the reader gate: live-reader counts for the two phase
/// buckets. Counts are exact — entry increments and exit decrements the
/// same bucket — so any number of threads, and nested guards, may share a
/// stripe.
struct GateStripe {
    active: [AtomicU64; 2],
}

/// Two-phase striped reader gate.
///
/// A reader enters the bucket named by the phase's low bit (SeqCst RMW)
/// and leaves the same bucket (Release). The writer advances the phase
/// only after proving the bucket the next phase reuses is empty, so a
/// slot unpublished while the phase was `p` is unobservable once the
/// phase reaches `p + 2`: those two advances drained both buckets after
/// the unpublishing store.
///
/// Each emptiness proof follows a SeqCst fence, and readers load roots
/// with SeqCst after their SeqCst entry RMW. A reader whose entry the
/// proof missed is therefore ordered after the fence and loads the new
/// root; a reader it counted holds the bucket non-empty until it leaves,
/// and its Release exit synchronizes with the proof's Acquire load.
///
/// `N` padded stripes keep concurrent readers off one cache line while
/// staying cheap to scan.
pub(crate) struct ReadGate<const N: usize> {
    /// Low bit picks the bucket new readers enter. Written only by the
    /// writer; readers use it only to steer, never for correctness.
    phase: CachePadded<AtomicU64>,
    stripes: [CachePadded<GateStripe>; N],
}

impl<const N: usize> ReadGate<N> {
    pub(crate) fn new() -> Self {
        Self {
            phase: CachePadded(AtomicU64::new(0)),
            stripes: std::array::from_fn(|_| {
                CachePadded(GateStripe {
                    active: [AtomicU64::new(0), AtomicU64::new(0)],
                })
            }),
        }
    }

    #[inline]
    pub(crate) fn enter(&self) -> ReadGuard<'_> {
        let bucket = (self.phase.0.load(Ordering::Relaxed) & 1) as usize;
        let bucket = &self.stripes[gate_stripe() % N].0.active[bucket];
        bucket.fetch_add(1, Ordering::SeqCst);
        ReadGuard { bucket }
    }

    /// The writer's current phase. Only the writer stores it, and writer
    /// handoff synchronizes through the graph's writer lock.
    #[inline]
    pub(crate) fn phase(&self) -> Phase {
        Phase(self.phase.0.load(Ordering::Relaxed))
    }

    fn bucket_empty(&self, bucket: usize) -> bool {
        self.stripes
            .iter()
            .all(|s| s.0.active[bucket].load(Ordering::Acquire) == 0)
    }

    /// Advance the phase as far as drained buckets allow and return it.
    /// Writer-only. Two steps is the most any pending batch needs.
    pub(crate) fn advance(&self) -> Phase {
        let Phase(mut phase) = self.phase();
        fence(Ordering::SeqCst);
        for _ in 0..2 {
            if !self.bucket_empty(((phase + 1) & 1) as usize) {
                break;
            }
            phase += 1;
            self.phase.0.store(phase, Ordering::Relaxed);
        }
        Phase(phase)
    }
}

/// Per-thread stripe assignment: round-robin at first use, cached in a
/// thread-local so gate entry is one cached load plus one striped RMW.
/// Steers only, so it stays on std's atomics under loom.
fn gate_stripe() -> usize {
    thread_local! {
        static STRIPE: Cell<Option<usize>> = const { Cell::new(None) };
    }
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    STRIPE.with(|s| {
        s.get().unwrap_or_else(|| {
            let v = NEXT.fetch_add(1, Ordering::Relaxed);
            s.set(Some(v));
            v
        })
    })
}

/// RAII gate entry for one traversal. Hold it across every dereference of
/// arena nodes; drop it as soon as the data has been copied out. Guards
/// nest freely: each one leaves exactly the bucket it entered.
pub(crate) struct ReadGuard<'a> {
    bucket: &'a AtomicU64,
}

impl Drop for ReadGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.bucket.fetch_sub(1, Ordering::Release);
    }
}
