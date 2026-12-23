//! Claim, publish and retire counters shared by the device submission rings.

use core::sync::atomic::{AtomicU32, Ordering};

/// Multi-producer index bookkeeping for a power-of-two hardware ring.
///
/// Producers claim indices concurrently but publish in claim order, so the
/// doorbell never covers a slot another producer is still writing. Counters
/// run freely; [`Self::slot`] maps one to its ring position.
#[derive(Debug)]
pub struct SubmissionRing {
    depth: u32,
    /// Most entries outstanding at once.
    capacity: u32,
    claimed: AtomicU32,
    published: AtomicU32,
    retired: AtomicU32,
}

impl SubmissionRing {
    /// A ring of `depth` slots (a power of two) that may hold `capacity`
    /// outstanding entries: `depth`, or one less where the device reads
    /// head == tail as empty.
    pub fn new(depth: u32, capacity: u32) -> Option<Self> {
        (depth.is_power_of_two() && (1..=depth).contains(&capacity)).then_some(Self {
            depth,
            capacity,
            claimed: AtomicU32::new(0),
            published: AtomicU32::new(0),
            retired: AtomicU32::new(0),
        })
    }

    /// Slots in the ring.
    pub fn depth(&self) -> u32 {
        self.depth
    }

    /// Entries claimed and not yet retired.
    pub fn in_flight(&self) -> u32 {
        // Head first, so the tail read after it is never behind it.
        let head = self.retired.load(Ordering::Acquire);
        self.claimed.load(Ordering::Acquire).wrapping_sub(head)
    }

    /// Entries published to the device so far, as a free-running count.
    pub fn published(&self) -> u32 {
        self.published.load(Ordering::Acquire)
    }

    /// Ring position of `index`.
    pub fn slot(&self, index: u32) -> usize {
        (index & (self.depth - 1)) as usize
    }

    /// Claim the next index, or `None` when `capacity` are outstanding.
    pub fn try_claim(&self) -> Option<u32> {
        let mut tail = self.claimed.load(Ordering::Relaxed);
        loop {
            let head = self.retired.load(Ordering::Acquire);
            if tail.wrapping_sub(head) >= self.capacity {
                // The head may have moved past a stale tail; only an
                // unmoved tail makes this a full ring.
                let now = self.claimed.load(Ordering::Acquire);
                if now == tail {
                    return None;
                }
                tail = now;
                continue;
            }
            match self.claimed.compare_exchange_weak(
                tail,
                tail.wrapping_add(1),
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(tail),
                Err(now) => tail = now,
            }
        }
    }

    /// Publish claimed `index`, whose slot is fully written, by calling
    /// `doorbell` with the count of entries the device may now fetch.
    ///
    /// Waits for every lower index to be published first; their producers
    /// have claimed, so each is on its way here.
    pub fn publish(&self, index: u32, doorbell: impl FnOnce(u32)) {
        while self.published.load(Ordering::Acquire) != index {
            core::hint::spin_loop();
        }
        device_write_barrier();
        let count = index.wrapping_add(1);
        doorbell(count);
        self.published.store(count, Ordering::Release);
    }

    /// Mark the `n` oldest outstanding entries complete, freeing their slots.
    pub fn retire(&self, n: u32) {
        debug_assert!(n <= self.in_flight(), "retiring entries never claimed");
        self.retired.fetch_add(n, Ordering::Release);
    }
}

/// Order every prior store to DMA-visible memory before a following
/// doorbell store, as seen by the device.
///
/// An atomic release orders stores for other CPUs only; on aarch64 it is
/// `dmb ish`, which does not cover a device reading memory. This is the
/// kernel's `wmb()`.
#[inline(always)]
fn device_write_barrier() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `sfence` has no preconditions.
    unsafe {
        core::arch::x86_64::_mm_sfence();
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `dsb st` has no preconditions; it only waits for prior stores.
    unsafe {
        core::arch::asm!("dsb st", options(nostack, preserves_flags));
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    core::sync::atomic::fence(Ordering::SeqCst);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_is_checked() {
        assert!(SubmissionRing::new(8, 8).is_some());
        assert!(SubmissionRing::new(8, 7).is_some());
        assert!(SubmissionRing::new(8, 9).is_none());
        assert!(SubmissionRing::new(6, 6).is_none());
        assert!(SubmissionRing::new(0, 0).is_none());
        assert!(SubmissionRing::new(1, 0).is_none());
    }

    #[test]
    fn capacity_bounds_what_is_outstanding() {
        let ring = SubmissionRing::new(4, 3).unwrap();
        assert_eq!([(); 3].map(|()| ring.try_claim()), [0, 1, 2].map(Some));
        assert_eq!(ring.try_claim(), None);
        ring.retire(1);
        assert_eq!(ring.try_claim(), Some(3));
        assert_eq!((ring.in_flight(), ring.slot(3), ring.slot(4)), (3, 3, 0));
    }

    /// Producers racing retirement never see a full ring while fewer than
    /// `capacity` are outstanding, and the doorbell only counts forward.
    #[test]
    fn concurrent_producers_publish_in_claim_order() {
        const THREADS: u32 = 4;
        const PER_THREAD: u32 = 5_000;
        // Each thread holds at most one entry, so the ring is never full.
        let ring = SubmissionRing::new(8, THREADS).unwrap();
        let doorbell = AtomicU32::new(0);
        std::thread::scope(|s| {
            for _ in 0..THREADS {
                s.spawn(|| {
                    for _ in 0..PER_THREAD {
                        let index = ring.try_claim().expect("a free slot");
                        ring.publish(index, |count| {
                            assert_eq!(doorbell.swap(count, Ordering::Relaxed), index);
                        });
                        ring.retire(1);
                    }
                });
            }
        });
        assert_eq!(ring.published(), THREADS * PER_THREAD);
        assert_eq!(ring.in_flight(), 0);
    }
}
