//! K1.1 BaM / GIDS-style GPU-initiated NVMe path.
//!
//! Host side: map controller BAR0 as I/O memory, place SQ/CQ rings in a
//! DMA-visible buffer (VRAM via GPUDirect or pinned host), submit
//! [`super::NvmeRwSqe`] entries, and ring the submission-queue doorbell with
//! a volatile MMIO store.
//!
//! GPU threads reuse the same ring protocol: claim a slot, write it, publish
//! in claim order. Mapping BAR0 through `cudaHostRegisterIoMemory` is the
//! hardware step — this module owns the queue arithmetic and MMIO contract.

use super::NvmeRwSqe;
use crate::internal::device::ring::SubmissionRing;
use core::ptr::NonNull;
use core::sync::atomic::AtomicU32;

/// NVMe doorbell stride is typically 4 or more dwords; CAP.DSTRD encodes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvmeDoorbellLayout {
    /// Byte offset of SQ0 tail doorbell from BAR0.
    pub sq0_tdbl_bytes: u32,
    /// Doorbel stride in bytes (`4 << CAP.DSTRD`).
    pub stride_bytes: u32,
}

impl NvmeDoorbellLayout {
    /// Spec-default: SQ0 TDBL at 0x1000, stride 4.
    pub const fn legacy() -> Self {
        Self {
            sq0_tdbl_bytes: 0x1000,
            stride_bytes: 4,
        }
    }

    /// Byte offset of the submission-queue tail doorbell for `qid`.
    pub const fn sq_tdbl_offset(self, qid: u16) -> u32 {
        self.sq0_tdbl_bytes + (qid as u32) * 2 * self.stride_bytes
    }

    /// Byte offset of the completion-queue head doorbell for `qid`.
    pub const fn cq_hdbl_offset(self, qid: u16) -> u32 {
        self.sq0_tdbl_bytes + (qid as u32) * 2 * self.stride_bytes + self.stride_bytes
    }
}

/// Power-of-two submission / completion queue pair living in shared memory.
#[derive(Debug)]
pub struct BamQueuePair {
    pub qid: u16,
    /// Submission-queue indices.
    pub sq: SubmissionRing,
    pub phase: AtomicU32,
}

impl BamQueuePair {
    /// Largest NVMe I/O queue a controller can expose (`CAP.MQES` is a
    /// zero-based 16-bit field).
    pub const MAX_DEPTH: u32 = 1 << 16;

    /// `depth` must be a power of two in `2..=MAX_DEPTH`. The queue holds
    /// `depth - 1` commands: the controller reads head == tail as empty.
    pub fn new(qid: u16, depth: u32) -> Option<Self> {
        if !(2..=Self::MAX_DEPTH).contains(&depth) {
            return None;
        }
        Some(Self {
            qid,
            sq: SubmissionRing::new(depth, depth - 1)?,
            phase: AtomicU32::new(1),
        })
    }
}

/// Host-visible BaM controller view: the mapped SQ tail doorbell plus one
/// I/O queue pair.
#[derive(Debug)]
pub struct BamController {
    pub doorbells: NvmeDoorbellLayout,
    pub qp: BamQueuePair,
    /// SQ tail doorbell register of `qp`, inside the mapped BAR0.
    sq_tail_doorbell: NonNull<u32>,
}

// SAFETY: the doorbell is device MMIO with no thread affinity, and stores to
// it are volatile.
unsafe impl Send for BamController {}

impl BamController {
    /// Take queue `qid` of a controller whose BAR0 is mapped at `bar0`.
    /// `None` for an invalid depth, or a mapping of `len` bytes that does
    /// not reach the queue's doorbell.
    ///
    /// # Safety
    /// `bar0` must point at `len` bytes of 4-aligned device MMIO (e.g. from
    /// `mmap(/sys/bus/pci/.../resource0)` or `cudaHostRegisterIoMemory`)
    /// that stays mapped for the controller's life.
    pub unsafe fn new(
        qid: u16,
        depth: u32,
        doorbells: NvmeDoorbellLayout,
        bar0: NonNull<u8>,
        len: usize,
    ) -> Option<Self> {
        let qp = BamQueuePair::new(qid, depth)?;
        let offset = doorbells.sq_tdbl_offset(qid) as usize;
        if offset + size_of::<u32>() > len {
            return None;
        }
        // SAFETY: `offset` is inside the caller's mapping, checked above.
        let sq_tail_doorbell = unsafe { bar0.add(offset) }.cast();
        Some(Self {
            doorbells,
            qp,
            sq_tail_doorbell,
        })
    }

    /// Write `sqe` into the next slot of `sq_ring` and ring the SQ doorbell.
    /// Returns the tail value rung.
    ///
    /// # Safety
    /// `sq_ring` must be a live DMA-visible queue of `qp.sq.depth()` entries.
    pub unsafe fn submit_sqe(
        &self,
        sq_ring: *mut NvmeRwSqe,
        sqe: NvmeRwSqe,
    ) -> Result<u16, BamError> {
        let sq = &self.qp.sq;
        let index = sq.try_claim().ok_or(BamError::QueueFull)?;
        // SAFETY: caller guarantees `sq_ring` covers `depth` entries.
        let dst = unsafe { sq_ring.add(sq.slot(index)) };
        // SAFETY: `dst` is within the caller-provided ring, and this
        // producer alone holds the claimed slot.
        unsafe {
            core::ptr::write_volatile(dst, sqe);
        }
        // The doorbell takes the slot the next submission will use, always
        // below the queue size; anything else disables the queue.
        let mut tail = 0;
        sq.publish(index, |count| {
            tail = sq.slot(count) as u16;
            // SAFETY: `new` placed the register inside the mapped BAR.
            unsafe {
                core::ptr::write_volatile(self.sq_tail_doorbell.as_ptr(), u32::from(tail));
            }
        });
        Ok(tail)
    }

    /// Retire completed CQ entries so new submits can reuse SQ slots.
    pub fn retire_completions(&self, n: u32) {
        self.qp.sq.retire(n);
    }
}

/// Errors from the BaM host path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BamError {
    /// The submission queue holds all it can; retire completions first.
    QueueFull,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::internal::device::nvme::NvmeDataPointer;

    #[test]
    fn doorbell_offsets_match_legacy_cap() {
        let d = NvmeDoorbellLayout::legacy();
        assert_eq!(d.sq_tdbl_offset(0), 0x1000);
        assert_eq!(d.cq_hdbl_offset(0), 0x1004);
        assert_eq!(d.sq_tdbl_offset(1), 0x1008);
    }

    /// Word-aligned stand-in for a mapped BAR0.
    struct FakeBar([u32; 0x800]);

    impl FakeBar {
        const LEN: usize = 0x2000;

        fn new() -> Self {
            Self([0; 0x800])
        }

        fn controller(&mut self, depth: u32, len: usize) -> Option<BamController> {
            let bar0 = NonNull::from(&mut self.0).cast();
            // SAFETY: `bar0` is `LEN` live, 4-aligned bytes; every test keeps
            // the bar alive past its controller.
            unsafe { BamController::new(0, depth, NvmeDoorbellLayout::legacy(), bar0, len) }
        }

        fn sq_tail(&self) -> u32 {
            let word = NvmeDoorbellLayout::legacy().sq_tdbl_offset(0) as usize / 4;
            // SAFETY: an in-bounds element, written through a raw pointer.
            unsafe { core::ptr::read_volatile(&self.0[word]) }
        }
    }

    fn read_sqe() -> NvmeRwSqe {
        NvmeRwSqe::read(1, 0, 0, 0, NvmeDataPointer::Prp { prp1: 0, prp2: 0 })
    }

    #[test]
    fn construction_requires_a_reachable_doorbell_and_a_valid_depth() {
        let mut bar = FakeBar::new();
        assert!(bar.controller(8, FakeBar::LEN).is_some());
        // SQ0's doorbell is the word at 0x1000.
        assert!(bar.controller(8, 0x1003).is_none());
        assert!(bar.controller(8, 0x1004).is_some());

        for (depth, valid) in [
            (1, false),
            (2, true),
            (3, false),
            (1 << 16, true),
            (1 << 17, false),
        ] {
            assert_eq!(
                BamQueuePair::new(0, depth).is_some(),
                valid,
                "depth {depth}"
            );
        }
    }

    /// A controller that looks at the doorbell only after a burst fetches
    /// from its head up to the tail, so a full queue must not wrap the tail
    /// onto the head.
    #[test]
    fn a_full_burst_is_visible_to_the_controller() {
        let mut bar = FakeBar::new();
        let ctl = bar.controller(4, FakeBar::LEN).unwrap();
        let mut ring = [read_sqe(); 4];
        let mut accepted = 0;
        // SAFETY: `ring` outlives the call and has the queue's slot count.
        while unsafe { ctl.submit_sqe(ring.as_mut_ptr(), read_sqe()) }.is_ok() {
            accepted += 1;
        }
        let (tail, mut head, mut fetched) = (bar.sq_tail(), 0, 0);
        while head != tail {
            head = (head + 1) % 4;
            fetched += 1;
        }
        assert_eq!((accepted, fetched), (3, 3));
    }

    /// The tail doorbell is a slot index, always below the queue size: the
    /// fifth submission to a depth-4 queue rings 1, not 5.
    #[test]
    fn doorbell_wraps_at_the_queue_depth() {
        let mut bar = FakeBar::new();
        let ctl = bar.controller(4, FakeBar::LEN).unwrap();
        let mut ring = [read_sqe(); 4];
        let mut rung = Vec::new();
        for _ in 0..6 {
            // SAFETY: `ring` outlives the call and has the queue's slot count.
            rung.push(unsafe { ctl.submit_sqe(ring.as_mut_ptr(), read_sqe()) }.unwrap());
            ctl.retire_completions(1);
        }
        assert_eq!(rung, [1, 2, 3, 0, 1, 2]);
        assert_eq!(bar.sq_tail(), 2);
    }

    #[test]
    fn a_full_queue_refuses_until_completions_retire() {
        let mut bar = FakeBar::new();
        let ctl = bar.controller(4, FakeBar::LEN).unwrap();
        let mut ring = [read_sqe(); 4];
        // SAFETY: `ring` outlives the call and has the queue's slot count.
        let mut submit = || unsafe { ctl.submit_sqe(ring.as_mut_ptr(), read_sqe()) };
        for _ in 0..3 {
            assert!(submit().is_ok());
        }
        assert_eq!(submit(), Err(BamError::QueueFull));
        ctl.retire_completions(2);
        assert!(submit().is_ok());
    }
}
