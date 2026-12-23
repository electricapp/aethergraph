//! K2.1 IBGDA — GPU-constructed mlx5 WQEs + doorbell record.
//!
//! Host publishes a doorbell record and BlueFlame/DBR mapping; GPU warps
//! (see `aether-stream` `kernels/ibgda`) write [`super::Mlx5RdmaReadWqe`]
//! into the QP ring at **64-byte basic-block** stride and publish them
//! through the doorbell record in claim order.

use super::Mlx5RdmaReadWqe;
use crate::internal::device::ring::SubmissionRing;
use core::sync::atomic::{AtomicU32, Ordering};

/// mlx5 WQE basic-block size (bytes). One RDMA READ WQE occupies one BB
/// (48-byte payload + 16-byte pad).
pub const MLX5_WQE_BB: usize = 64;

/// mlx5 doorbell record: two big-endian 32-bit words, receive counter then
/// send counter (`__be32 dbrec[2]`; the HCA reads `dbrec[1]` as
/// `htobe32(sq_cur_post & 0xffff)`).
#[repr(C, align(8))]
#[derive(Debug, Default)]
pub struct Mlx5DoorbellRecord {
    recv_db: AtomicU32,
    send_db: AtomicU32,
}

const _: () = assert!(core::mem::offset_of!(Mlx5DoorbellRecord, send_db) == 4);
const _: () = assert!(core::mem::size_of::<Mlx5DoorbellRecord>() == 8);

impl Mlx5DoorbellRecord {
    /// Publish `posted` — the count of WQEs the HCA may now fetch — as the
    /// send counter. [`SubmissionRing::publish`] orders this store after the
    /// WQE writes it covers.
    fn publish_send(&self, posted: u16) {
        self.send_db
            .store(u32::from(posted).to_be(), Ordering::Release);
    }

    /// Host-endian send counter (CPU oracle / tests).
    pub fn send_index(&self) -> u16 {
        u32::from_be(self.send_db.load(Ordering::Acquire)) as u16
    }

    /// The send word exactly as the HCA reads it.
    pub fn send_db_raw(&self) -> u32 {
        self.send_db.load(Ordering::Acquire)
    }

    /// Host-endian receive counter.
    pub fn recv_index(&self) -> u16 {
        u32::from_be(self.recv_db.load(Ordering::Acquire)) as u16
    }
}

/// Errors from the IBGDA host post path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IbgdaError {
    /// More than `depth` WQEs are outstanding; retire CQEs first.
    QueueFull,
    /// Not a length one data segment can carry
    /// ([`Mlx5RdmaReadWqe::valid_byte_count`]).
    BadLength(u32),
}

/// Host-side IBGDA queue view used as the CPU oracle for GPU producers.
///
/// Producers claim indices concurrently but publish in claim order: a
/// producer rings the doorbell only once every lower index is written, so
/// the HCA never fetches a slot that is still stale.
#[derive(Debug)]
pub struct IbgdaQueue {
    pub qpn: u32,
    /// Send-queue indices. The doorbell counter is free-running, so all
    /// `depth` WQEs may be outstanding.
    pub sq: SubmissionRing,
    pub dbr: Mlx5DoorbellRecord,
}

impl IbgdaQueue {
    /// Deepest send queue: a full batch must move the 16-bit doorbell
    /// counter, which 65536 would leave unchanged.
    pub const MAX_DEPTH: u32 = 1 << 15;

    pub fn new(qpn: u32, depth: u32) -> Option<Self> {
        if depth > Self::MAX_DEPTH || qpn > 0x00ff_ffff {
            return None;
        }
        Some(Self {
            qpn,
            sq: SubmissionRing::new(depth, depth)?,
            dbr: Mlx5DoorbellRecord::default(),
        })
    }

    /// CPU-path: build WQE, write into `ring` at 64-byte BB stride, then
    /// publish it through the doorbell record once every earlier claim is
    /// published. Returns the 16-bit WQE index.
    ///
    /// # Safety
    /// `ring` must be a byte buffer of at least `depth * MLX5_WQE_BB` bytes.
    pub unsafe fn post_rdma_read(
        &self,
        ring: *mut u8,
        local_address: u64,
        lkey: u32,
        byte_count: u32,
        remote_address: u64,
        rkey: u32,
    ) -> Result<u16, IbgdaError> {
        if !Mlx5RdmaReadWqe::valid_byte_count(byte_count) {
            return Err(IbgdaError::BadLength(byte_count));
        }
        let index = self.sq.try_claim().ok_or(IbgdaError::QueueFull)?;
        let wqe_index = index as u16;
        let wqe = Mlx5RdmaReadWqe::new(
            self.qpn,
            wqe_index,
            local_address,
            lkey,
            byte_count,
            remote_address,
            rkey,
        );
        // SAFETY: caller sized `ring` for `depth` 64-byte BBs.
        let dst = unsafe { ring.add(self.sq.slot(index) * MLX5_WQE_BB) }.cast();
        // SAFETY: `dst` is the start of a BB this producer alone holds; the
        // WQE is 48 bytes within it.
        unsafe {
            core::ptr::write_volatile(dst, wqe);
        }
        self.sq
            .publish(index, |count| self.dbr.publish_send(count as u16));
        Ok(wqe_index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_rejects_bad_depth_or_qpn() {
        assert!(IbgdaQueue::new(1, 0).is_none());
        assert!(IbgdaQueue::new(1, 3).is_none());
        assert!(IbgdaQueue::new(0x0100_0000, 16).is_none());
        assert!(IbgdaQueue::new(1, 1 << 16).is_none());
        assert!(IbgdaQueue::new(1, 1 << 15).is_some());
        assert!(IbgdaQueue::new(7, 16).is_some());
    }

    #[test]
    fn post_advances_doorbell_at_64b_stride() {
        let q = IbgdaQueue::new(0x42, 8).unwrap();
        let mut ring = vec![0u8; 8 * MLX5_WQE_BB];
        // SAFETY: `ring` is 8 work-queue BBs — the queue's depth — and outlives the call.
        let idx = unsafe { q.post_rdma_read(ring.as_mut_ptr(), 0x1000, 1, 64, 0x2000, 2) }.unwrap();
        assert_eq!(idx, 0);
        assert_eq!(q.dbr.send_index(), 1);
        // SAFETY: the post above initialized BB 0 as a valid WQE, and
        // `Mlx5RdmaReadWqe` is POD no larger than one BB.
        let wqe = unsafe { *(ring.as_ptr() as *const Mlx5RdmaReadWqe) };
        assert_eq!(wqe.qpn(), 0x42);
    }

    #[test]
    fn post_rejects_when_full_until_retire() {
        let q = IbgdaQueue::new(0x42, 4).unwrap();
        let mut ring = vec![0u8; 4 * MLX5_WQE_BB];
        for _ in 0..4 {
            // SAFETY: `ring` is 4 work-queue BBs — the queue's depth — and outlives the call.
            assert!(unsafe { q.post_rdma_read(ring.as_mut_ptr(), 0, 0, 8, 0, 0) }.is_ok());
        }
        assert_eq!(
            // SAFETY: as above.
            unsafe { q.post_rdma_read(ring.as_mut_ptr(), 0, 0, 8, 0, 0) },
            Err(IbgdaError::QueueFull)
        );
        q.sq.retire(2);
        // SAFETY: as above.
        assert!(unsafe { q.post_rdma_read(ring.as_mut_ptr(), 0, 0, 8, 0, 0) }.is_ok());
    }

    /// A length the data segment would read as something else is refused
    /// before it takes a slot.
    #[test]
    fn unencodable_lengths_take_no_slot() {
        let q = IbgdaQueue::new(0x42, 4).unwrap();
        let mut ring = vec![0u8; 4 * MLX5_WQE_BB];
        for len in [0, 1 << 31, u32::MAX] {
            assert_eq!(
                // SAFETY: `ring` is the queue's depth and outlives the call.
                unsafe { q.post_rdma_read(ring.as_mut_ptr(), 0, 0, len, 0, 0) },
                Err(IbgdaError::BadLength(len))
            );
        }
        assert_eq!(q.sq.in_flight(), 0);
    }

    /// The HCA reads `dbrec[1]` as a big-endian 32-bit counter.
    #[test]
    fn doorbell_record_is_two_big_endian_words() {
        let dbr = Mlx5DoorbellRecord::default();
        dbr.publish_send(0x1234);
        assert_eq!(dbr.send_db_raw(), 0x1234u32.to_be());
        assert_eq!(dbr.send_index(), 0x1234);
        assert_eq!(dbr.recv_index(), 0);
        // SAFETY: the record is 8 bytes of two u32 words.
        let words: [u32; 2] = unsafe { core::mem::transmute_copy(&dbr) };
        assert_eq!(words[1], 0x1234u32.to_be());
        assert_eq!(words[0], 0);
    }

    /// Concurrent producers: however their writes interleave, the doorbell
    /// ends at the total posted and never runs ahead of a written slot.
    #[test]
    fn concurrent_producers_publish_contiguously() {
        const THREADS: usize = 4;
        const PER: usize = 16;
        let q = IbgdaQueue::new(0x42, 128).unwrap();
        let ring = std::sync::Mutex::new(vec![0u8; 128 * MLX5_WQE_BB]);
        let base = ring.lock().unwrap().as_mut_ptr() as usize;
        std::thread::scope(|s| {
            for t in 0..THREADS {
                let q = &q;
                s.spawn(move || {
                    for k in 0..PER {
                        let tag = (t * PER + k) as u64 + 1;
                        // SAFETY: the ring holds `depth` BBs and outlives the scope;
                        // producers write disjoint claimed slots.
                        unsafe { q.post_rdma_read(base as *mut u8, tag, 1, 8, tag, 2) }.unwrap();
                        // Whatever is published is fully written.
                        let published = q.dbr.send_index() as usize;
                        for slot in 0..published {
                            // SAFETY: published slots are written and no longer mutated.
                            let w =
                                unsafe { *((base + slot * MLX5_WQE_BB) as *const Mlx5RdmaReadWqe) };
                            assert_eq!(w.wqe_index() as usize, slot);
                            assert_ne!(u64::from_be_bytes(w.local_address), 0);
                        }
                    }
                });
            }
        });
        assert_eq!(q.dbr.send_index() as usize, THREADS * PER);
        assert_eq!(q.sq.published() as usize, THREADS * PER);
    }
}
