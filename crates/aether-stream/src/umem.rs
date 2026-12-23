//! UMEM frame pool — wraps `SharedMemoryRing` as the AF_XDP frame allocator.
//!
//! Each UMEM frame corresponds to one ring buffer slot. The Treiber stack
//! free list provides lock-free frame acquire/release for the ingestion loop.
//!
//! A frame is owned by exactly one party at a time: the free list, a
//! [`Frame`] lease in userspace, or the kernel. [`Umem::lend`] turns a lease
//! into a descriptor address and [`Umem::claim`] turns one back.

use aether_mem::hooks::MlockHook;
use aether_mem::{MemoryHook, SharedMemoryRing};
use std::num::NonZeroUsize;
use std::sync::Arc;

/// Bytes per UMEM frame: the chunk size registered with the kernel and the
/// stride frames are laid out at.
pub const FRAME_SIZE: usize = 4096;

const FRAME_STRIDE: NonZeroUsize = NonZeroUsize::new(FRAME_SIZE).unwrap();
const FRAME_SHIFT: u32 = FRAME_SIZE.trailing_zeros();
const _: () = assert!(FRAME_SIZE.is_power_of_two());

/// Exclusive lease of one UMEM frame.
///
/// Not `Copy`: giving the frame back ([`Umem::release`]) or to the kernel
/// ([`Umem::lend`]) consumes it.
#[must_use = "a frame returns to the pool only through `Umem::release` or `Umem::lend`"]
#[derive(Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct Frame(usize);

/// AF_XDP UMEM frame pool backed by `SharedMemoryRing`: [`FRAME_SIZE`]-byte
/// frames, page-aligned at the base and mlock'd to prevent swapping.
pub struct Umem {
    ring: SharedMemoryRing,
}

impl Umem {
    /// Create a new UMEM pool.
    ///
    /// # Arguments
    /// * `frame_count` - Number of frames (must be power of two)
    /// * `extra_hooks` - Additional hooks (e.g. RdmaRegHook for RDMA one-sided reads)
    pub fn new(frame_count: usize, extra_hooks: Vec<Box<dyn MemoryHook>>) -> Option<Self> {
        let mut hooks: Vec<Box<dyn MemoryHook>> = vec![Box::new(MlockHook::new())];
        hooks.extend(extra_hooks);

        // The stride is explicit: page rounding would spread frames out on
        // kernels whose pages are larger than a chunk.
        let (ring, hook_failures) = SharedMemoryRing::new_with_slot_align(
            frame_count,
            FRAME_SIZE,
            Some(FRAME_STRIDE),
            hooks,
        )
        .ok()?;
        for failure in &hook_failures {
            tracing::warn!(error = %failure, "UMEM memory hook failed");
        }
        Some(Self { ring })
    }

    /// Base address of the UMEM region (for `XDP_UMEM_REG`).
    #[inline]
    pub fn base_addr(&self) -> u64 {
        self.ring.base_addr() as u64
    }

    /// Bytes the frames cover (for `XDP_UMEM_REG`).
    #[inline]
    pub fn total_size(&self) -> usize {
        self.ring.addressable_size()
    }

    /// Number of frames.
    #[inline]
    pub fn frame_count(&self) -> usize {
        self.ring.slot_count()
    }

    /// Lease a free frame. Returns `None` if the pool is exhausted.
    #[inline]
    pub fn acquire(&self) -> Option<Frame> {
        self.ring.acquire_index().map(Frame)
    }

    /// Lease up to `max` free frames with one free-list CAS, appending them
    /// to `out`.
    #[inline]
    pub fn acquire_batch(&self, max: usize, out: &mut Vec<Frame>) {
        // `Frame` and `usize` share a layout, so both collects reuse `out`'s
        // allocation.
        let mut indices: Vec<usize> = std::mem::take(out).into_iter().map(|f| f.0).collect();
        self.ring.acquire_indices(max, &mut indices);
        *out = indices.into_iter().map(Frame).collect();
    }

    /// Return a frame to the pool.
    #[inline]
    pub fn release(&self, frame: Frame) {
        self.ring.release_index(frame.0);
    }

    /// Return a batch of frames with one free-list CAS, leaving `frames`
    /// empty with its capacity. Whole bursts come back at once, and a CAS
    /// per frame on the shared head is cross-core contention at packet rate.
    #[inline]
    pub fn release_all(&self, frames: &mut Vec<Frame>) {
        // SAFETY: `Frame` is a transparent wrapper over `usize`, so the
        // slice has the same layout; the borrow ends before `clear`.
        let indices =
            unsafe { std::slice::from_raw_parts(frames.as_ptr().cast::<usize>(), frames.len()) };
        self.ring.release_indices(indices);
        frames.clear();
    }

    /// Give a frame to the kernel, as the address its descriptor carries.
    /// The kernel hands it back through a ring; see [`Self::claim`].
    #[inline]
    pub fn lend(&self, frame: Frame) -> u64 {
        (frame.0 as u64) << FRAME_SHIFT
    }

    /// Take back the frame holding `[addr, addr + len)` from a kernel
    /// descriptor, with the data's offset inside it. `None` when the range
    /// is not inside one frame of this pool.
    #[inline]
    pub fn claim(&self, addr: u64, len: u32) -> Option<(Frame, usize)> {
        let index = usize::try_from(addr >> FRAME_SHIFT).ok()?;
        let offset = addr as usize & (FRAME_SIZE - 1);
        let inside = index < self.frame_count() && offset + len as usize <= FRAME_SIZE;
        inside.then_some((Frame(index), offset))
    }

    /// `len` bytes at `offset` in a leased frame.
    ///
    /// # Panics
    /// Panics if the range runs past the frame.
    #[inline]
    pub fn bytes(&self, frame: &Frame, offset: usize, len: usize) -> &[u8] {
        assert!(offset <= FRAME_SIZE && len <= FRAME_SIZE - offset);
        let start = self.ring.slot_ptr_for_ffi(frame.0).wrapping_add(offset);
        // SAFETY: the frame is one initialized FRAME_SIZE slot of the ring,
        // which `&self` keeps alive, and the lease means neither the kernel
        // nor another holder writes it.
        unsafe { std::slice::from_raw_parts(start, len) }
    }

    /// Access the underlying ring (for advanced usage).
    pub fn ring(&self) -> &SharedMemoryRing {
        &self.ring
    }
}

/// One received burst: leased frames and where the packet sits in each.
///
/// Dropping the batch returns every frame to the pool, so a consumer that
/// stops early leaks nothing.
pub struct FrameBatch {
    umem: Arc<Umem>,
    frames: Vec<Frame>,
    /// `(offset, len)` per frame; both fit, a frame being 4 KiB.
    spans: Vec<(u16, u16)>,
}

const _: () = assert!(FRAME_SIZE <= u16::MAX as usize);

impl FrameBatch {
    pub(crate) fn with_capacity(umem: Arc<Umem>, packets: usize) -> Self {
        Self {
            umem,
            frames: Vec::with_capacity(packets),
            spans: Vec::with_capacity(packets),
        }
    }

    /// Claim the packet a kernel descriptor names. A descriptor outside the
    /// pool is logged and skipped: whatever it names is not ours to return.
    pub(crate) fn push(&mut self, addr: u64, len: u32) {
        match self.umem.claim(addr, len) {
            Some((frame, offset)) => {
                self.frames.push(frame);
                self.spans.push((offset as u16, len as u16));
            }
            None => tracing::warn!(addr, len, "RX descriptor outside the UMEM; dropping it"),
        }
    }

    /// Packets in the batch.
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    /// Whether the batch holds no packets.
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Each packet's bytes, in arrival order.
    pub fn packets(&self) -> impl Iterator<Item = &[u8]> {
        self.frames
            .iter()
            .zip(&self.spans)
            .map(|(frame, &(offset, len))| self.umem.bytes(frame, offset.into(), len.into()))
    }
}

impl std::fmt::Debug for FrameBatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FrameBatch")
            .field("packets", &self.len())
            .finish_non_exhaustive()
    }
}

impl Drop for FrameBatch {
    fn drop(&mut self) {
        self.umem.release_all(&mut self.frames);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool() -> Umem {
        Umem::new(8, vec![]).expect("UMEM alloc")
    }

    #[test]
    fn frames_sit_at_the_registered_chunk_stride() {
        let umem = pool();
        assert_eq!(umem.ring().slot_size(), FRAME_SIZE);
        assert_eq!(umem.total_size(), 8 * FRAME_SIZE);
    }

    #[test]
    fn lent_frames_come_back_as_the_same_frame() {
        let umem = pool();
        let frame = umem.acquire().unwrap();
        let index = frame.0;
        let addr = umem.lend(frame);
        assert_eq!(addr, (index * FRAME_SIZE) as u64);
        // The kernel places data past the headroom.
        let (back, offset) = umem.claim(addr + 256, 1500).unwrap();
        assert_eq!((back.0, offset), (index, 256));
        umem.release(back);
    }

    #[test]
    fn claim_refuses_ranges_outside_one_frame() {
        let umem = pool();
        let end = umem.total_size() as u64;
        assert!(umem.claim(end, 0).is_none());
        assert!(umem.claim(u64::MAX, 1).is_none());
        assert!(umem.claim(end - 1, 2).is_none());
        // Inside the pool, but running into the next frame.
        assert!(umem.claim(4000, 200).is_none());
        assert!(umem.claim(0, u32::MAX).is_none());
    }

    #[test]
    fn a_released_batch_is_leasable_again() {
        let umem = pool();
        let mut frames = Vec::new();
        for _ in 0..2 {
            umem.acquire_batch(100, &mut frames);
            assert_eq!(frames.len(), 8);
            umem.release_all(&mut frames);
            assert!(frames.is_empty());
        }
    }

    /// A consumer that drops a batch half-read must not shrink the pool.
    #[test]
    fn dropping_a_batch_returns_its_frames() {
        let umem = Arc::new(pool());
        for _ in 0..3 {
            let mut batch = FrameBatch::with_capacity(Arc::clone(&umem), 8);
            while let Some(frame) = umem.acquire() {
                let addr = umem.lend(frame);
                batch.push(addr + 16, 64);
            }
            // Outside the pool: skipped, not leased.
            batch.push(umem.total_size() as u64, 64);
            assert_eq!(batch.len(), 8);
            assert!(batch.packets().all(|p| p.len() == 64));
        }
        assert!(umem.acquire().map(|f| umem.release(f)).is_some());
    }
}
