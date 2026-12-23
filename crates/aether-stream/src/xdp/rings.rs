//! SPSC ring wrappers for AF_XDP FILL/RX/TX/COMPLETION rings.
//!
//! These are *not* Treiber stacks — they are kernel-mmap'd single-producer
//! single-consumer rings with shared `AtomicU32` producer/consumer pointers
//! and a power-of-two mask for wraparound.
//!
//! Userspace is exactly one side of each ring, and the type says which:
//! [`ProducerRing`] for FILL/TX, [`ConsumerRing`] for RX/COMPLETION.
//!
//! Each side keeps a private mirror of its own index plus a cached view of
//! the peer's (the libbpf `cached_prod`/`cached_cons` pattern): batch
//! operations then touch the shared, kernel-visible atomics once per batch
//! — one acquire refresh when the cached view cannot cover the batch and one
//! release publish — instead of re-loading them per descriptor.

use std::sync::atomic::{AtomicU32, Ordering};

/// Offsets within a single ring's mmap'd region (from `XDP_MMAP_OFFSETS`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct XdpRingOffset {
    pub producer: u64,
    pub consumer: u64,
    pub desc: u64,
    pub flags: u64,
}

/// Offsets for all four rings, returned by `getsockopt(XDP_MMAP_OFFSETS)`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct XdpMmapOffsets {
    pub rx: XdpRingOffset,
    pub tx: XdpRingOffset,
    pub fr: XdpRingOffset, // fill ring
    pub cr: XdpRingOffset, // completion ring
}

/// RX/TX descriptor (index into UMEM + length).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RxTxDesc {
    /// Offset into the UMEM area.
    pub addr: u64,
    /// Length of the frame data.
    pub len: u32,
    /// Options (reserved, set to 0).
    pub options: u32,
}

const _: () = assert!(size_of::<RxTxDesc>() == 16);

/// FILL/COMPLETION descriptor (just a UMEM offset).
pub type UmemDesc = u64;

/// Where one ring's shared words and descriptors sit in its mapping.
struct RingMap<T> {
    producer: *const AtomicU32,
    consumer: *const AtomicU32,
    flags: *const AtomicU32,
    descs: *mut T,
    /// Ring size minus one; the size is a power of two.
    mask: u32,
}

impl<T: Copy> RingMap<T> {
    /// # Safety
    /// See [`ProducerRing::from_mmap`].
    unsafe fn new(base: *mut u8, offsets: &XdpRingOffset, ring_size: u32) -> Self {
        debug_assert!(ring_size.is_power_of_two());
        // SAFETY: the caller vouches for the mapping and its offsets.
        let at = |offset: u64| unsafe { base.add(offset as usize) };
        Self {
            producer: at(offsets.producer).cast(),
            consumer: at(offsets.consumer).cast(),
            flags: at(offsets.flags).cast(),
            descs: at(offsets.desc).cast(),
            mask: ring_size - 1,
        }
    }

    fn producer(&self) -> &AtomicU32 {
        // SAFETY: points into the ring's mapping, valid for its lifetime.
        unsafe { &*self.producer }
    }

    fn consumer(&self) -> &AtomicU32 {
        // SAFETY: as above.
        unsafe { &*self.consumer }
    }

    fn flags(&self) -> &AtomicU32 {
        // SAFETY: as above.
        unsafe { &*self.flags }
    }

    /// The descriptor `index` lands on; always inside the ring.
    fn desc(&self, index: u32) -> *mut T {
        // SAFETY: the masked index is below the ring size.
        unsafe { self.descs.add((index & self.mask) as usize) }
    }
}

/// The side of a FILL or TX ring userspace writes.
pub struct ProducerRing<T: Copy> {
    map: RingMap<T>,
    /// Next index to write; mirrors the shared producer index.
    next: u32,
    /// The kernel's consumer index as last read.
    consumed: u32,
}

// SAFETY: the pointers target a kernel-shared mapping valid for the struct's
// lifetime, wherever it moves, and the shared indices are atomics. It is not
// `Sync`, so the receiving thread is the only one on this side of the ring.
unsafe impl<T: Copy + Send> Send for ProducerRing<T> {}

impl<T: Copy> ProducerRing<T> {
    /// Wrap a mapped ring.
    ///
    /// # Safety
    /// `base` must map this ring, with `offsets` from
    /// `getsockopt(XDP_MMAP_OFFSETS)` and `ring_size` (a power of two)
    /// entries, for as long as the value lives. Userspace must be the only
    /// producer, through this value alone.
    pub unsafe fn from_mmap(base: *mut u8, offsets: &XdpRingOffset, ring_size: u32) -> Self {
        // SAFETY: forwarded contract.
        let map = unsafe { RingMap::new(base, offsets, ring_size) };
        let next = map.producer().load(Ordering::Acquire);
        let consumed = map.consumer().load(Ordering::Acquire);
        Self {
            map,
            next,
            consumed,
        }
    }

    /// Entries that can be written now, up to `want`. The kernel's index is
    /// re-read only when the cached view falls short.
    #[inline]
    pub fn room(&mut self, want: u32) -> u32 {
        let size = self.map.mask + 1;
        if size - self.next.wrapping_sub(self.consumed) < want {
            self.consumed = self.map.consumer().load(Ordering::Acquire);
        }
        (size - self.next.wrapping_sub(self.consumed)).min(want)
    }

    /// Entries that can be written now.
    pub fn free_slots(&mut self) -> u32 {
        self.room(u32::MAX)
    }

    /// Write entries until `entries` ends or the ring is full, then publish
    /// them with one release store. Returns how many were taken.
    ///
    /// # Safety
    /// Every entry must name UMEM the caller has given up to the kernel.
    #[inline]
    pub unsafe fn produce(&mut self, entries: impl ExactSizeIterator<Item = T>) -> u32 {
        let free = self.room(u32::try_from(entries.len()).unwrap_or(u32::MAX));
        let mut written = 0;
        for entry in entries.take(free as usize) {
            // SAFETY: `written < free`, so the kernel has consumed this slot
            // and will not read it until the store below.
            unsafe { self.map.desc(self.next.wrapping_add(written)).write(entry) };
            written += 1;
        }
        if written > 0 {
            self.next = self.next.wrapping_add(written);
            self.map.producer().store(self.next, Ordering::Release);
        }
        written
    }

    /// Whether the kernel needs a syscall to resume this ring.
    ///
    /// A driver that has caught up stops polling and raises
    /// `XDP_RING_NEED_WAKEUP`; `recvfrom` (FILL) or `sendto` (TX) on the
    /// socket resumes it.
    #[inline]
    pub fn needs_wakeup(&self) -> bool {
        self.map.flags().load(Ordering::Acquire) & super::constants::XDP_RING_NEED_WAKEUP != 0
    }
}

/// The side of an RX or COMPLETION ring userspace reads.
pub struct ConsumerRing<T: Copy> {
    map: RingMap<T>,
    /// Next index to read; mirrors the shared consumer index.
    next: u32,
    /// The kernel's producer index as last read.
    produced: u32,
}

// SAFETY: see `ProducerRing`.
unsafe impl<T: Copy + Send> Send for ConsumerRing<T> {}

impl<T: Copy> ConsumerRing<T> {
    /// Wrap a mapped ring.
    ///
    /// # Safety
    /// As [`ProducerRing::from_mmap`], with userspace the only consumer.
    pub unsafe fn from_mmap(base: *mut u8, offsets: &XdpRingOffset, ring_size: u32) -> Self {
        // SAFETY: forwarded contract.
        let map = unsafe { RingMap::new(base, offsets, ring_size) };
        let next = map.consumer().load(Ordering::Acquire);
        let produced = map.producer().load(Ordering::Acquire);
        Self {
            map,
            next,
            produced,
        }
    }

    /// Entries that can be read now, up to `want`. The kernel's index is
    /// re-read only when the cached view falls short, so a batch costs at
    /// most one acquire load.
    #[inline]
    pub fn ready(&mut self, want: u32) -> u32 {
        if self.produced.wrapping_sub(self.next) < want {
            self.produced = self.map.producer().load(Ordering::Acquire);
        }
        self.produced.wrapping_sub(self.next).min(want)
    }

    /// Entries that can be read now.
    pub fn available(&mut self) -> u32 {
        self.ready(u32::MAX)
    }

    /// Hand up to `max` entries to `each`, then return their slots to the
    /// kernel with one release store. Returns how many were read.
    #[inline]
    pub fn consume(&mut self, max: u32, mut each: impl FnMut(T)) -> u32 {
        let count = self.ready(max);
        for i in 0..count {
            // SAFETY: `i < available`, so the kernel has published this
            // entry and will not reuse it until the store below.
            each(unsafe { self.map.desc(self.next.wrapping_add(i)).read() });
        }
        if count > 0 {
            self.next = self.next.wrapping_add(count);
            self.map.consumer().store(self.next, Ordering::Release);
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: u32 = 4;
    const OFFSETS: XdpRingOffset = XdpRingOffset {
        producer: 0,
        consumer: 4,
        flags: 8,
        desc: 16,
    };

    /// Both sides of one ring over ordinary memory, indices about to wrap.
    fn pair(memory: &mut [u64; 8]) -> (ProducerRing<u64>, ConsumerRing<u64>) {
        let start = u32::MAX - 1;
        memory[0] = u64::from(start) | (u64::from(start) << 32);
        let base = memory.as_mut_ptr().cast::<u8>();
        // SAFETY: 16 bytes of indices and flags, then SIZE descriptors, all
        // inside `memory`, which outlives both rings.
        let producer = unsafe { ProducerRing::from_mmap(base, &OFFSETS, SIZE) };
        // SAFETY: as above.
        let consumer = unsafe { ConsumerRing::from_mmap(base, &OFFSETS, SIZE) };
        (producer, consumer)
    }

    fn drain(ring: &mut ConsumerRing<u64>, max: u32) -> Vec<u64> {
        let mut got = Vec::new();
        ring.consume(max, |v| got.push(v));
        got
    }

    fn send(ring: &mut ProducerRing<u64>, entries: impl ExactSizeIterator<Item = u64>) -> u32 {
        // SAFETY: plain numbers; no kernel reads this ring.
        unsafe { ring.produce(entries) }
    }

    #[test]
    fn entries_cross_the_index_wrap_in_order() {
        let mut memory = [0u64; 8];
        let (mut tx, mut rx) = pair(&mut memory);
        for round in 0..5u64 {
            let sent = [round * 10, round * 10 + 1, round * 10 + 2];
            assert_eq!(send(&mut tx, sent.into_iter()), 3);
            assert_eq!(drain(&mut rx, u32::MAX), sent);
        }
    }

    #[test]
    fn a_full_ring_takes_only_what_fits() {
        let mut memory = [0u64; 8];
        let (mut tx, mut rx) = pair(&mut memory);
        let ten = || (0..10u32).map(u64::from);
        assert_eq!(send(&mut tx, ten()), SIZE);
        assert_eq!(tx.free_slots(), 0);
        assert_eq!(send(&mut tx, ten()), 0);
        assert_eq!(drain(&mut rx, 1), [0]);
        assert_eq!(tx.free_slots(), 1);
        assert_eq!(send(&mut tx, [99].into_iter()), 1);
        assert_eq!(drain(&mut rx, u32::MAX), [1, 2, 3, 99]);
        assert_eq!(rx.available(), 0);
    }

    /// An entry pulled from the iterator but not published would leak the
    /// frame behind it.
    #[test]
    fn produce_never_takes_an_entry_it_cannot_publish() {
        let mut memory = [0u64; 8];
        let (mut tx, _rx) = pair(&mut memory);
        let mut pulled = 0;
        let published = send(&mut tx, [7; 10].into_iter().inspect(|_| pulled += 1));
        assert_eq!(published, pulled);
    }

    /// A cached view that covers part of a batch must not cut the batch
    /// short when the peer has moved on.
    #[test]
    fn a_batch_is_not_limited_by_a_stale_view() {
        let mut memory = [0u64; 8];
        let (mut tx, mut rx) = pair(&mut memory);
        send(&mut tx, [1, 2, 3].into_iter());
        assert_eq!(drain(&mut rx, 1), [1]);
        send(&mut tx, [4].into_iter());
        assert_eq!(drain(&mut rx, 3), [2, 3, 4]);
        assert_eq!(send(&mut tx, [5, 6, 7, 8].into_iter()), 4);
    }
}
