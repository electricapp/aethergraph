//! Lock-free slab allocator with pre-allocated, aligned slots.
//!
//! # Architecture
//! Pre-allocates a contiguous memory region divided into fixed-size slots.
//! Slots are assigned from a lock-free free list (ABA-tagged Treiber stack).
//! A slot is only reused after the completion callback releases it, so
//! out-of-order completion is safe.
//!
//! # Safety
//! - Backpressure prevents data races (slot reuse only after completion)
//! - Static lifetime — allocated at startup, freed at shutdown
//! - `slot_count` must be a power of two
//! - `slot_size` is a multiple of the ring's slot alignment (the page size
//!   by default, which the UMEM/DMA callers use)
//!
//! # Extensibility
//! Post-allocation hooks ([`MemoryHook`]) allow callers to register memory
//! with external systems (e.g. CUDA host pinning, mlock) without coupling
//! the allocator to any specific domain.

use crate::mapping::{Mapping, runtime_page_size};
use std::num::NonZeroUsize;
// The free-list atomics are aliased to loom's under `--cfg loom` so the
// `loom_lockfree` test model-checks the real `FreeList` code rather than a copy.
// Off by default; production builds use the std atomics.
#[cfg(loom)]
use loom::sync::atomic::{AtomicU32, AtomicU64, Ordering};
#[cfg(not(loom))]
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Hook called after allocation and before deallocation.
///
/// Allows callers to register memory with external systems (CUDA pinning,
/// mlock, etc.) without the ring buffer knowing about those systems.
///
/// Hooks run only at startup/shutdown — never in the hot path.
pub trait MemoryHook: Send + Sync {
    /// Apply this hook to a new region.
    ///
    /// Return `Ok(())` if registration succeeded, `Err` to indicate failure.
    /// A failed hook does not abort allocation; the region is still
    /// returned, along with the errors for the caller to react to.
    fn on_alloc(&self, ptr: *mut u8, size: usize) -> Result<(), HookError>;

    /// Undo a successful [`Self::on_alloc`], given the same range. Called
    /// exactly once per success and never after a failure, in reverse order
    /// of the successes.
    fn on_dealloc(&self, ptr: *mut u8, size: usize);

    /// Which byte range this hook covers, and so when it runs.
    fn span(&self) -> HookSpan {
        HookSpan::Slots
    }
}

/// Lets a caller keep a handle to a hook it installs, e.g. to read the keys
/// an RDMA registration produced.
impl<T: MemoryHook + ?Sized> MemoryHook for std::sync::Arc<T> {
    fn on_alloc(&self, ptr: *mut u8, size: usize) -> Result<(), HookError> {
        (**self).on_alloc(ptr, size)
    }

    fn on_dealloc(&self, ptr: *mut u8, size: usize) {
        (**self).on_dealloc(ptr, size);
    }

    fn span(&self) -> HookSpan {
        (**self).span()
    }
}

/// The range a [`MemoryHook`] is handed, which also fixes its phase: every
/// `Mapping` hook runs before any `Slots` hook. Within a phase, hooks run in
/// the order given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HookSpan {
    /// `[base, base + addressable_size)`: registration (pinning, MRs), over
    /// populated pages at their final address.
    Slots,
    /// `[base, base + total_size)`: placement policy, over whole pages none
    /// of which is faulted in yet. May be undone and applied to a second
    /// mapping if the first cannot be populated.
    Mapping,
}

/// Error reported by a [`MemoryHook::on_alloc`] implementation.
#[derive(Debug)]
pub struct HookError {
    /// Human-readable description.
    pub message: String,
    /// OS error code, if applicable.
    pub code: Option<i32>,
}

impl HookError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code: None,
        }
    }

    pub fn with_code(message: impl Into<String>, code: i32) -> Self {
        Self {
            message: message.into(),
            code: Some(code),
        }
    }
}

impl std::fmt::Display for HookError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(code) = self.code {
            write!(f, "{} (code {})", self.message, code)
        } else {
            f.write_str(&self.message)
        }
    }
}

impl std::error::Error for HookError {}

/// Errors returned by [`SharedMemoryRing::new`].
#[derive(Debug)]
pub enum RingBuilderError {
    InvalidSlotCount(&'static str),
    InvalidSlotSize(&'static str),
    InvalidSlotAlign(&'static str),
    SizeOverflow,
    AllocationFailed,
}

impl std::fmt::Display for RingBuilderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidSlotCount(msg)
            | Self::InvalidSlotSize(msg)
            | Self::InvalidSlotAlign(msg) => f.write_str(msg),
            Self::SizeOverflow => f.write_str("slot_count * aligned_slot_size overflows usize"),
            Self::AllocationFailed => f.write_str("page allocation failed"),
        }
    }
}

impl std::error::Error for RingBuilderError {}

/// Isolates a hot, frequently-CAS'd atomic on its own cache line so it does
/// not share one with the cold read-only ring fields (`slot_size`,
/// `slot_count`, `hooks`, `next_free`). Without this, every successful free-list
/// CAS would invalidate those fields in other cores' caches (false sharing).
///
/// 128 bytes on x86_64 (the adjacent-line prefetcher pulls cache lines in
/// pairs) and aarch64 (Apple Silicon has 128-byte destructive-interference
/// granules); 64 bytes elsewhere. Matches the crossbeam-utils convention.
#[cfg_attr(any(target_arch = "x86_64", target_arch = "aarch64"), repr(align(128)))]
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    repr(align(64))
)]
struct CachePadded<T>(T);

impl<T> std::ops::Deref for CachePadded<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
}

/// Sentinel for free list end.
const FREE_LIST_EMPTY: u32 = u32::MAX;

/// Sentinel stored in `next[i]` while slot `i` is leased. `release` requires
/// it, so releasing an index that is not currently held (a double release, or
/// an index that never came from `acquire`) panics instead of corrupting the
/// Treiber stack. Excluded from valid slot indices by the constructors.
const FREE_LIST_LEASED: u32 = u32::MAX - 1;

/// Exponential backoff for contended CAS loops on the free-list head.
///
/// Each `spin()` issues a burst of `spin_loop()` hints, doubling the burst
/// length on every call up to [`Backoff::MAX_SHIFT`]. Brief contention costs a
/// single hint; sustained contention backs off geometrically so contending
/// cores stop hammering the same line.
struct Backoff {
    shift: u32,
}

impl Backoff {
    /// Caps the burst at `1 << MAX_SHIFT` spin hints.
    const MAX_SHIFT: u32 = 6;

    #[inline]
    const fn new() -> Self {
        Self { shift: 0 }
    }

    #[inline]
    fn spin(&mut self) {
        for _ in 0..(1u32 << self.shift) {
            std::hint::spin_loop();
        }
        if self.shift < Self::MAX_SHIFT {
            self.shift += 1;
        }
    }
}

/// Free-list head layout: low 32 bits hold the slot index, high 32 bits hold
/// an ABA tag. The tag is incremented (with `wrapping_add`) on each successful
/// `acquire_index` / `release_index` CAS, so a thread that sleeps through a
/// full pop-push cycle of the same slot sees a different head value and its
/// CAS fails. The tag never advances on a failed CAS — the new state is only
/// committed atomically on success.
///
/// ABA window: the tag is u32, so the protocol survives up to 2^32 successful
/// free-list mutations between a stalled thread's `load` and its retry. At
/// 350M ops/sec that bound is ~12 seconds; at typical allocator rates it is
/// hours. The tag, together with the lease discipline (each index has exactly
/// one holder between `acquire` and `release`, enforced by the
/// `FREE_LIST_LEASED` sentinel), is the only protection: a thread stalled
/// through 2^32 mutations (e.g. parked under a debugger while other cores
/// allocate at full rate) can still CAS on a recycled tag value.
#[inline]
const fn pack_free_head(index: u32, tag: u32) -> u64 {
    ((tag as u64) << 32) | (index as u64)
}

#[inline]
const fn unpack_free_head(value: u64) -> (u32, u32) {
    (value as u32, (value >> 32) as u32)
}

/// Lock-free index allocator: an ABA-tagged Treiber stack of free slot indices.
///
/// This is the single source of truth for the free-list protocol —
/// [`SharedMemoryRing`] holds one and delegates slot acquisition to it. Keeping
/// it as a standalone type (with no pointer/mmap state) is what lets the
/// `loom_lockfree` test model-check the *real* [`acquire`](FreeList::acquire) /
/// [`release`](FreeList::release) under `--cfg loom` instead of a copy.
pub struct FreeList {
    /// Free-list head with ABA tag, isolated on its own cache line.
    head: CachePadded<AtomicU64>,
    /// `next[i]` is the next free index after `i`, `FREE_LIST_EMPTY`, or
    /// `FREE_LIST_LEASED`. One entry per slot.
    next: Box<[AtomicU32]>,
}

impl FreeList {
    /// Build a free list over `slot_count` slots, all initially free and
    /// chained `0 -> 1 -> ... -> slot_count-1 -> empty`.
    ///
    /// # Panics
    /// Panics if `slot_count` is zero (the list would mis-initialize) or large
    /// enough that a slot index or `i + 1` chain link would collide with the
    /// `FREE_LIST_LEASED` / `FREE_LIST_EMPTY` sentinels when truncated to u32.
    pub fn new(slot_count: usize) -> Self {
        assert!(slot_count >= 1, "slot_count must be >= 1");
        assert!(
            slot_count <= FREE_LIST_LEASED as usize,
            "slot_count {slot_count} collides with the free-list sentinels"
        );
        let mut next: Vec<AtomicU32> = Vec::with_capacity(slot_count);
        for i in 0..slot_count {
            let n = if i + 1 < slot_count {
                (i + 1) as u32
            } else {
                FREE_LIST_EMPTY
            };
            next.push(AtomicU32::new(n));
        }
        Self {
            head: CachePadded(AtomicU64::new(pack_free_head(0, 0))),
            next: next.into_boxed_slice(),
        }
    }

    /// Acquire a free slot index, or `None` if the list is exhausted.
    #[inline]
    pub fn acquire(&self) -> Option<usize> {
        let mut backoff = Backoff::new();
        loop {
            let state = self.head.load(Ordering::Acquire);
            let (head, tag) = unpack_free_head(state);
            if head == FREE_LIST_EMPTY {
                return None;
            }

            let next_cell = &self.next[head as usize];
            let next = next_cell.load(Ordering::Relaxed);
            let new_state = pack_free_head(next, tag.wrapping_add(1));

            // Success only observes the freed slot's `next` (already read above
            // under the prior `release`'s Release); it publishes nothing, so
            // Acquire suffices.
            if self
                .head
                .compare_exchange_weak(state, new_state, Ordering::Acquire, Ordering::Acquire)
                .is_ok()
            {
                // Mark the slot leased so `release` can reject an index that
                // is not currently held. Relaxed: only this lease's `release`
                // reads it back, ordered by program order or by whatever
                // synchronization hands the lease to another thread.
                next_cell.store(FREE_LIST_LEASED, Ordering::Relaxed);
                return Some(head as usize);
            }
            backoff.spin();
        }
    }

    /// Lease up to `n` slots with one head CAS, appending them to `out`.
    /// Returns how many were leased: fewer than `n` only once the list ran
    /// out.
    pub fn acquire_many(&self, n: usize, out: &mut Vec<usize>) -> usize {
        let start = out.len();
        let mut backoff = Backoff::new();
        loop {
            let state = self.head.load(Ordering::Acquire);
            let (mut index, tag) = unpack_free_head(state);
            // Both sentinels are out of range, so either one ends the walk. A
            // concurrent mutation can redirect it, but also bumps the tag:
            // the CAS below only accepts an undisturbed chain.
            while out.len() - start < n
                && let Some(next) = self.next.get(index as usize)
            {
                out.push(index as usize);
                index = next.load(Ordering::Relaxed);
            }
            let leased = out.len() - start;
            if leased == 0 {
                return 0;
            }
            let new_state = pack_free_head(index, tag.wrapping_add(1));
            if self
                .head
                .compare_exchange_weak(state, new_state, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                // As in `acquire`: only this lease's release reads these.
                for &i in &out[start..] {
                    self.next[i].store(FREE_LIST_LEASED, Ordering::Relaxed);
                }
                return leased;
            }
            out.truncate(start);
            // The reload may return the same stale head forever in the model;
            // a yield tells it that this retry waits on a peer.
            #[cfg(loom)]
            loom::thread::yield_now();
            backoff.spin();
        }
    }

    /// Release a slot index back to the free list: the one-element case of
    /// [`release_many`](Self::release_many).
    ///
    /// # Panics
    /// Panics if the slot is not currently leased — a double release, or an
    /// index that never came from [`acquire`](Self::acquire). Pushing such an
    /// index would lease one slot to two holders.
    #[inline]
    pub fn release(&self, index: usize) {
        self.release_many(std::slice::from_ref(&index));
    }

    /// Release a batch of leased indices with one head CAS.
    ///
    /// The indices are linked into a private chain first, then the whole
    /// chain is spliced onto the stack atomically — a per-packet ingest
    /// loop releasing a completion batch pays one contended CAS per batch
    /// instead of one per frame.
    ///
    /// # Panics
    /// Panics at the first index that is out of range, not currently leased,
    /// or repeated in `indices`. Entries ahead of it are released, it and
    /// the rest are left as they were, and the list stays usable.
    pub fn release_many(&self, indices: &[usize]) {
        // Link indices[i] -> indices[i+1]. The chain is private until the CAS
        // publishes it, so these stores are Relaxed.
        let mut chain: Option<(usize, usize)> = None;
        let mut rejected = None;
        for &index in indices {
            // Compare before writing: a slot that is not leased may be linked
            // into the live list.
            let leased = self.next.get(index).is_some_and(|slot| {
                slot.compare_exchange(
                    FREE_LIST_LEASED,
                    FREE_LIST_EMPTY,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                )
                .is_ok()
            });
            if !leased {
                rejected = Some(index);
                break;
            }
            chain = Some(match chain {
                Some((first, last)) => {
                    self.next[last].store(index as u32, Ordering::Relaxed);
                    (first, index)
                }
                None => (index, index),
            });
        }
        if let Some((first, last)) = chain {
            self.splice(first, last);
        }
        if let Some(index) = rejected {
            panic!("release_many: slot {index} is not leased (double release or foreign index)");
        }
    }

    /// Push the private chain `first -> ... -> last` onto the stack.
    #[inline]
    fn splice(&self, first: usize, last: usize) {
        let mut backoff = Backoff::new();
        loop {
            let state = self.head.load(Ordering::Acquire);
            let (head, tag) = unpack_free_head(state);
            self.next[last].store(head, Ordering::Relaxed);
            let new_state = pack_free_head(first as u32, tag.wrapping_add(1));

            if self
                .head
                .compare_exchange_weak(state, new_state, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                break;
            }
            backoff.spin();
        }
    }
}

/// A page-aligned region of fixed-size slots addressed by position.
///
/// Owns the mapping (huge pages when the kernel grants them, regular pages
/// otherwise) and the [`MemoryHook`]s applied to it. Tables that address
/// slots by index — the RDMA feature table — use it directly; a
/// [`SharedMemoryRing`] layers a free list on top for lease/release use.
///
/// # Invariants
/// - `slot_size` is a multiple of the slot alignment the region was built
///   with: the page size by default, or the caller's power-of-two stride
/// - `total_size` is the size of the mapping: `slot_count * slot_size`
///   rounded up to whole pages. Callers using it for FFI registration must
///   pass the same value to deregistration.
///
/// # Thread Safety
/// The region owns its memory exclusively, and what callers store in the
/// slots is theirs to synchronize.
pub struct SlotRegion {
    mapping: Mapping,
    /// Actual slot size after alignment (>= requested size, a multiple of
    /// the region's slot alignment)
    slot_size: usize,
    slot_count: usize,
    hooks: Vec<Box<dyn MemoryHook>>,
    /// Indices into `hooks` of those in effect, in the order they ran.
    installed: Vec<usize>,
}

impl SlotRegion {
    /// Allocate `slot_count` slots of `slot_size` bytes, packed at
    /// `slot_align` stride (`None` for page stride).
    ///
    /// Per-slot page alignment matters for DMA descriptors that address
    /// whole chunks (AF_XDP UMEM); a table that registers the region once
    /// and addresses slots by offset (the RDMA feature table) only wastes
    /// memory on it — a 3088-byte slot page-rounds to 4096, ~25% of DRAM
    /// spent on dead padding. Pass `Some` power-of-two `slot_align` (e.g.
    /// 64 for cache-line slots), or `None` to use the page size. The
    /// backing allocation base remains page-aligned either way.
    ///
    /// Returns the region along with a list of hook failures (if any hook
    /// returned an error during registration). Hook failures do not prevent
    /// allocation; callers can decide based on the failures.
    pub fn new(
        slot_count: usize,
        slot_size: usize,
        slot_align: Option<NonZeroUsize>,
        hooks: Vec<Box<dyn MemoryHook>>,
    ) -> Result<(Self, Vec<HookError>), RingBuilderError> {
        if slot_count == 0 {
            return Err(RingBuilderError::InvalidSlotCount("slot_count must be > 0"));
        }
        if slot_size == 0 {
            return Err(RingBuilderError::InvalidSlotSize("slot_size must be > 0"));
        }
        if let Some(align) = slot_align
            && !align.is_power_of_two()
        {
            return Err(RingBuilderError::InvalidSlotAlign(
                "slot_align must be a power of two",
            ));
        }

        let stride_align = slot_align.map_or_else(runtime_page_size, NonZeroUsize::get);
        let slot_size = slot_size
            .checked_next_multiple_of(stride_align)
            .ok_or(RingBuilderError::SizeOverflow)?;
        let bytes = slot_count
            .checked_mul(slot_size)
            .ok_or(RingBuilderError::SizeOverflow)?;

        let mapping = match Mapping::huge(bytes) {
            Some(mapping) => mapping,
            None => Mapping::regular(bytes)?,
        };
        let mut region = Self {
            mapping,
            slot_size,
            slot_count,
            hooks,
            installed: Vec::new(),
        };

        // Placement first, so the first touch already lands each page where
        // the policy wants it, then registration over populated pages.
        let mut failures = region.install(HookSpan::Mapping);
        while !region.mapping.populate(!region.installed.is_empty()) {
            #[cfg(feature = "tracing")]
            tracing::warn!(
                bytes,
                "huge pages reserved but not available; using regular pages"
            );
            region.uninstall();
            region.mapping = Mapping::regular(bytes)?;
            failures = region.install(HookSpan::Mapping);
        }
        failures.extend(region.install(HookSpan::Slots));

        #[cfg(feature = "tracing")]
        tracing::info!(?region, "allocated slot region");
        Ok((region, failures))
    }

    /// Bytes a hook of `span` covers.
    fn span_len(&self, span: HookSpan) -> usize {
        match span {
            HookSpan::Slots => self.addressable_size(),
            HookSpan::Mapping => self.total_size(),
        }
    }

    /// Run every hook of `span`, returning what failed.
    fn install(&mut self, span: HookSpan) -> Vec<HookError> {
        let (base, len) = (self.base_addr(), self.span_len(span));
        let mut failures = Vec::new();
        for (i, hook) in self.hooks.iter().enumerate() {
            if hook.span() == span {
                match hook.on_alloc(base, len) {
                    Ok(()) => self.installed.push(i),
                    Err(e) => failures.push(e),
                }
            }
        }
        failures
    }

    /// Undo every hook in effect, last first.
    fn uninstall(&mut self) {
        while let Some(i) = self.installed.pop() {
            let hook = &self.hooks[i];
            hook.on_dealloc(self.base_addr(), self.span_len(hook.span()));
        }
    }

    /// Pointer to slot `index`, unchecked.
    #[inline]
    fn slot_ptr_unchecked(&self, index: usize) -> *mut u8 {
        debug_assert!(index < self.slot_count);
        // SAFETY: callers pass `index < slot_count`, so the offset stays
        // within the allocation.
        unsafe { self.base_addr().add(index * self.slot_size) }
    }

    /// Raw pointer to slot `index`.
    ///
    /// The full `slot_size` bytes are addressable and initialized (zeroed at
    /// allocation). The pointer must not be used after the region drops.
    ///
    /// # Panics
    /// Panics if `index >= slot_count`.
    #[inline]
    pub fn slot_ptr(&self, index: usize) -> *mut u8 {
        assert!(
            index < self.slot_count,
            "slot index {index} out of range (slot_count {})",
            self.slot_count
        );
        self.slot_ptr_unchecked(index)
    }

    /// Base address of the entire allocation, fixed for the region's life.
    #[inline]
    pub fn base_addr(&self) -> *mut u8 {
        self.mapping.as_ptr()
    }

    /// Size of the mapping: [`Self::addressable_size`] rounded up to whole
    /// pages.
    pub fn total_size(&self) -> usize {
        self.mapping.len()
    }

    /// Bytes covered by addressable slots (`slot_count * slot_size`).
    pub fn addressable_size(&self) -> usize {
        self.slot_count * self.slot_size
    }

    /// Size of each slot (rounded up to the region's slot alignment, may be
    /// larger than requested).
    pub fn slot_size(&self) -> usize {
        self.slot_size
    }

    /// Number of slots.
    pub fn slot_count(&self) -> usize {
        self.slot_count
    }
}

impl std::fmt::Debug for SlotRegion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlotRegion")
            .field("slot_count", &self.slot_count)
            .field("slot_size", &self.slot_size)
            .field("total_size", &self.total_size())
            .field("huge_pages", &self.mapping.is_huge())
            .field("hooks", &self.installed.len())
            .finish()
    }
}

impl Drop for SlotRegion {
    /// Hooks come off while the memory is still mapped; the mapping's own
    /// drop follows.
    fn drop(&mut self) {
        self.uninstall();
    }
}

/// Ring buffer with pre-allocated slots.
///
/// Each slot can hold one frame of data. Slots are assigned from a free list
/// and only recycled after explicit release. The memory is a [`SlotRegion`].
///
/// # Invariants
/// - `slot_count` is always a power of two (for correct overflow handling)
///   and fits in `u32` (the free list's index width)
/// - the region's invariants (slot alignment, `total_size`)
///
/// # Thread Safety
/// Slot access is controlled by the free list + backpressure: each slot is
/// accessed by exactly one lessee at a time.
pub struct SharedMemoryRing {
    region: SlotRegion,
    /// Lock-free index allocator over the slots.
    free_list: FreeList,
}

/// Guard providing access to a specific ring buffer slot.
///
/// Implements [`Drop`]: releasing back to the free list happens automatically
/// when the guard is dropped, so a panic after `acquire_slot` can't leak the
/// slot.
#[must_use = "RingSlot provides access to a pre-allocated buffer slot"]
pub struct RingSlot<'a> {
    ring: &'a SharedMemoryRing,
    slot_index: usize,
    data_len: usize,
}

impl SharedMemoryRing {
    /// Create a new ring buffer.
    ///
    /// `slot_size` is rounded up to the OS page boundary (resolved via
    /// `sysconf(_SC_PAGESIZE)`, never below 4 KiB). Total memory =
    /// `slot_count * aligned_slot_size`.
    ///
    /// Returns the allocated ring along with a list of hook failures (if any
    /// hook returned an error during registration). Hook failures do not
    /// prevent allocation; callers can decide based on the failures.
    pub fn new(
        slot_count: usize,
        slot_size: usize,
        hooks: Vec<Box<dyn MemoryHook>>,
    ) -> Result<(Self, Vec<HookError>), RingBuilderError> {
        Self::new_with_slot_align(slot_count, slot_size, None, hooks)
    }

    /// Create a ring whose slots are packed at `slot_align` stride instead
    /// of page stride. See [`SlotRegion::new`].
    pub fn new_with_slot_align(
        slot_count: usize,
        slot_size: usize,
        slot_align: Option<NonZeroUsize>,
        hooks: Vec<Box<dyn MemoryHook>>,
    ) -> Result<(Self, Vec<HookError>), RingBuilderError> {
        if slot_count == 0 {
            return Err(RingBuilderError::InvalidSlotCount("slot_count must be > 0"));
        }
        if !slot_count.is_power_of_two() {
            return Err(RingBuilderError::InvalidSlotCount(
                "slot_count must be a power of two for correct overflow handling",
            ));
        }
        if slot_count > u32::MAX as usize {
            return Err(RingBuilderError::InvalidSlotCount(
                "slot_count must fit in u32",
            ));
        }
        let (region, failures) = SlotRegion::new(slot_count, slot_size, slot_align, hooks)?;
        Ok((
            Self {
                region,
                free_list: FreeList::new(slot_count),
            },
            failures,
        ))
    }

    /// Convenience: panics on builder error. Hook failures are non-fatal and
    /// logged at `warn` level (when the `tracing` feature is enabled) so a
    /// silently-unlocked or unpinned region is still observable. Callers that
    /// must react to a failure should use [`Self::new`] and inspect the returned
    /// list instead.
    pub fn new_or_panic(
        slot_count: usize,
        slot_size: usize,
        hooks: Vec<Box<dyn MemoryHook>>,
    ) -> Self {
        let (ring, failures) =
            Self::new(slot_count, slot_size, hooks).expect("SharedMemoryRing::new failed");
        for failure in &failures {
            #[cfg(feature = "tracing")]
            tracing::warn!(error = %failure, "memory hook failed; region not registered");
            #[cfg(not(feature = "tracing"))]
            let _ = failure;
        }
        ring
    }

    /// Acquire a slot. Returns a guard that auto-releases on drop.
    #[inline]
    pub fn acquire_slot(&self) -> Option<RingSlot<'_>> {
        let index = self.acquire_index()?;
        Some(RingSlot {
            ring: self,
            slot_index: index,
            data_len: 0,
        })
    }

    /// Acquire a slot index from the free list.
    #[inline]
    pub fn acquire_index(&self) -> Option<usize> {
        self.free_list.acquire()
    }

    /// Lease up to `n` slots with one free-list CAS, appending them to
    /// `out`. See [`FreeList::acquire_many`].
    #[inline]
    pub fn acquire_indices(&self, n: usize, out: &mut Vec<usize>) -> usize {
        self.free_list.acquire_many(n, out)
    }

    /// Release a slot index back to the free list.
    ///
    /// # Panics
    /// Panics if the slot is not currently leased — a double release, or an
    /// index that never came from [`Self::acquire_index`]. See
    /// [`FreeList::release`].
    #[inline]
    pub fn release_index(&self, index: usize) {
        self.free_list.release(index);
    }

    /// Release a batch of leased slot indices with one free-list CAS.
    /// See [`FreeList::release_many`].
    #[inline]
    pub fn release_indices(&self, indices: &[usize]) {
        self.free_list.release_many(indices);
    }

    /// Get pointer to a leased slot.
    #[inline]
    fn slot_ptr(&self, index: usize) -> *mut u8 {
        self.region.slot_ptr_unchecked(index)
    }

    /// Get raw pointer to a specific slot for FFI use.
    ///
    /// The full `slot_size` bytes are addressable. Slots start zeroed at
    /// allocation and are never re-zeroed between lessees: bytes past the
    /// current write hold zero or stale data from a prior holder of this
    /// index. FFI/DMA consumers must bound their read to the valid length they
    /// were handed (see [`RingSlot::len`]) and never treat the slot tail as
    /// meaningful.
    ///
    /// The returned pointer must not be accessed after the ring buffer is
    /// dropped.
    ///
    /// # Panics
    /// Panics if `index >= slot_count`. Called at FFI-setup frequency, not
    /// per packet, so the bounds check is off the hot path.
    ///
    /// ```ignore
    /// let ring = SharedMemoryRing::new_or_panic(4, 4096, vec![]);
    /// let ptr = ring.slot_ptr_for_ffi(0);
    /// // Pass `ptr` to a C function for the lifetime of `ring`.
    /// ```
    #[inline]
    pub fn slot_ptr_for_ffi(&self, index: usize) -> *mut u8 {
        self.region.slot_ptr(index)
    }

    /// Base address of the entire allocation.
    #[inline]
    pub fn base_addr(&self) -> *mut u8 {
        self.region.base_addr()
    }

    /// Total allocated byte count (may include alignment slop on huge pages).
    /// For the user-visible region, see [`Self::addressable_size`].
    pub fn total_size(&self) -> usize {
        self.region.total_size()
    }

    /// Bytes covered by addressable slots (`slot_count * slot_size`).
    pub fn addressable_size(&self) -> usize {
        self.region.addressable_size()
    }

    /// Size of each slot (rounded up to the ring's slot alignment, may be
    /// larger than requested).
    pub fn slot_size(&self) -> usize {
        self.region.slot_size()
    }

    /// Number of slots (always a power of two).
    pub fn slot_count(&self) -> usize {
        self.region.slot_count()
    }
}

impl std::fmt::Debug for SharedMemoryRing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedMemoryRing")
            .field("region", &self.region)
            .finish()
    }
}

impl<'a> RingSlot<'a> {
    /// Errors returned by fallible RingSlot writes.
    /// (declared as a free-standing module so it can be re-exported)
    /// Copy data into this slot. Returns `Err` if `data.len() > slot_size`.
    #[inline]
    pub fn copy_from_slice(&mut self, data: &[u8]) -> Result<(), SlotOverflow> {
        if data.len() > self.ring.slot_size() {
            return Err(SlotOverflow {
                requested: data.len(),
                capacity: self.ring.slot_size(),
            });
        }
        self.write_with(data.len(), |dst| {
            // SAFETY: dst points to slot_size bytes (checked above), data.len() <= slot_size,
            // and src/dst regions don't overlap (dst is in the ring's exclusive slot).
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
            }
        })
    }

    /// Write `len` bytes using a caller-provided writer. Returns `Err` if
    /// `len > slot_size`.
    ///
    /// The closure is expected to write `len` bytes starting at the given
    /// pointer. Slot memory is always initialized — zeroed at allocation, then
    /// carrying whatever prior lessees wrote — so any bytes the closure leaves
    /// unwritten read back as zero or stale data rather than garbage; their
    /// content is unspecified and must not be relied upon.
    #[inline]
    pub fn write_with<F>(&mut self, len: usize, writer: F) -> Result<(), SlotOverflow>
    where
        F: FnOnce(*mut u8),
    {
        if len > self.ring.slot_size() {
            return Err(SlotOverflow {
                requested: len,
                capacity: self.ring.slot_size(),
            });
        }

        let dst = self.ring.slot_ptr(self.slot_index);
        writer(dst);
        self.data_len = len;
        Ok(())
    }

    /// Get the slot contents as a slice.
    ///
    /// The slice spans exactly the [`len`](Self::len) bytes written to this
    /// slot, so the tail — zeroed at allocation, then stale from prior lessees
    /// — is never exposed.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: data_len was set by a successful write_with; the slot is exclusive.
        unsafe {
            std::slice::from_raw_parts(
                self.ring.slot_ptr(self.slot_index) as *const u8,
                self.data_len,
            )
        }
    }

    /// Get raw pointer for FFI.
    ///
    /// The pointer carries no length: only the first [`len`](Self::len) bytes
    /// are valid for this lessee. Bytes beyond that are initialized — zero
    /// from allocation or stale from a prior holder of this slot index — so
    /// FFI/DMA consumers must bound their read to `len()`.
    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ring.slot_ptr(self.slot_index)
    }

    /// Current data length in this slot.
    #[inline]
    pub fn len(&self) -> usize {
        self.data_len
    }

    /// Check if slot is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data_len == 0
    }

    /// Slot index.
    #[inline]
    pub fn index(&self) -> usize {
        self.slot_index
    }

    /// Byte offset from ring start.
    #[inline]
    pub fn offset(&self) -> usize {
        self.slot_index * self.ring.slot_size()
    }

    /// Detach from automatic release; pass the returned [`DetachedSlot`] to
    /// the completion path. Useful when the slot will be released by an
    /// asynchronous completion callback that lives outside this scope.
    ///
    /// The returned [`DetachedSlot`] **must** be passed to
    /// [`DetachedSlot::reattach`] or [`DetachedSlot::release`] before being
    /// dropped — dropping a live `DetachedSlot` aborts with a loud panic so
    /// a forgotten detach surfaces in tests instead of silently leaking ring
    /// capacity.
    #[must_use = "DetachedSlot leaks ring capacity unless released or reattached"]
    pub fn detach(self) -> DetachedSlot<'a> {
        let detached = DetachedSlot {
            ring: self.ring,
            slot_index: self.slot_index,
            armed: true,
        };
        std::mem::forget(self);
        detached
    }
}

impl Drop for RingSlot<'_> {
    fn drop(&mut self) {
        self.ring.release_index(self.slot_index);
    }
}

/// A slot whose RAII release has been deferred to an explicit call.
///
/// The Drop impl `panic!`s on a still-armed instance, so a forgotten release
/// surfaces as a test failure rather than a silent capacity leak. If the
/// thread is already unwinding from another panic, the drop releases the
/// slot quietly instead — panicking during unwind would abort the process.
#[must_use = "DetachedSlot must be released or reattached before drop"]
pub struct DetachedSlot<'a> {
    ring: &'a SharedMemoryRing,
    slot_index: usize,
    armed: bool,
}

impl<'a> DetachedSlot<'a> {
    /// Slot index for the FFI / completion callback.
    #[inline]
    pub fn index(&self) -> usize {
        self.slot_index
    }

    /// Release the slot back to the ring's free list. Consumes `self`.
    pub fn release(mut self) {
        self.armed = false;
        self.ring.release_index(self.slot_index);
    }

    /// Re-attach to RAII: convert back into a [`RingSlot`] whose drop
    /// releases automatically. Useful in error paths that want to abandon a
    /// deferred completion plan.
    ///
    /// The returned slot has a length of zero — it does not carry the data
    /// length the original [`RingSlot`] held before [`RingSlot::detach`]. The
    /// underlying bytes are untouched (and thus stale), so consumers must write
    /// before reading; [`RingSlot::as_slice`] returns an empty slice until the
    /// next write.
    pub fn reattach(mut self) -> RingSlot<'a> {
        self.armed = false;
        RingSlot {
            ring: self.ring,
            slot_index: self.slot_index,
            data_len: 0,
        }
    }
}

impl Drop for DetachedSlot<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if std::thread::panicking() {
            // Already unwinding (e.g. the completion path this slot was
            // detached for panicked). A panic here would be a panic-in-
            // drop-during-unwind, which aborts the whole process —
            // release the slot instead and let the original panic
            // propagate.
            self.ring.release_index(self.slot_index);
            return;
        }
        // Loud panic so a forgotten release shows up under `cargo test`.
        // The slot stays leaked but the bug becomes observable.
        panic!(
            "DetachedSlot for index {} dropped without release or reattach — ring capacity leaked",
            self.slot_index
        );
    }
}

/// Returned when a write would exceed slot capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotOverflow {
    pub requested: usize,
    pub capacity: usize,
}

impl std::fmt::Display for SlotOverflow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ring slot overflow: requested {} > capacity {}",
            self.requested, self.capacity
        )
    }
}

impl std::error::Error for SlotOverflow {}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::mapping::PAGE_SIZE;

    fn build(slot_count: usize, slot_size: usize) -> SharedMemoryRing {
        let (ring, failures) = SharedMemoryRing::new(slot_count, slot_size, vec![]).unwrap();
        assert!(failures.is_empty());
        ring
    }

    #[test]
    fn ring_buffer_basic() {
        let ring = build(4, 1024);
        assert_eq!(ring.slot_count(), 4);
        // A 1 KiB request rounds up to exactly one page; the page size is
        // resolved at runtime and is always a multiple of PAGE_SIZE.
        assert!(ring.slot_size() >= PAGE_SIZE);
        assert_eq!(ring.slot_size() % PAGE_SIZE, 0);
        assert_eq!(ring.addressable_size(), 4 * ring.slot_size());
    }

    #[test]
    fn auto_release_on_drop() {
        let ring = build(2, 1024);
        // First acquire fills both slots.
        {
            let _a = ring.acquire_slot().unwrap();
            let _b = ring.acquire_slot().unwrap();
            assert!(ring.acquire_slot().is_none());
        }
        // After scope exit both slots are returned automatically.
        assert!(ring.acquire_slot().is_some());
        assert!(ring.acquire_slot().is_some());
    }

    #[test]
    fn detach_disables_auto_release() {
        let ring = build(2, 1024);
        let slot = ring.acquire_slot().unwrap();
        let detached = slot.detach();
        let idx = detached.index();
        // Detach kept slot `idx` leased; the second slot is still free.
        let slot2 = ring.acquire_slot().unwrap();
        assert_ne!(slot2.index(), idx);
        // Both slots leased now.
        assert!(ring.acquire_slot().is_none());
        drop(slot2);
        // Releasing the detached slot makes it available again.
        detached.release();
        assert!(ring.acquire_slot().is_some());
    }

    #[test]
    fn detached_reattach_releases_via_drop() {
        let ring = build(2, 1024);
        let slot = ring.acquire_slot().unwrap();
        let detached = slot.detach();
        let slot_again = detached.reattach();
        drop(slot_again);
        // After reattach + drop, both slots should be free.
        assert!(ring.acquire_slot().is_some());
        assert!(ring.acquire_slot().is_some());
    }

    #[test]
    #[should_panic(expected = "DetachedSlot")]
    fn detached_drop_panics() {
        let ring = build(2, 1024);
        let slot = ring.acquire_slot().unwrap();
        let _detached = slot.detach();
        // Implicit drop of `_detached` at end of scope panics.
    }

    #[test]
    fn detached_drop_during_unwind_releases_instead_of_aborting() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        let ring = build(2, 1024);
        let result = catch_unwind(AssertUnwindSafe(|| {
            let slot = ring.acquire_slot().unwrap();
            let _detached = slot.detach();
            // The completion path this slot was detached for fails. The
            // DetachedSlot drop must not turn this into a process abort.
            panic!("completion path failed");
        }));
        assert!(result.is_err(), "original panic must propagate");
        // The unwind-path drop released the slot.
        let a = ring.acquire_slot().unwrap();
        let b = ring.acquire_slot().unwrap();
        drop((a, b));
    }

    #[test]
    fn concurrent_acquire_release_never_double_leases() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        use std::thread;

        const SLOTS: usize = 8;
        const THREADS: usize = 8;
        const ITERS: usize = 20_000;

        let ring = Arc::new(SharedMemoryRing::new_or_panic(SLOTS, 64, vec![]));
        let occupied: Arc<[AtomicBool; SLOTS]> =
            Arc::new(std::array::from_fn(|_| AtomicBool::new(false)));

        let mut handles = Vec::new();
        for t in 0..THREADS {
            let ring = Arc::clone(&ring);
            let occupied = Arc::clone(&occupied);
            handles.push(thread::spawn(move || {
                for i in 0..ITERS {
                    let Some(idx) = ring.acquire_index() else {
                        std::hint::spin_loop();
                        continue;
                    };
                    // The free list must never lease one slot to two
                    // holders at once.
                    assert!(
                        !occupied[idx].swap(true, Ordering::AcqRel),
                        "slot {idx} double-leased"
                    );
                    // Touch the slot memory so a sanitizer run sees the
                    // cross-thread handoff, not just the index protocol.
                    // SAFETY: idx < SLOTS and this thread holds the lease.
                    unsafe {
                        ring.slot_ptr_for_ffi(idx)
                            .write_volatile((t * 31 + i) as u8);
                    };
                    occupied[idx].store(false, Ordering::Release);
                    ring.release_index(idx);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        // Every slot must be back on the free list, exactly once.
        let mut leased: Vec<usize> = (0..SLOTS)
            .map(|_| ring.acquire_index().expect("slot missing from free list"))
            .collect();
        leased.sort_unstable();
        assert_eq!(leased, (0..SLOTS).collect::<Vec<_>>());
        assert!(ring.acquire_index().is_none());
        for idx in leased {
            ring.release_index(idx);
        }
    }

    #[test]
    fn slot_acquisition() {
        let ring = build(4, 1024);
        let slot0 = ring.acquire_slot().unwrap();
        let slot1 = ring.acquire_slot().unwrap();
        let slot2 = ring.acquire_slot().unwrap();
        let slot3 = ring.acquire_slot().unwrap();

        let mut indices = vec![slot0.index(), slot1.index(), slot2.index(), slot3.index()];
        indices.sort_unstable();
        assert_eq!(indices, vec![0, 1, 2, 3]);
    }

    #[test]
    fn slot_copy() {
        let ring = build(4, 1024);
        let mut slot = ring.acquire_slot().unwrap();

        let data = b"hello world";
        slot.copy_from_slice(data).unwrap();

        assert_eq!(slot.len(), data.len());
        assert_eq!(slot.as_slice(), data);
        assert_eq!(slot.offset(), 0);
    }

    #[test]
    fn slot_offset() {
        let ring = build(4, 1024);
        let aligned_size = ring.slot_size();

        let slot0 = ring.acquire_slot().unwrap();
        assert_eq!(slot0.offset(), 0);

        let slot1 = ring.acquire_slot().unwrap();
        assert_eq!(slot1.offset(), aligned_size);

        let slot2 = ring.acquire_slot().unwrap();
        assert_eq!(slot2.offset(), aligned_size * 2);
    }

    #[test]
    fn copy_returns_error_on_overflow() {
        let ring = build(4, 64);
        let mut slot = ring.acquire_slot().unwrap();
        // Capacity is the page-aligned slot size, resolved at runtime; one byte
        // past it must overflow.
        let capacity = ring.slot_size();
        let data = vec![0u8; capacity + 1];
        let err = slot.copy_from_slice(&data).unwrap_err();
        assert_eq!(err.requested, capacity + 1);
        assert_eq!(err.capacity, capacity);
    }

    #[test]
    fn rejects_non_power_of_two() {
        let r = SharedMemoryRing::new(100, 1024, vec![]);
        assert!(matches!(r, Err(RingBuilderError::InvalidSlotCount(_))));
    }

    #[test]
    fn rejects_zero_slot_count() {
        let r = SharedMemoryRing::new(0, 1024, vec![]);
        assert!(matches!(r, Err(RingBuilderError::InvalidSlotCount(_))));
    }

    #[test]
    fn rejects_zero_slot_size() {
        let r = SharedMemoryRing::new(4, 0, vec![]);
        assert!(matches!(r, Err(RingBuilderError::InvalidSlotSize(_))));
    }

    #[test]
    fn slot_align_packs_at_requested_stride() {
        let (ring, failures) =
            SharedMemoryRing::new_with_slot_align(4, 100, NonZeroUsize::new(64), vec![]).unwrap();
        assert!(failures.is_empty());
        // A 100-byte request rounds up to the 64-byte stride, not a page.
        assert_eq!(ring.slot_size(), 128);
        assert_eq!(ring.addressable_size(), 4 * 128);
    }

    #[test]
    fn rejects_non_power_of_two_slot_align() {
        let r = SharedMemoryRing::new_with_slot_align(4, 100, NonZeroUsize::new(48), vec![]);
        assert!(matches!(r, Err(RingBuilderError::InvalidSlotAlign(_))));
    }

    #[test]
    fn power_of_two_accepted() {
        for &count in &[1, 2, 4, 8, 16, 32, 64, 128, 256] {
            let ring = build(count, 1024);
            assert_eq!(ring.slot_count(), count);
        }
    }

    #[test]
    fn slot_pointers_page_aligned() {
        let ring = build(4, 1024);
        for _ in 0..4 {
            let slot = ring.acquire_slot().unwrap();
            assert_eq!(slot.as_ptr() as usize % PAGE_SIZE, 0);
        }
    }

    #[test]
    fn free_list_exhaustion_and_release() {
        let ring = build(2, 1024);
        let slot0 = ring.acquire_slot().unwrap();
        let _slot1 = ring.acquire_slot().unwrap();
        assert!(ring.acquire_index().is_none());
        drop(slot0);
        let slot2 = ring.acquire_slot().unwrap();
        assert!(slot2.index() < 2);
    }

    #[test]
    fn batch_release_roundtrip() {
        let ring = build(4, 1024);
        let leased: Vec<usize> = (0..4).map(|_| ring.acquire_index().unwrap()).collect();
        assert!(ring.acquire_index().is_none());
        ring.release_indices(&leased);
        // Every index is back on the free list, exactly once.
        let mut reacquired: Vec<usize> = (0..4).map(|_| ring.acquire_index().unwrap()).collect();
        reacquired.sort_unstable();
        assert_eq!(reacquired, vec![0, 1, 2, 3]);
        assert!(ring.acquire_index().is_none());
        for idx in reacquired {
            ring.release_index(idx);
        }
    }

    #[test]
    fn batch_release_empty_slice_is_noop() {
        let ring = build(2, 1024);
        ring.release_indices(&[]);
        // Both slots still lease normally afterwards.
        let a = ring.acquire_index().unwrap();
        let b = ring.acquire_index().unwrap();
        assert!(ring.acquire_index().is_none());
        ring.release_indices(&[a, b]);
    }

    #[test]
    fn batch_acquire_takes_what_is_free() {
        let ring = build(4, 1024);
        let mut out = vec![77];
        assert_eq!(ring.acquire_indices(0, &mut out), 0);
        assert_eq!(ring.acquire_indices(3, &mut out), 3);
        // A short count is how an exhausted list shows.
        assert_eq!(ring.acquire_indices(3, &mut out), 1);
        assert_eq!(ring.acquire_indices(3, &mut out), 0);
        assert!(ring.acquire_index().is_none());

        // Appended after what `out` held, each slot once, and leased: the
        // release below checks the marker.
        assert_eq!(out.remove(0), 77);
        ring.release_indices(&out);
        out.sort_unstable();
        assert_eq!(out, [0, 1, 2, 3]);
    }

    #[test]
    #[should_panic(expected = "slot 99 is not leased")]
    fn batch_release_out_of_range_panics() {
        let ring = build(2, 1024);
        let a = ring.acquire_index().unwrap();
        ring.release_indices(&[a, 99]);
    }

    #[test]
    #[should_panic(expected = "not leased")]
    fn batch_release_duplicate_index_panics() {
        let ring = build(2, 1024);
        let a = ring.acquire_index().unwrap();
        ring.release_indices(&[a, a]);
    }

    /// A rejected release reports the bug without costing capacity: free
    /// slots stay reachable, and so do the valid entries ahead of the bad
    /// one.
    #[test]
    fn rejected_release_leaves_the_free_list_intact() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        let drain = |fl: &FreeList| std::iter::from_fn(|| fl.acquire()).count();

        let fl = FreeList::new(8);
        let a = fl.acquire().unwrap();
        fl.release(a);
        assert!(catch_unwind(AssertUnwindSafe(|| fl.release(a))).is_err());
        assert_eq!(drain(&fl), 8);

        for bad in [0, usize::MAX] {
            let fl = FreeList::new(8);
            let held: Vec<usize> = (0..3).map(|_| fl.acquire().unwrap()).collect();
            // `bad` repeats an entry already released by this batch, or is
            // out of range.
            let bad = held.get(bad).copied().unwrap_or(bad);
            let batch = [held[0], held[1], bad];
            assert!(catch_unwind(AssertUnwindSafe(|| fl.release_many(&batch))).is_err());
            assert_eq!(drain(&fl), 7, "only the slot still leased is missing");
        }
    }

    #[test]
    fn base_addr_is_valid() {
        let ring = build(4, 1024);
        let base = ring.base_addr();
        assert!(!base.is_null());
        assert_eq!(base as usize % PAGE_SIZE, 0);
    }

    #[test]
    fn hook_lifecycle() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        struct TestHook {
            alloc_called: Arc<AtomicBool>,
            dealloc_called: Arc<AtomicBool>,
        }

        impl MemoryHook for TestHook {
            fn on_alloc(&self, ptr: *mut u8, size: usize) -> Result<(), HookError> {
                assert!(!ptr.is_null());
                assert!(size > 0);
                self.alloc_called.store(true, Ordering::SeqCst);
                Ok(())
            }

            fn on_dealloc(&self, ptr: *mut u8, size: usize) {
                assert!(!ptr.is_null());
                assert!(size > 0);
                self.dealloc_called.store(true, Ordering::SeqCst);
            }
        }

        let alloc_called = Arc::new(AtomicBool::new(false));
        let dealloc_called = Arc::new(AtomicBool::new(false));

        let hook = TestHook {
            alloc_called: alloc_called.clone(),
            dealloc_called: dealloc_called.clone(),
        };

        {
            let _ring = SharedMemoryRing::new_or_panic(4, 1024, vec![Box::new(hook)]);
            assert!(alloc_called.load(Ordering::SeqCst));
            assert!(!dealloc_called.load(Ordering::SeqCst));
        }

        assert!(dealloc_called.load(Ordering::SeqCst));
    }

    /// Each hook sees the range its span names, on alloc and dealloc alike:
    /// the slots for registration, the whole mapping for placement.
    #[test]
    fn hooks_receive_their_span() {
        use std::sync::{Arc, Mutex};

        struct SpanHook {
            span: HookSpan,
            seen: Arc<Mutex<Vec<usize>>>,
        }

        impl MemoryHook for SpanHook {
            fn on_alloc(&self, _ptr: *mut u8, size: usize) -> Result<(), HookError> {
                self.seen.lock().unwrap().push(size);
                Ok(())
            }

            fn on_dealloc(&self, _ptr: *mut u8, size: usize) {
                self.seen.lock().unwrap().push(size);
            }

            fn span(&self) -> HookSpan {
                self.span
            }
        }

        let slots = Arc::new(Mutex::new(Vec::new()));
        let mapping = Arc::new(Mutex::new(Vec::new()));
        let (addressable, total) = {
            let (region, failures) = SlotRegion::new(
                3,
                100,
                NonZeroUsize::new(64),
                vec![
                    Box::new(SpanHook {
                        span: HookSpan::Slots,
                        seen: slots.clone(),
                    }),
                    Box::new(SpanHook {
                        span: HookSpan::Mapping,
                        seen: mapping.clone(),
                    }),
                ],
            )
            .unwrap();
            assert!(failures.is_empty());
            (region.addressable_size(), region.total_size())
        };
        assert_eq!(addressable, 3 * 128);
        assert!(total >= addressable);
        assert_eq!(*slots.lock().unwrap(), vec![addressable, addressable]);
        // The final mapping's pair comes last; a refused huge-page mapping
        // has one of its own before it.
        assert!(mapping.lock().unwrap().ends_with(&[total, total]));
    }

    /// A positional region takes any slot count and packs it exactly — no
    /// power-of-two rounding and no free list.
    #[test]
    fn slot_region_is_exactly_sized() {
        let (region, _) = SlotRegion::new(5, 100, NonZeroUsize::new(64), vec![]).unwrap();
        assert_eq!(region.slot_count(), 5);
        assert_eq!(region.slot_size(), 128);
        assert_eq!(region.addressable_size(), 5 * 128);
        let base = region.base_addr() as usize;
        for i in 0..5 {
            assert_eq!(region.slot_ptr(i) as usize, base + i * 128);
        }
        // Zeroed at allocation.
        // SAFETY: slot 4 is in range and `slot_size` bytes long.
        let last = unsafe { std::slice::from_raw_parts(region.slot_ptr(4), 128) };
        assert!(last.iter().all(|&b| b == 0));
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn slot_region_bounds_positional_access() {
        let (region, _) = SlotRegion::new(5, 100, NonZeroUsize::new(64), vec![]).unwrap();
        let _ = region.slot_ptr(5);
    }

    /// Logs `+name` on alloc and `-name` on dealloc; fails or panics on
    /// request.
    struct LogHook {
        name: &'static str,
        span: HookSpan,
        outcome: Outcome,
        log: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    }

    #[derive(Clone, Copy)]
    enum Outcome {
        Succeed,
        Fail,
        Panic,
    }

    impl MemoryHook for LogHook {
        fn on_alloc(&self, _ptr: *mut u8, _size: usize) -> Result<(), HookError> {
            match self.outcome {
                Outcome::Succeed => {
                    self.log.lock().unwrap().push(format!("+{}", self.name));
                    Ok(())
                }
                Outcome::Fail => Err(HookError::new(self.name)),
                Outcome::Panic => panic!("{} panicked", self.name),
            }
        }

        fn on_dealloc(&self, _ptr: *mut u8, _size: usize) {
            self.log.lock().unwrap().push(format!("-{}", self.name));
        }

        fn span(&self) -> HookSpan {
            self.span
        }
    }

    /// Build and drop a region with `hooks`, returning what they logged.
    fn hook_log(hooks: &[(&'static str, HookSpan, Outcome)]) -> Vec<String> {
        let log = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let hooks = hooks
            .iter()
            .map(|&(name, span, outcome)| {
                Box::new(LogHook {
                    name,
                    span,
                    outcome,
                    log: log.clone(),
                }) as Box<dyn MemoryHook>
            })
            .collect();
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            drop(SlotRegion::new(1, 64, None, hooks).unwrap());
        }));
        let log = log.lock().unwrap();
        log.clone()
    }

    #[test]
    fn only_hooks_that_succeeded_are_undone() {
        use HookSpan::Slots;
        use Outcome::{Fail, Panic, Succeed};
        assert_eq!(
            hook_log(&[
                ("a", Slots, Succeed),
                ("b", Slots, Fail),
                ("c", Slots, Succeed)
            ]),
            ["+a", "+c", "-c", "-a"]
        );
        // A hook that panics leaves neither itself nor its successors to undo.
        assert_eq!(
            hook_log(&[
                ("a", Slots, Succeed),
                ("b", Slots, Panic),
                ("c", Slots, Succeed)
            ]),
            ["+a", "-a"]
        );
    }

    /// Placement must govern the pages before registration pins them.
    #[test]
    fn placement_hooks_run_before_registration_hooks() {
        use HookSpan::{Mapping, Slots};
        use Outcome::Succeed;
        let log = hook_log(&[
            ("pin", Slots, Succeed),
            ("place", Mapping, Succeed),
            ("register", Slots, Succeed),
            ("override", Mapping, Succeed),
        ]);
        let mut log: Vec<&str> = log.iter().map(String::as_str).collect();
        // A host that refuses reserved huge pages sends placement round
        // once more, over the replacement mapping.
        let refused = ["+place", "+override", "-override", "-place"];
        if log.starts_with(&refused) {
            log.drain(..refused.len());
        }
        assert_eq!(
            log,
            [
                "+place",
                "+override",
                "+pin",
                "+register",
                "-register",
                "-pin",
                "-override",
                "-place"
            ]
        );
    }

    /// A shared hook stays readable after the region takes it, with its own
    /// span — how a caller reads back what a registration produced.
    #[test]
    fn a_shared_hook_stays_reachable_after_install() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Default)]
        struct KeyHook(AtomicUsize);
        impl MemoryHook for KeyHook {
            fn on_alloc(&self, ptr: *mut u8, size: usize) -> Result<(), HookError> {
                self.0.store(ptr as usize + size, Ordering::Relaxed);
                Ok(())
            }
            fn on_dealloc(&self, _ptr: *mut u8, _size: usize) {
                self.0.store(0, Ordering::Relaxed);
            }
            fn span(&self) -> HookSpan {
                HookSpan::Mapping
            }
        }

        let hook = Arc::new(KeyHook::default());
        let (region, _) = SlotRegion::new(
            1,
            64,
            NonZeroUsize::new(64),
            vec![Box::new(Arc::clone(&hook))],
        )
        .unwrap();
        let end = region.base_addr() as usize + region.total_size();
        assert_eq!(hook.0.load(Ordering::Relaxed), end);
        drop(region);
        assert_eq!(hook.0.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn hook_failure_propagates() {
        struct FailingHook;
        impl MemoryHook for FailingHook {
            fn on_alloc(&self, _ptr: *mut u8, _size: usize) -> Result<(), HookError> {
                Err(HookError::new("intentional failure"))
            }
            fn on_dealloc(&self, _ptr: *mut u8, _size: usize) {}
        }
        let (ring, failures) = SharedMemoryRing::new(4, 1024, vec![Box::new(FailingHook)]).unwrap();
        assert_eq!(failures.len(), 1);
        assert!(failures[0].message.contains("intentional"));
        assert_eq!(ring.slot_count(), 4);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod prop_tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn slot_roundtrip(data in proptest::collection::vec(any::<u8>(), 0..1024)) {
            let ring = SharedMemoryRing::new_or_panic(4, 1024, vec![]);
            let mut slot = ring.acquire_slot().unwrap();
            slot.copy_from_slice(&data).unwrap();
            prop_assert_eq!(&slot.as_slice()[..data.len()], &data[..]);
        }

        #[test]
        fn acquire_release_roundtrip(iterations in 1usize..1000) {
            let ring = SharedMemoryRing::new_or_panic(4, 64, vec![]);
            for _ in 0..iterations {
                let slot = ring.acquire_slot().unwrap();
                prop_assert!(slot.index() < 4);
            }
        }
    }
}
