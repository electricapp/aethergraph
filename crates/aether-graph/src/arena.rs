//! Two-region slab arena for C-tree nodes with grace-period recycling.
//!
//! The backing buffer is split by kind: 64-byte chunk slots bump upward
//! from the low end, 16-byte interior-node slots bump downward from the
//! high end. Same-kind allocations pack densely (no mixed-kind padding
//! holes, chunk scans touch only chunk lines), and offsets are *slot
//! indices*, so a u32 index with bit 31 reserved as the leaf/interior tag
//! addresses far more than 2^31 bytes: capacity is bounded by the
//! interior-slot index range at 32 GiB.
//!
//! [`Arena`] is the shared half: readers dereference slots through it.
//! [`Recycler`] is the writer's half, reachable only through the graph's
//! writer lock, so holding `&mut Recycler` is the proof of being the one
//! writer. It works in three steps:
//!
//! 1. [`reserve`](Recycler::reserve) sets aside every slot an update needs,
//!    or refuses and takes none. Building from a [`Reservation`] cannot fail.
//! 2. The update notes the slots it replaces in the reservation, and
//!    [`publish`](Reservation::publish) stores the new root. Until then the
//!    reservation borrows the recycler, so a slot that is still published
//!    cannot be retired; dropping the reservation forgets the notes.
//! 3. Retired slots return to the free lists once no gated reader and no
//!    held [`Snapshot`](crate::Snapshot) can reach them. Free lists are
//!    intrusive (link in the freed slot) and are used before bumping, so
//!    steady-state ingest reuses garbage instead of growing.

use crate::chunk::Chunk;
use crate::ctree::{Mode, Plan};
use crate::gate::{Phase, ReadGate, ReadGuard};
use crate::latest::Held;
use crate::node::{
    CHUNK_SLOT, ChunkIdx, INTERIOR_SLOT, Interior, InteriorIdx, Root, RootSlot, Slots,
};
use crate::pad::CachePadded;
use crate::snapshot::Commit;
use aether_epoch::Epoch;
use std::alloc::Layout;
use std::collections::VecDeque;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Reader-gate stripes.
const GATE_STRIPES: usize = 16;

/// Retired slots per class before the log is flushed. Also the pooled
/// batches' capacity, so a watermark flush in the unpinned steady state
/// never grows a vector.
const RETIRE_LOG_CAP: usize = 4096;

/// Room kept free below the watermark, so small updates never grow the log.
const RETIRE_LOG_HEADROOM: usize = 128;

/// Cleared batches pooled for reuse — keeps unpinned-steady-state
/// retirement allocation-free.
const SPARE_BATCHES: usize = 4;

/// A retirement folds into its queue's newest batch while the merged
/// batch stays at or below this many slots. The merged batch takes the
/// newer grace requirement, so the cap bounds how long merging can hold
/// back an early slot; and since any two consecutive batches then sum past
/// it, the batch count stays near `2 * pending / COALESCE_SLOTS`.
const COALESCE_SLOTS: usize = 4096;

/// Fixed-capacity two-region slab. The buffer is a raw pointer paired with
/// its `Layout`: a `Vec<u8>` would deallocate with the wrong alignment.
pub(crate) struct Arena {
    /// 64-byte aligned backing storage. Set once in `new` and never
    /// reassigned — a plain field so the compiler may hoist the
    /// base-pointer load out of node-walk loops.
    ptr: NonNull<u8>,
    layout: Layout,
    /// Holds off recycling for traversals of live roots.
    gate: ReadGate<GATE_STRIPES>,
    /// Bump cursors, stored only by the writer. `low` is the next free byte
    /// of the chunk region (grows up); `high` is one past the last free byte
    /// of the interior region (grows down). On their own cache line so
    /// bumps don't evict the read-mostly fields above from reader caches.
    cursors: CachePadded<(AtomicUsize, AtomicUsize)>,
}

// SAFETY: slots are written only through `Reservation` / `RegionWriter`,
// both of which stem from the single writer. Concurrent readers access
// published nodes, which are immutable until retired; retired slots are
// rewritten only after the reader gate and the held commits prove no reader
// can still observe them.
unsafe impl Send for Arena {}
// SAFETY: see Send impl above.
unsafe impl Sync for Arena {}

impl Arena {
    /// Largest legal arena capacity: 32 GiB.
    ///
    /// Slot indices are u32 with bit 31 taken as the leaf/interior tag, so
    /// each region holds at most 2^31 slots; the 16-byte interior region is
    /// the tighter bound. An interior node needs children, so at least one
    /// chunk slot is always taken before it: the all-ones index, which
    /// means "empty root", is never reached.
    pub(crate) const MAX_CAPACITY: usize = (1 << 31) * INTERIOR_SLOT;

    /// Create an arena of `capacity` bytes rounded down to a whole
    /// interior slot. Interior slots count down from the top, so the
    /// rounding is what keeps them aligned. Memory is committed by the OS
    /// as slots are first written, not here.
    ///
    /// # Panics
    /// Panics if the rounded capacity is 0 or `capacity > Self::MAX_CAPACITY`.
    pub(crate) fn new(capacity: usize) -> Self {
        assert!(
            capacity <= Self::MAX_CAPACITY,
            "Arena capacity {capacity} exceeds MAX_CAPACITY {} (slot indices are u32 with a tag bit)",
            Self::MAX_CAPACITY
        );
        let capacity = capacity - capacity % INTERIOR_SLOT;
        assert!(capacity > 0, "Arena capacity must be > 0");
        let layout = Layout::from_size_align(capacity, CHUNK_SLOT)
            .expect("Layout: capacity > 0, alignment is power of two");
        // SAFETY: layout has non-zero size (capacity > 0). The bytes stay
        // uninitialized: every slot is written before its index is
        // published or put on a free list.
        let raw = unsafe { std::alloc::alloc(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            std::alloc::handle_alloc_error(layout);
        };
        Self {
            ptr,
            layout,
            gate: ReadGate::new(),
            cursors: CachePadded((AtomicUsize::new(0), AtomicUsize::new(capacity))),
        }
    }

    /// Enter the reader gate for one traversal of a live root. Load the
    /// root with [`RootSlot::load_gated`] after entering, and keep the
    /// guard until the last node has been read.
    #[inline]
    pub(crate) fn read_guard(&self) -> ReadGuard<'_> {
        self.gate.enter()
    }

    // -- Access -------------------------------------------------------------
    //
    // Indices only ever come from this module's allocations, and reach a
    // reader through a root it holds a guard or a snapshot for.

    /// Address of a chunk slot. In bounds: every index was allocated here.
    #[inline(always)]
    pub(crate) fn chunk_ptr(&self, i: ChunkIdx) -> *mut Chunk {
        debug_assert!((i.0 as usize + 1) * CHUNK_SLOT <= self.capacity());
        // SAFETY: an allocated index lies inside the buffer.
        unsafe { self.ptr.as_ptr().add(i.0 as usize * CHUNK_SLOT) }.cast()
    }

    /// Address of an interior slot (slots count down from the top).
    #[inline(always)]
    pub(crate) fn interior_ptr(&self, i: InteriorIdx) -> *mut Interior {
        debug_assert!((i.0 as usize + 1) * INTERIOR_SLOT <= self.capacity());
        let byte = self.capacity() - (i.0 as usize + 1) * INTERIOR_SLOT;
        // SAFETY: an allocated index lies inside the buffer.
        unsafe { self.ptr.as_ptr().add(byte) }.cast()
    }

    #[inline(always)]
    pub(crate) fn chunk(&self, i: ChunkIdx) -> &Chunk {
        // SAFETY: the slot was written before its index was handed out, and
        // the caller's guard, snapshot or writer lock keeps it unrecycled.
        unsafe { &*self.chunk_ptr(i) }
    }

    #[inline(always)]
    pub(crate) fn interior(&self, i: InteriorIdx) -> &Interior {
        // SAFETY: as `chunk`.
        unsafe { &*self.interior_ptr(i) }
    }

    // -- Stats --------------------------------------------------------------

    /// Gross bytes consumed by the two bump regions (recycled slots still
    /// count — they sit inside the regions).
    pub(crate) fn used(&self) -> usize {
        let (low, high) = self.cursors();
        low + (self.capacity() - high)
    }

    #[inline(always)]
    pub(crate) fn capacity(&self) -> usize {
        self.layout.size()
    }

    #[inline(always)]
    fn cursors(&self) -> (usize, usize) {
        let (low, high) = &self.cursors.0;
        (low.load(Ordering::Relaxed), high.load(Ordering::Relaxed))
    }

    // -- Parallel compaction support ----------------------------------------

    /// Carve a private slot region of `slots` slots, starting at `at`, for
    /// one compaction thread.
    ///
    /// # Safety
    /// The arena must be fresh and unshared, the regions handed out must be
    /// disjoint and fit its capacity, and
    /// [`commit_regions`](Self::commit_regions) must cover them all before
    /// anything else allocates.
    pub(crate) unsafe fn region(&self, at: Slots, slots: Slots) -> RegionWriter<'_> {
        RegionWriter {
            arena: self,
            next: at,
            end: at + slots,
        }
    }

    /// Mark the first `slots` slots of each region allocated, after a
    /// parallel region build.
    ///
    /// # Safety
    /// All region writers must be finished and must have filled exactly
    /// those slots.
    pub(crate) unsafe fn commit_regions(&self, slots: Slots) {
        let (low, high) = &self.cursors.0;
        low.store(slots.chunks * CHUNK_SLOT, Ordering::Relaxed);
        high.store(
            self.capacity() - slots.interiors * INTERIOR_SLOT,
            Ordering::Relaxed,
        );
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was returned by `alloc(self.layout)` in `new`,
        // and we own it exclusively here.
        unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) }
    }
}

/// Where a tree build places its nodes. Both sinks have their slots set
/// aside in advance, so placing one cannot fail.
pub(crate) trait SlotSink {
    fn put_chunk(&mut self, c: Chunk) -> ChunkIdx;
    fn put_interior(&mut self, i: Interior) -> InteriorIdx;
}

/// A list of slots no new root reaches.
#[derive(Default)]
struct Superseded {
    chunks: Vec<ChunkIdx>,
    interiors: Vec<InteriorIdx>,
}

impl Superseded {
    fn with_capacity(n: usize) -> Self {
        Self {
            chunks: Vec::with_capacity(n),
            interiors: Vec::with_capacity(n),
        }
    }

    fn len(&self) -> usize {
        self.chunks.len() + self.interiors.len()
    }

    fn lens(&self) -> Slots {
        Slots {
            chunks: self.chunks.len(),
            interiors: self.interiors.len(),
        }
    }

    fn truncate(&mut self, to: Slots) {
        self.chunks.truncate(to.chunks);
        self.interiors.truncate(to.interiors);
    }

    fn append(&mut self, other: &mut Self) {
        self.chunks.append(&mut other.chunks);
        self.interiors.append(&mut other.interiors);
    }
}

/// A batch of retired slots awaiting reader grace and snapshot release.
struct PendingBatch {
    /// Held while a snapshot older than this epoch lives.
    stamp: Epoch,
    /// Gate phase at which no gated reader can still observe the slots.
    grace: Phase,
    slots: Superseded,
}

/// Recycling counters for observability and tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecycleStats {
    /// Slots currently on the chunk free list.
    pub free_chunks: usize,
    /// Slots currently on the interior free list.
    pub free_interiors: usize,
    /// Retired slots not yet reusable.
    pub pending: usize,
}

/// The writer's half of one [`Arena`].
pub(crate) struct Recycler {
    /// Superseded commits readers still hold.
    pub(crate) held: Held<Commit>,
    /// Epoch of the newest commit, which the graph itself always holds.
    latest: Epoch,
    /// Stamp for this guard's retirements: above every commit made before
    /// the guard, at most the epoch the guard will commit as (other
    /// subsystems sharing the clock only move it forward).
    stamp: Epoch,
    /// Bump cursors at guard start: a slot at or past them was allocated by
    /// this guard ("young"), so no commit ever reached it. Recycled slots
    /// sit below and conservatively count as old.
    young: Slots,
    /// Slots unpublished since the last flush, then those an open
    /// [`Reservation`] has noted.
    log: Superseded,
    /// Young batches wait for gate grace only; old ones also for every
    /// commit older than their stamp. Both conditions are nondecreasing
    /// along a queue, so each drains from the front.
    pending_young: VecDeque<PendingBatch>,
    pending_old: VecDeque<PendingBatch>,
    /// Cleared batch buffers pooled for reuse.
    spare: Vec<Superseded>,
    /// Intrusive free-list heads; the link lives in the freed slot.
    free_chunk: ChunkLink,
    free_interior: InteriorLink,
    free: Slots,
}

impl Recycler {
    /// The writer's half of a fresh arena whose newest commit is `latest`.
    pub(crate) fn new(latest: Epoch) -> Self {
        Self {
            held: Held::new(),
            latest,
            stamp: latest,
            young: Slots::default(),
            log: Superseded::with_capacity(RETIRE_LOG_CAP),
            pending_young: VecDeque::with_capacity(SPARE_BATCHES),
            pending_old: VecDeque::with_capacity(SPARE_BATCHES),
            spare: (0..SPARE_BATCHES)
                .map(|_| Superseded::with_capacity(RETIRE_LOG_CAP))
                .collect(),
            free_chunk: None,
            free_interior: None,
            free: Slots::default(),
        }
    }

    /// Start a writer guard. `now` is the shared clock's current epoch.
    pub(crate) fn begin(&mut self, arena: &Arena, now: Epoch) {
        let (low, high) = arena.cursors();
        self.stamp = now.next();
        self.young = Slots {
            chunks: low / CHUNK_SLOT,
            interiors: (arena.capacity() - high) / INTERIOR_SLOT,
        };
    }

    /// The graph's newest commit is now `epoch`.
    pub(crate) fn committed(&mut self, epoch: Epoch) {
        self.latest = epoch;
    }

    /// Set aside the slots `plan` needs. Garbage is reclaimed before
    /// settling for an unbalanced update. `None` takes nothing.
    pub(crate) fn reserve<'r>(
        &'r mut self,
        arena: &'r Arena,
        plan: Plan,
    ) -> Option<(Mode, Reservation<'r>)> {
        let mut choice = (Mode::Balanced, plan.balanced);
        if !self.fits(arena, choice.1) {
            self.flush(arena);
            if !self.fits(arena, choice.1) {
                choice = (Mode::Unbalanced, plan.unbalanced?);
                if !self.fits(arena, choice.1) {
                    return None;
                }
            }
        }
        let (mode, left) = choice;
        Some((
            mode,
            Reservation {
                arena,
                left,
                published: self.log.lens(),
                rec: self,
            },
        ))
    }

    /// Do the free lists plus the gap between the cursors hold `want`?
    #[inline]
    fn fits(&self, arena: &Arena, want: Slots) -> bool {
        let bump = Slots {
            chunks: want.chunks.saturating_sub(self.free.chunks),
            interiors: want.interiors.saturating_sub(self.free.interiors),
        };
        let (low, high) = arena.cursors();
        bump.bytes() <= high - low
    }

    /// Queue the log, then free every batch whose readers are gone — this
    /// one included, when nobody is in the gate. Pooled buffers keep the
    /// steady state allocation-free; under a long-held snapshot small
    /// retirements coalesce, so the queues grow by slots, not by batches.
    pub(crate) fn flush(&mut self, arena: &Arena) {
        if self.log.len() > 0 {
            // Read before any gate check that follows the unpublishing root
            // stores: two advances from here drain every reader that could
            // still hold these slots.
            let grace = arena.gate.phase().grace();
            let mut young = self.spare.pop().unwrap_or_default();
            let mut old = self.spare.pop().unwrap_or_default();
            for i in self.log.chunks.drain(..) {
                let is_young = i.0 as usize >= self.young.chunks;
                if is_young { &mut young } else { &mut old }.chunks.push(i);
            }
            for i in self.log.interiors.drain(..) {
                let is_young = i.0 as usize >= self.young.interiors;
                if is_young { &mut young } else { &mut old }
                    .interiors
                    .push(i);
            }
            for (queue, slots) in [
                (&mut self.pending_young, young),
                (&mut self.pending_old, old),
            ] {
                let batch = PendingBatch {
                    stamp: self.stamp,
                    grace,
                    slots,
                };
                enqueue(queue, &mut self.spare, batch);
            }
        }
        self.reclaim(arena);
    }

    /// Free every pending batch no reader can reach.
    fn reclaim(&mut self, arena: &Arena) {
        if self.pending_young.is_empty() && self.pending_old.is_empty() {
            return;
        }
        let oldest = self.held.oldest().map_or(self.latest, Commit::epoch);
        // Advance the gate only for a front batch nothing else holds.
        let young = self.pending_young.front().map(|b| b.grace);
        let old = self.pending_old.front();
        let old = old.filter(|b| b.stamp <= oldest).map(|b| b.grace);
        let Some(needed) = young.max(old) else {
            return;
        };
        let mut phase = arena.gate.phase();
        if phase < needed {
            phase = arena.gate.advance();
        }
        while let Some(b) = self.pending_young.pop_front_if(|b| b.grace <= phase) {
            self.free_batch(arena, b.slots);
        }
        while let Some(b) = self
            .pending_old
            .pop_front_if(|b| b.grace <= phase && b.stamp <= oldest)
        {
            self.free_batch(arena, b.slots);
        }
    }

    /// Thread a batch's slots onto the free lists.
    fn free_batch(&mut self, arena: &Arena, mut slots: Superseded) {
        for i in slots.chunks.drain(..) {
            // SAFETY: the batch cleared its grace, so no reader can observe
            // the slot; it is aligned and large enough for the link.
            unsafe {
                arena
                    .chunk_ptr(i)
                    .cast::<ChunkLink>()
                    .write(self.free_chunk)
            };
            self.free_chunk = Some(i);
            self.free.chunks += 1;
        }
        for i in slots.interiors.drain(..) {
            // SAFETY: as above, for the interior region.
            unsafe {
                arena
                    .interior_ptr(i)
                    .cast::<InteriorLink>()
                    .write(self.free_interior)
            };
            self.free_interior = Some(i);
            self.free.interiors += 1;
        }
        return_spare(&mut self.spare, slots);
    }

    pub(crate) fn stats(&self) -> RecycleStats {
        let queued = self.pending_young.iter().chain(&self.pending_old);
        RecycleStats {
            free_chunks: self.free.chunks,
            free_interiors: self.free.interiors,
            pending: self.log.len() + queued.map(|b| b.slots.len()).sum::<usize>(),
        }
    }
}

/// What a free slot stores in place of a node: the next one on its list.
type ChunkLink = Option<ChunkIdx>;
type InteriorLink = Option<InteriorIdx>;
const _: () = assert!(size_of::<ChunkLink>() <= CHUNK_SLOT);
const _: () = assert!(size_of::<InteriorLink>() <= INTERIOR_SLOT);

/// Keep a drained batch's buffers, or drop them once the pool is full.
fn return_spare(spare: &mut Vec<Superseded>, slots: Superseded) {
    debug_assert_eq!(slots.len(), 0);
    if spare.len() < SPARE_BATCHES {
        spare.push(slots);
    }
}

/// Queue `batch`, folding it into the queue's newest batch while the merge
/// stays within [`COALESCE_SLOTS`]. Stamps and phases are nondecreasing
/// across calls, so the merged batch's requirement is the incoming one.
fn enqueue(
    queue: &mut VecDeque<PendingBatch>,
    spare: &mut Vec<Superseded>,
    mut batch: PendingBatch,
) {
    if batch.slots.len() == 0 {
        return return_spare(spare, batch.slots);
    }
    match queue.back_mut() {
        Some(back) if back.slots.len() + batch.slots.len() <= COALESCE_SLOTS => {
            back.slots.append(&mut batch.slots);
            back.stamp = batch.stamp;
            back.grace = batch.grace;
            return_spare(spare, batch.slots);
        }
        _ => queue.push_back(batch),
    }
}

/// One update in progress: the slots set aside for it, and the ones it
/// replaces. Dropped without [`publish`](Self::publish), it retires nothing,
/// and slots it did not use are still free.
#[must_use]
pub(crate) struct Reservation<'r> {
    arena: &'r Arena,
    rec: &'r mut Recycler,
    left: Slots,
    /// Length of the recycler's log without this update's notes.
    published: Slots,
}

impl Reservation<'_> {
    pub(crate) fn arena(&self) -> &Arena {
        self.arena
    }

    pub(crate) fn is_used_up(&self) -> bool {
        self.left == Slots::default()
    }

    /// Note that the new tree does not contain chunk `i`.
    #[inline]
    pub(crate) fn replaces_chunk(&mut self, i: ChunkIdx) {
        self.rec.log.chunks.push(i);
    }

    /// Note that the new tree does not contain interior `i`.
    #[inline]
    pub(crate) fn replaces_interior(&mut self, i: InteriorIdx) {
        self.rec.log.interiors.push(i);
    }

    /// Publish `root` in `slot`, which unpublishes every replaced slot.
    #[inline]
    pub(crate) fn publish(mut self, slot: &RootSlot, root: Root) {
        slot.store(root);
        self.published = self.rec.log.lens();
        let mark = RETIRE_LOG_CAP - RETIRE_LOG_HEADROOM;
        if self.published.chunks >= mark || self.published.interiors >= mark {
            self.rec.flush(self.arena);
            self.published = Slots::default();
        }
    }
}

impl Drop for Reservation<'_> {
    #[inline]
    fn drop(&mut self) {
        self.rec.log.truncate(self.published);
    }
}

/// An update that outgrows its reservation is a costing bug. Checked in
/// release: past it, two nodes could share a slot.
const OVERDRAWN: &str = "update outgrew its slot reservation";

impl SlotSink for Reservation<'_> {
    #[inline]
    fn put_chunk(&mut self, c: Chunk) -> ChunkIdx {
        self.left.chunks = self.left.chunks.checked_sub(1).expect(OVERDRAWN);
        let slot = if let Some(i) = self.rec.free_chunk {
            // SAFETY: a free slot holds the link `free_batch` wrote.
            self.rec.free_chunk = unsafe { self.arena.chunk_ptr(i).cast::<ChunkLink>().read() };
            self.rec.free.chunks -= 1;
            i
        } else {
            let low = &self.arena.cursors.0.0;
            let at = low.load(Ordering::Relaxed);
            low.store(at + CHUNK_SLOT, Ordering::Relaxed);
            ChunkIdx((at / CHUNK_SLOT) as u32)
        };
        // SAFETY: the slot is unobservable, aligned, and exactly one chunk.
        unsafe { self.arena.chunk_ptr(slot).write(c) };
        slot
    }

    #[inline]
    fn put_interior(&mut self, n: Interior) -> InteriorIdx {
        self.left.interiors = self.left.interiors.checked_sub(1).expect(OVERDRAWN);
        let slot = if let Some(i) = self.rec.free_interior {
            // SAFETY: a free slot holds the link `free_batch` wrote.
            self.rec.free_interior =
                unsafe { self.arena.interior_ptr(i).cast::<InteriorLink>().read() };
            self.rec.free.interiors -= 1;
            i
        } else {
            let high = &self.arena.cursors.0.1;
            let at = high.load(Ordering::Relaxed) - INTERIOR_SLOT;
            high.store(at, Ordering::Relaxed);
            InteriorIdx(((self.arena.capacity() - at) / INTERIOR_SLOT - 1) as u32)
        };
        // SAFETY: the slot is unobservable, aligned, and exactly one node.
        unsafe { self.arena.interior_ptr(slot).write(n) };
        slot
    }
}

/// Private slot range of one compaction thread. Writes are plain: the range
/// is disjoint from every other thread's by the [`Arena::region`] contract.
pub(crate) struct RegionWriter<'a> {
    arena: &'a Arena,
    next: Slots,
    end: Slots,
}

impl SlotSink for RegionWriter<'_> {
    #[inline]
    fn put_chunk(&mut self, c: Chunk) -> ChunkIdx {
        assert!(self.next.chunks < self.end.chunks, "{OVERDRAWN}");
        let slot = ChunkIdx(self.next.chunks as u32);
        self.next.chunks += 1;
        // SAFETY: the slot is inside this thread's exclusive region.
        unsafe { self.arena.chunk_ptr(slot).write(c) };
        slot
    }

    #[inline]
    fn put_interior(&mut self, n: Interior) -> InteriorIdx {
        assert!(self.next.interiors < self.end.interiors, "{OVERDRAWN}");
        let slot = InteriorIdx(self.next.interiors as u32);
        self.next.interiors += 1;
        // SAFETY: the slot is inside this thread's exclusive region.
        unsafe { self.arena.interior_ptr(slot).write(n) };
        slot
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::latest::Latest;
    use std::sync::Arc;

    const CHUNK: Slots = Slots {
        chunks: 1,
        interiors: 0,
    };

    /// An update that only drops `slots`.
    fn replace<'r>(rec: &'r mut Recycler, arena: &'r Arena, slots: &[ChunkIdx]) -> Reservation<'r> {
        let plan = Plan {
            balanced: Slots::default(),
            unbalanced: None,
        };
        let (_, mut update) = rec.reserve(arena, plan).unwrap();
        slots.iter().for_each(|&i| update.replaces_chunk(i));
        update
    }

    /// An arena with its recycler and a commit chain, driven slot by slot.
    struct World {
        arena: Arena,
        rec: Recycler,
        latest: Latest<Commit>,
        slot: RootSlot,
    }

    impl World {
        fn new(capacity: usize) -> Self {
            let arena = Arena::new(capacity);
            let mut rec = Recycler::new(Epoch::ZERO);
            rec.begin(&arena, Epoch::ZERO);
            Self {
                arena,
                rec,
                latest: Latest::new(Commit::empty(1, Epoch::ZERO)),
                slot: RootSlot::new(Root::EMPTY),
            }
        }

        fn take(&mut self, chunks: usize) -> Option<Vec<ChunkIdx>> {
            let slots = Slots {
                chunks,
                interiors: 0,
            };
            let plan = Plan {
                balanced: slots,
                unbalanced: None,
            };
            let (_, mut space) = self.rec.reserve(&self.arena, plan)?;
            Some(
                (0..chunks)
                    .map(|_| space.put_chunk(Chunk::empty()))
                    .collect(),
            )
        }

        /// Retire `slots`, as if publishing a root that replaced them.
        fn retire(&mut self, slots: &[ChunkIdx]) {
            replace(&mut self.rec, &self.arena, slots).publish(&self.slot, Root::EMPTY);
            self.rec.flush(&self.arena);
        }

        /// Commit the open guard and start the next.
        fn commit(&mut self) {
            let epoch = self.latest.publish(&mut self.rec.held, |c| {
                c.epoch = c.epoch.next();
                c.epoch
            });
            self.rec.committed(epoch);
            self.rec.flush(&self.arena);
            self.rec.begin(&self.arena, epoch);
        }

        fn free(&self) -> usize {
            self.rec.stats().free_chunks
        }
    }

    #[test]
    fn regions_grow_from_both_ends() {
        let arena = Arena::new(4096);
        let mut rec = Recycler::new(Epoch::ZERO);
        assert_eq!(arena.used(), 0);
        let slots = Slots {
            chunks: 2,
            interiors: 2,
        };
        let plan = Plan {
            balanced: slots,
            unbalanced: None,
        };
        let (_, mut space) = rec.reserve(&arena, plan).unwrap();
        let c0 = space.put_chunk(Chunk::from_sorted(&[10, 20, 30]));
        let c1 = space.put_chunk(Chunk::from_sorted(&[40]));
        let node = Interior {
            left: c0.into(),
            right: c1.into(),
            count: 4,
            split_key: 40,
        };
        let i0 = space.put_interior(node);
        let i1 = space.put_interior(node);
        assert!(space.is_used_up());
        assert_eq!((c0, c1), (ChunkIdx(0), ChunkIdx(1)));
        assert_eq!((i0, i1), (InteriorIdx(0), InteriorIdx(1)));
        assert_eq!(arena.used(), slots.bytes());
        assert_eq!(arena.chunk(c0).as_slice(), &[10, 20, 30]);
        assert_eq!(arena.interior(i1).split_key, 40);
        assert!(arena.interior_ptr(i0) > arena.interior_ptr(i1));
    }

    #[test]
    fn a_refused_reservation_takes_nothing() {
        let mut w = World::new(4 * CHUNK_SLOT);
        assert!(w.take(5).is_none());
        assert_eq!(w.arena.used(), 0);
        assert_eq!(w.take(4).unwrap().len(), 4);
        assert!(w.take(1).is_none());
    }

    #[test]
    fn an_unused_reservation_takes_nothing() {
        let mut w = World::new(4 * CHUNK_SLOT);
        let plan = Plan {
            balanced: CHUNK,
            unbalanced: None,
        };
        drop(w.rec.reserve(&w.arena, plan));
        assert_eq!(w.arena.used(), 0);
    }

    #[test]
    fn an_abandoned_update_retires_nothing() {
        let mut w = World::new(4 * CHUNK_SLOT);
        let slots = w.take(3).unwrap();
        // Something published earlier is waiting in the log.
        replace(&mut w.rec, &w.arena, &slots[..1]).publish(&w.slot, Root::EMPTY);
        drop(replace(&mut w.rec, &w.arena, &slots[1..]));
        w.rec.flush(&w.arena);
        assert_eq!(w.take(1).unwrap(), slots[..1]);
        assert_eq!(w.rec.stats().pending + w.free(), 0);
    }

    #[test]
    fn the_smaller_option_is_a_last_resort() {
        let mut w = World::new(2 * CHUNK_SLOT);
        let slots = w.take(2).unwrap();
        let plan = Plan {
            balanced: Slots {
                chunks: 2,
                interiors: 0,
            },
            unbalanced: Some(CHUNK),
        };
        assert!(w.rec.reserve(&w.arena, plan).is_none());
        w.retire(&slots[..1]);
        let (mode, _) = w.rec.reserve(&w.arena, plan).unwrap();
        assert_eq!(mode, Mode::Unbalanced);
        w.retire(&slots[1..]);
        let (mode, _) = w.rec.reserve(&w.arena, plan).unwrap();
        assert_eq!(mode, Mode::Balanced);
    }

    #[test]
    #[should_panic(expected = "outgrew its slot reservation")]
    fn overdrawing_a_reservation_panics() {
        let mut w = World::new(4096);
        let plan = Plan {
            balanced: CHUNK,
            unbalanced: None,
        };
        let (_, mut space) = w.rec.reserve(&w.arena, plan).unwrap();
        space.put_chunk(Chunk::empty());
        space.put_chunk(Chunk::empty());
    }

    #[test]
    fn retired_slots_are_reused_last_in_first_out() {
        let mut w = World::new(4096);
        let slots = w.take(2).unwrap();
        w.retire(&slots);
        assert_eq!(w.free(), 2);
        assert_eq!(w.take(2).unwrap(), [slots[1], slots[0]]);
        assert_eq!(w.free(), 0);
        assert_eq!(w.arena.used(), 2 * CHUNK_SLOT);
    }

    #[test]
    fn a_gated_reader_blocks_reuse_until_it_leaves() {
        let mut w = World::new(4096);
        let slots = w.take(1).unwrap();
        // Many guards share a stripe; none may stand in for another.
        let arena = std::mem::replace(&mut w.arena, Arena::new(64));
        let guards: Vec<_> = (0..40).map(|_| arena.read_guard()).collect();
        replace(&mut w.rec, &arena, &slots).publish(&w.slot, Root::EMPTY);
        for _ in 0..100 {
            drop(arena.read_guard());
            w.rec.flush(&arena);
        }
        let stats = w.rec.stats();
        assert_eq!((stats.free_chunks, stats.pending), (0, 1));
        drop(guards);
        w.rec.flush(&arena);
        assert_eq!(w.free(), 1);
    }

    #[test]
    fn a_reader_entering_later_does_not_block() {
        let mut w = World::new(4096);
        let slots = w.take(1).unwrap();
        w.retire(&slots);
        let _guard = w.arena.gate.enter();
        assert_eq!(w.free(), 1);
    }

    #[test]
    fn committed_slots_outlive_every_commit_that_reaches_them() {
        let mut w = World::new(4096);
        let slots = w.take(1).unwrap();
        w.commit();
        // The newest commit reaches the slot until the next one is out.
        w.retire(&slots);
        assert_eq!(w.free(), 0);
        let reader = w.latest.get();
        let clone = Arc::clone(&reader);
        w.commit();
        drop(reader);
        w.rec.flush(&w.arena);
        assert_eq!(w.free(), 0, "the clone still holds the old commit");
        drop(clone);
        w.rec.flush(&w.arena);
        assert_eq!(w.free(), 1);
    }

    #[test]
    fn a_reader_of_a_newer_commit_does_not_block() {
        let mut w = World::new(4096);
        let slots = w.take(1).unwrap();
        w.commit();
        w.retire(&slots);
        w.commit();
        let _reader = w.latest.get();
        w.commit();
        assert_eq!(w.free(), 1);
    }

    #[test]
    fn slots_no_commit_ever_reached_need_only_the_gate() {
        let mut w = World::new(4096);
        w.commit();
        let _reader = w.latest.get();
        w.commit();
        let slots = w.take(1).unwrap();
        w.retire(&slots);
        assert_eq!(w.free(), 1);
    }

    #[test]
    fn small_retirements_coalesce_under_a_held_commit() {
        let mut w = World::new(1 << 20);
        let slots = w.take(3000).unwrap();
        w.commit();
        let reader = w.latest.get();
        for s in &slots {
            w.retire(&[*s]);
            w.commit();
        }
        assert_eq!(w.rec.pending_old.len(), 1, "one-slot batches must merge");
        assert_eq!(w.rec.stats().pending, slots.len());
        drop(reader);
        w.rec.flush(&w.arena);
        assert_eq!(w.free(), slots.len());
    }

    #[test]
    fn capacity_rounds_down_to_an_aligned_interior_slot() {
        let arena = Arena::new(1001);
        assert_eq!(arena.capacity(), 992);
        assert_eq!(arena.interior_ptr(InteriorIdx(0)).addr() % INTERIOR_SLOT, 0);
    }

    #[test]
    #[should_panic(expected = "Arena capacity must be > 0")]
    fn zero_capacity_panics() {
        let _ = Arena::new(0);
    }

    #[test]
    #[should_panic(expected = "exceeds MAX_CAPACITY")]
    fn over_max_capacity_panics() {
        // The assert fires before any allocation happens.
        let _ = Arena::new(Arena::MAX_CAPACITY + 1);
    }
}
