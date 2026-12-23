//! K5.1 persistent work-ring kernel and host producer.
//!
//! One long-lived CTA drains a ring of [`PersistentWork`] entries until the
//! host stops it. Three warps specialize into fetch / transform / compute
//! roles over shared queues so the next ring claim overlaps in-flight local
//! work.
//!
//! The ring and its control words live in mapped pinned host memory. The
//! host posts with plain stores and reads progress with atomic loads, so no
//! CUDA call is ever queued behind the kernel, and none waits on the
//! per-buffer events cudarc attaches to device memory a kernel holds for its
//! whole run. The kernel runs on a stream of its own for the same reason: it
//! never finishes until stopped, so nothing else may queue behind it.

use crate::gpu::driver::MappedHost;
use cudarc::driver::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use std::mem::{ManuallyDrop, offset_of};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

pub(super) const KERNEL_SRC: &str = include_str!("persistent.cu");
const KERNEL_NAME: &str = "persistent_work_drain";

/// Work classes the persistent drain kernel recognizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum PersistentWorkKind {
    /// Validate a FeatureTable slot snapshot.
    Validate = 1,
    /// Gather a requested neighbor frontier.
    Gather = 2,
    /// Release a completed response entry.
    Complete = 3,
}

/// Fixed-size descriptor posted into the ring. Mirrors the CUDA struct.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct PersistentWork {
    /// Discriminator for the work payload ([`PersistentWorkKind`] as u32).
    pub kind: u32,
    /// Device pointer or opaque work identifier.
    pub payload: u64,
    /// Number of rows/items addressed by `payload`.
    pub len: u32,
}

const _: () = assert!(size_of::<PersistentWork>() == 24);
const _: () = assert!(offset_of!(PersistentWork, payload) == 8);
const _: () = assert!(offset_of!(PersistentWork, len) == 16);

impl PersistentWork {
    /// Build a work item from a typed kind.
    #[must_use]
    pub const fn new(kind: PersistentWorkKind, payload: u64, len: u32) -> Self {
        Self {
            kind: kind as u32,
            payload,
            len,
        }
    }
}

/// Control words shared with the kernel. Mirrors `PersistentControl` in
/// persistent.cu.
#[repr(C)]
struct PersistentControl {
    /// Host → device: items posted.
    tail: AtomicU32,
    /// Host → device: nonzero once posting has ended.
    stop: AtomicU32,
    /// Device → host: items claimed; slots below it are free to reuse.
    head: AtomicU32,
    _pad: u32,
    /// Device → host: items finished.
    completed: AtomicU64,
}

const _: () = assert!(size_of::<PersistentControl>() == 24);
const _: () = assert!(offset_of!(PersistentControl, head) == 8);
const _: () = assert!(offset_of!(PersistentControl, completed) == 16);

/// Bytes ahead of the ring, keeping the control words off the ring's cache
/// lines.
const CONTROL_BYTES: usize = 128;
const _: () = assert!(size_of::<PersistentControl>() <= CONTROL_BYTES);
const _: () = assert!(CONTROL_BYTES.is_multiple_of(align_of::<PersistentWork>()));

/// Host-mapped memory: the control block, then the ring.
struct MappedRing {
    memory: MappedHost,
    capacity: u32,
}

impl MappedRing {
    fn new(ctx: &Arc<CudaContext>, capacity: u32) -> Result<Self, Box<dyn std::error::Error>> {
        let bytes = (capacity as usize)
            .checked_mul(size_of::<PersistentWork>())
            .and_then(|ring| ring.checked_add(CONTROL_BYTES))
            .ok_or("persistent ring size overflows")?;
        // All-zero is nothing posted, not stopped.
        let memory = MappedHost::zeroed(ctx, bytes)?;
        Ok(Self { memory, capacity })
    }

    fn control(&self) -> &PersistentControl {
        // SAFETY: the allocation starts with CONTROL_BYTES >= the control
        // block, page-aligned and zero-initialized; its fields are atomics
        // (or never read), so sharing it with the device is sound.
        unsafe { self.memory.host().cast::<PersistentControl>().as_ref() }
    }

    fn slot(&self, index: u32) -> *mut PersistentWork {
        let offset =
            CONTROL_BYTES + (index & (self.capacity - 1)) as usize * size_of::<PersistentWork>();
        // SAFETY: the masked index is below `capacity`, so the entry lies in
        // the ring; CONTROL_BYTES keeps entries aligned.
        unsafe { self.memory.host().as_ptr().add(offset).cast() }
    }
}

/// What a running kernel depends on: its code and the memory it polls.
struct Resident {
    func: CudaFunction,
    ring: MappedRing,
}

/// Host-side controller for a draining persistent kernel, which runs for as
/// long as this value lives: [`Self::launch`] starts it,
/// [`Self::stop_and_join`] or a drop ends it.
pub struct PersistentWorker {
    stream: Arc<CudaStream>,
    host_tail: u32,
    /// Dropped by hand once `Drop::drop` has joined the kernel.
    resident: ManuallyDrop<Resident>,
}

impl PersistentWorker {
    /// Compile the drain kernel and start it on a stream of its own over a
    /// power-of-two ring of `capacity` entries.
    pub fn launch(
        ctx: &Arc<CudaContext>,
        capacity: u32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if capacity == 0 || !capacity.is_power_of_two() || i32::try_from(capacity).is_err() {
            return Err("persistent ring capacity must be a power of two below 2^31".into());
        }
        // Built first: whatever happens to the launch, the drop below joins
        // the stream before anything the kernel uses goes away.
        let worker = Self {
            stream: ctx.new_stream()?,
            host_tail: 0,
            resident: ManuallyDrop::new(Resident {
                func: super::load_unit(ctx, KERNEL_SRC)?.load_function(KERNEL_NAME)?,
                ring: MappedRing::new(ctx, capacity)?,
            }),
        };
        let control = worker.resident.ring.memory.device();
        let ring = control + CONTROL_BYTES as u64;
        let capacity = capacity as i32;
        // SAFETY: arguments match persistent.cu; the mapped allocation
        // outlives the kernel (joined before the ring drops).
        unsafe {
            worker
                .stream
                .launch_builder(&worker.resident.func)
                .arg(&control)
                .arg(&ring)
                .arg(&capacity)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    // Three specialized warps: fetch / transform / compute.
                    block_dim: (96, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(worker)
    }

    /// Post one work item. Returns `false` if the ring is full.
    pub fn post(&mut self, work: PersistentWork) -> bool {
        let ring = &self.resident.ring;
        let control = ring.control();
        // Acquire pairs with the kernel's release after copying an entry
        // out, so a slot below `head` is safe to overwrite.
        let claimed = control.head.load(Ordering::Acquire);
        if self.host_tail.wrapping_sub(claimed) >= ring.capacity {
            return false;
        }
        // SAFETY: the slot is inside the ring and not yet published (or
        // already claimed), so the kernel is not reading it.
        unsafe { ring.slot(self.host_tail).write_volatile(work) };
        self.host_tail = self.host_tail.wrapping_add(1);
        aether_mem::dma_release_fence();
        control.tail.store(self.host_tail, Ordering::Release);
        true
    }

    /// Items the kernel has finished so far.
    #[must_use]
    pub fn completed(&self) -> u64 {
        let control = self.resident.ring.control();
        control.completed.load(Ordering::Acquire)
    }

    /// Let the kernel drain everything posted and wait for it to exit.
    /// Returns the number of items completed.
    pub fn stop_and_join(self) -> Result<u64, Box<dyn std::error::Error>> {
        self.join()?;
        Ok(self.completed())
    }

    fn join(&self) -> Result<(), cudarc::driver::DriverError> {
        aether_mem::dma_release_fence();
        let control = self.resident.ring.control();
        control.stop.store(1, Ordering::Release);
        self.stream.synchronize()
    }
}

impl Drop for PersistentWorker {
    fn drop(&mut self) {
        if let Err(e) = self.join() {
            // The kernel may still be running; pulling its code or its ring
            // out from under it is worse than leaking them.
            tracing::error!(error = %e, "persistent worker join failed; leaking its memory");
            return;
        }
        // SAFETY: the kernel has exited or never started, so nothing uses
        // these; they are dropped exactly once, here.
        unsafe { ManuallyDrop::drop(&mut self.resident) };
    }
}

// TODO(HARDWARE): prove forward progress under concurrent RDMA producers,
// SM preemption/MPS, and multi-warp specialization on a real GPU.
