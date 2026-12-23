//! io_uring utilities: ring setup, thread ownership and batch reads.
//!
//! [`open_ring`] is where every store gets its rings. They submit from the
//! thread that reads, unless the deployment opted into a kernel poller with
//! `AETHERGRAPH_SQPOLL=1` or `AETHERGRAPH_SQPOLL_CPU=<cpu>` (see [`Poller`]).
//!
//! The aligned landing buffers O_DIRECT requires live in
//! [`crate::internal::aligned`].

#![cfg(target_os = "linux")]

use crate::internal::{aligned::AlignedBufferPool, device::ProvidedBufferRingSpec};
use anyhow::{Context, Result};
use io_uring::types::BufRingEntry;
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::fs::File;
use std::marker::PhantomData;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU16, Ordering};
use std::time::{Duration, Instant};
use tracing::{debug, trace, warn};

/// Default io_uring SQ/CQ depth.
///
/// Sized to comfortably hold the largest expected single-batch submission
/// (matches the typical RDMA QP send-WR cap). Smaller values (e.g. 256) make
/// `batch_read` thrash the slow-path overflow loop on every batch >SQ-depth,
/// triggering kernel-thread wakeups per push — measured 15× slower on
/// 1024-read batches. Override per-deployment if your workload knows it
/// never exceeds a smaller burst.
pub const DEFAULT_RING_ENTRIES: u32 = 4096;

/// Userspace-owned backing for an `IORING_REGISTER_PBUF_RING` registration.
///
/// The kernel reads the descriptor ring and writes into the landing slab until
/// its buffer group is unregistered, so this type stays owned by
/// [`UringHandle`] for the full registration lifetime.
struct ProvidedBufferRing {
    spec: ProvidedBufferRingSpec,
    ring: NonNull<BufRingEntry>,
    ring_layout: Layout,
    buf_len: u32,
    /// One contiguous allocation, split conceptually into `entries` buffers.
    /// Keeping it here proves every published address remains valid while the
    /// kernel can select this buffer group.
    buffers: Vec<u8>,
}

// SAFETY: The allocation addresses remain stable if this owner moves, and all
// access to the ring goes through `&mut UringHandle`; moving a handle to its
// owning lane thread therefore cannot introduce concurrent descriptor mutation.
unsafe impl Send for ProvidedBufferRing {}

impl ProvidedBufferRing {
    fn new(spec: ProvidedBufferRingSpec, buf_len: u32) -> Result<Self> {
        anyhow::ensure!(
            spec.entries_ok(),
            "provided-buffer ring entries must be a non-zero power of two, got {}",
            spec.entries
        );
        anyhow::ensure!(
            buf_len > 0,
            "provided-buffer ring buffer length must be non-zero"
        );

        let entries = usize::from(spec.entries);
        let ring_bytes = entries
            .checked_mul(std::mem::size_of::<BufRingEntry>())
            .context("provided-buffer ring size overflows usize")?;
        // SAFETY: `sysconf` has no Rust preconditions for this constant.
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        anyhow::ensure!(page_size > 0, "failed to determine system page size");
        let page_size = usize::try_from(page_size).context("system page size exceeds usize")?;
        let ring_layout = Layout::from_size_align(ring_bytes, page_size)
            .context("invalid provided-buffer ring allocation layout")?;
        // SAFETY: `ring_layout` has non-zero size and a valid power-of-two
        // alignment. The allocation is retained by `self` until drop.
        let ring = NonNull::new(unsafe { alloc_zeroed(ring_layout) })
            .context("failed to allocate page-aligned provided-buffer ring")?
            .cast::<BufRingEntry>();

        let buffer_bytes = entries
            .checked_mul(buf_len as usize)
            .context("provided-buffer landing slab size overflows usize")?;
        let mut buffers = vec![0u8; buffer_bytes];

        for bid in 0..spec.entries {
            let offset = usize::from(bid) * buf_len as usize;
            // SAFETY: `bid < entries`, so this points inside the allocated
            // descriptor ring.
            let entry_ptr = unsafe { ring.as_ptr().add(usize::from(bid)) };
            // SAFETY: `entry_ptr` is inside the allocation above and points
            // to an initialized, uniquely written descriptor slot.
            let entry = unsafe { &mut *entry_ptr };
            entry.set_addr(buffers.as_mut_ptr().wrapping_add(offset) as u64);
            entry.set_len(buf_len);
            entry.set_bid(bid);
        }
        // SAFETY: `ring` is page-aligned and initialized as a descriptor ring.
        // Atomic release publication makes all entry writes visible before the
        // kernel observes the new tail.
        let tail = unsafe { BufRingEntry::tail(ring.as_ptr()) }.cast::<AtomicU16>();
        // SAFETY: `tail` aliases the ring's properly aligned `u16` tail field.
        unsafe { &*tail }.store(spec.entries, Ordering::Release);

        Ok(Self {
            spec,
            ring,
            ring_layout,
            buf_len,
            buffers,
        })
    }

    fn register(&self, submitter: &io_uring::Submitter<'_>) -> Result<()> {
        // SAFETY: `self.ring` and its `entries` descriptors remain valid while
        // this object is held by `UringHandle`, which unregisters first.
        unsafe {
            submitter.register_buf_ring_with_flags(
                self.ring.as_ptr() as u64,
                self.spec.entries,
                self.spec.bgid,
                self.spec.flags,
            )
        }
        .context("failed to register provided-buffer ring")
    }

    /// The first `len` bytes of buffer `bid`.
    ///
    /// `bid` must be checked out: the kernel writes a published buffer.
    fn payload(&self, bid: u16, len: usize) -> &[u8] {
        let start = usize::from(bid) * self.buf_len as usize;
        &self.buffers[start..start + len]
    }

    /// Return checked-out buffer `bid` to the ring for the kernel to select.
    fn republish(&self, bid: u16) {
        debug_assert!(bid < self.spec.entries);
        let mask = self.spec.entries - 1;
        // SAFETY: `ring` is the live descriptor array.
        let tail_ptr = unsafe { BufRingEntry::tail(self.ring.as_ptr()) };
        // SAFETY: `tail` aliases the ring's properly aligned `u16` field.
        let tail_atom = unsafe { &*tail_ptr.cast::<AtomicU16>() };
        let tail = tail_atom.load(Ordering::Relaxed);
        let slot = usize::from(tail & mask);
        // SAFETY: `slot < entries` because of the mask.
        let entry_ptr = unsafe { self.ring.as_ptr().add(slot) };
        // SAFETY: `entry_ptr` points inside the descriptor ring.
        let entry = unsafe { &mut *entry_ptr };
        // Field by field: slot 0's reserved word is the ring tail.
        let offset = usize::from(bid) * self.buf_len as usize;
        entry.set_addr(self.buffers.as_ptr().wrapping_add(offset) as u64);
        entry.set_len(self.buf_len);
        entry.set_bid(bid);
        tail_atom.store(tail.wrapping_add(1), Ordering::Release);
    }
}

/// A completed [`UringHandle::read_buffer_select`]: the bytes read, in the
/// landing buffer the kernel picked. Dropping it hands the buffer back.
pub struct SelectedBuffer<'a> {
    ring: &'a ProvidedBufferRing,
    bid: u16,
    len: usize,
}

impl std::ops::Deref for SelectedBuffer<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.ring.payload(self.bid, self.len)
    }
}

impl Drop for SelectedBuffer<'_> {
    fn drop(&mut self) {
        self.ring.republish(self.bid);
    }
}

impl Drop for ProvidedBufferRing {
    fn drop(&mut self) {
        // SAFETY: this is the exact allocation and layout created in `new`.
        // `UringHandle` unregisters the ring before this field is dropped.
        unsafe { dealloc(self.ring.as_ptr().cast::<u8>(), self.ring_layout) };
    }
}

/// A file's O_DIRECT requirements: the offset/length alignment every read
/// must meet, and the alignment its landing memory must meet.
///
/// Probed once per file by [`Self::probe`] and never guessed low. A layout
/// that clears 512 bytes but not the device's real requirement (4096 on a
/// 4Kn drive) passes a static check and then fails every read with
/// `EINVAL`, so every source here is either what the kernel reports or an
/// upper bound on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectIoAlignment {
    offset: usize,
    memory: usize,
}

impl DirectIoAlignment {
    /// Alignment assumed when neither the kernel nor the block device
    /// reports one. No common device needs more.
    const CONSERVATIVE: usize = 4096;

    /// The requirements for `file`, from the most exact source available:
    ///
    /// 1. `statx(STATX_DIOALIGN)` (Linux 6.1+): what the kernel will check.
    /// 2. ext4 and XFS on a block device check the device's logical block
    ///    size, which sysfs publishes.
    /// 3. Otherwise the larger of 4096 and the file's `st_blksize`.
    pub fn probe(file: &File) -> Self {
        if let Some(reported) = Self::from_statx(file) {
            return reported;
        }
        if let Some(lbs) = block_fs_logical_block_size(file) {
            return Self {
                offset: lbs,
                memory: lbs.min(Self::CONSERVATIVE),
            };
        }
        use std::os::unix::fs::MetadataExt;
        let blksize = file
            .metadata()
            .ok()
            .and_then(|m| usize::try_from(m.blksize()).ok())
            .filter(|b| b.is_power_of_two() && *b <= 1 << 20)
            .unwrap_or(Self::CONSERVATIVE);
        let offset = blksize.max(Self::CONSERVATIVE);
        Self {
            offset,
            memory: Self::CONSERVATIVE,
        }
    }

    fn from_statx(file: &File) -> Option<Self> {
        let st = statx_dio(file)?;
        // Zero alignments mean the file cannot do O_DIRECT, which the open
        // itself then reports.
        let offset = st.stx_dio_offset_align as usize;
        let memory = st.stx_dio_mem_align as usize;
        (offset.is_power_of_two() && memory.is_power_of_two()).then_some(Self { offset, memory })
    }

    /// The file-offset and length alignment in bytes.
    pub fn bytes(self) -> usize {
        self.offset
    }
}

impl std::fmt::Display for DirectIoAlignment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}-byte", self.offset)
    }
}

/// `file`'s statx with its O_DIRECT alignments filled in, or `None` where
/// the kernel does not report them (`STATX_DIOALIGN`, Linux 6.1).
pub(crate) fn statx_dio(file: &File) -> Option<libc::statx> {
    // STATX_DIOALIGN, from <linux/stat.h>.
    const STATX_DIOALIGN: libc::c_uint = 0x0000_2000;
    // SAFETY: an all-zero statx is a valid out-parameter the kernel fills.
    let mut st: libc::statx = unsafe { std::mem::zeroed() };
    // SAFETY: `file` provides a live fd; with AT_EMPTY_PATH and an empty
    // path the fd itself is the target, and `st` is a valid out-pointer.
    let rc = unsafe {
        libc::statx(
            file.as_raw_fd(),
            c"".as_ptr(),
            libc::AT_EMPTY_PATH,
            STATX_DIOALIGN,
            &mut st,
        )
    };
    // A kernel that does not know the flag succeeds and leaves it clear in
    // the mask.
    (rc == 0 && st.stx_mask & STATX_DIOALIGN != 0).then_some(st)
}

/// Whether `file` lives on ext4 or XFS, which map file blocks straight onto
/// their block device and leave them there.
pub(crate) fn on_ext4_or_xfs(file: &File) -> bool {
    const EXT_SUPER_MAGIC: libc::c_long = 0xEF53;
    const XFS_SUPER_MAGIC: libc::c_long = 0x5846_5342;

    // SAFETY: an all-zero statfs is a valid out-parameter the kernel fills.
    let mut fs: libc::statfs = unsafe { std::mem::zeroed() };
    // SAFETY: `file` is a live fd and `fs` a valid out-pointer.
    if unsafe { libc::fstatfs(file.as_raw_fd(), &mut fs) } != 0 {
        return false;
    }
    #[allow(clippy::unnecessary_cast)] // f_type's width differs by target.
    let fs_type = fs.f_type as libc::c_long;
    fs_type == EXT_SUPER_MAGIC || fs_type == XFS_SUPER_MAGIC
}

/// The logical block size ext4 or XFS checks O_DIRECT reads against: the
/// block device's, from sysfs. `None` for any other filesystem or a device
/// sysfs does not describe.
fn block_fs_logical_block_size(file: &File) -> Option<usize> {
    use std::os::unix::fs::MetadataExt;
    if !on_ext4_or_xfs(file) {
        return None;
    }
    let dev = file.metadata().ok()?.dev();
    let dir = std::fs::canonicalize(format!(
        "/sys/dev/block/{}:{}",
        libc::major(dev),
        libc::minor(dev)
    ))
    .ok()?;
    // A partition has no queue of its own; its disk's applies.
    let disk = if dir.join("partition").exists() {
        dir.parent()?.to_path_buf()
    } else {
        dir
    };
    let lbs: usize = std::fs::read_to_string(disk.join("queue/logical_block_size"))
        .ok()?
        .trim()
        .parse()
        .ok()?;
    (lbs >= 512 && lbs.is_power_of_two()).then_some(lbs)
}

/// Check if a feature file layout is compatible with O_DIRECT.
///
/// O_DIRECT requires both buffer and file offset alignment. For feature
/// files this means `features_start_offset` and `feature_size` must both be
/// multiples of the device's offset alignment, and the landing buffers'
/// alignment ([`DIRECT_IO_ALIGNMENT`](crate::internal::aligned::DIRECT_IO_ALIGNMENT))
/// must satisfy its memory alignment; otherwise reads fail with `EINVAL`.
pub fn is_layout_direct_io_compatible_with(
    features_start_offset: u64,
    feature_size: usize,
    alignment: DirectIoAlignment,
) -> bool {
    alignment.memory <= crate::internal::aligned::DIRECT_IO_ALIGNMENT
        && features_start_offset.is_multiple_of(alignment.offset as u64)
        && feature_size.is_multiple_of(alignment.offset)
}

/// Proof that a file is open with O_DIRECT — the only kind of file an
/// IOPOLL ring can serve. Read from the fd's own status flags, so it
/// cannot disagree with how the file was actually opened.
#[derive(Clone, Copy)]
pub struct DirectFile<'a>(std::marker::PhantomData<&'a File>);

impl<'a> DirectFile<'a> {
    /// `Some` when `file` was opened with O_DIRECT.
    pub fn of(file: &'a File) -> Option<Self> {
        // SAFETY: F_GETFL on a live fd takes no argument.
        let flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFL) };
        (flags >= 0 && flags & libc::O_DIRECT != 0).then_some(Self(std::marker::PhantomData))
    }
}

/// Open a file with O_DIRECT for use with io_uring IOPOLL.
///
/// O_DIRECT bypasses the page cache, allowing IOPOLL to poll the NVMe
/// device directly for completions instead of waiting for interrupts.
///
/// # Requirements
/// - All reads must use aligned buffers (see `AlignedBuffer`)
/// - Read offsets should ideally be aligned (though many filesystems relax this)
pub fn open_direct(path: impl AsRef<Path>) -> Result<File> {
    let path = path.as_ref();

    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
        .with_context(|| format!("failed to open {} with O_DIRECT", path.display()))
}

/// Try to open with O_DIRECT, fall back to regular open if unsupported.
///
/// Some filesystems (tmpfs, some network FS) don't support O_DIRECT.
/// This function tries O_DIRECT first and falls back gracefully.
///
/// Returns (File, bool) where the bool indicates if O_DIRECT succeeded.
pub fn open_direct_or_fallback(path: impl AsRef<Path>) -> Result<(File, bool)> {
    let path = path.as_ref();

    match open_direct(path) {
        Ok(file) => {
            debug!("Opened {} with O_DIRECT", path.display());
            Ok((file, true))
        }
        Err(e) => {
            // Check if it's EINVAL (O_DIRECT not supported)
            let is_unsupported = e
                .downcast_ref::<std::io::Error>()
                .map(|io_err| io_err.raw_os_error() == Some(libc::EINVAL))
                .unwrap_or(false);

            if is_unsupported {
                warn!(
                    "O_DIRECT not supported for {}, falling back to buffered I/O",
                    path.display()
                );
                let file = File::open(path)
                    .with_context(|| format!("failed to open {}", path.display()))?;
                Ok((file, false))
            } else {
                Err(e)
            }
        }
    }
}

/// One ring plus its reusable landing buffers.
///
/// The landing buffers live with the ring on its thread, so per-batch
/// buffer setup amortizes to steady state: a batch lands in the previous
/// batch's allocation, and buffers only grow when a larger batch arrives.
pub struct UringLane {
    pub handle: UringHandle<OneThread>,
    /// Reusable O_DIRECT landing slots.
    pool: Option<AlignedBufferPool>,
    /// Reusable buffered-I/O landing bytes, stored as `f32` lanes so the
    /// region is `f32`-aligned by construction and a decoded batch can be
    /// read back as `[f32]` without a runtime alignment check.
    scratch: Vec<f32>,
    /// This lane's NVMe passthrough reader, opened on first use.
    #[cfg(feature = "nvme-passthru")]
    nvme: NvmeSlot,
}

/// A lane's passthrough reader: not yet tried, open, or refused.
#[cfg(feature = "nvme-passthru")]
enum NvmeSlot {
    Untried,
    Open(Box<crate::internal::nvme::NvmeReader>),
    Unavailable,
}

impl UringLane {
    pub fn new(handle: UringHandle<OneThread>) -> Self {
        Self {
            handle,
            pool: None,
            scratch: Vec::new(),
            #[cfg(feature = "nvme-passthru")]
            nvme: NvmeSlot::Untried,
        }
    }

    /// This lane's passthrough reader for `target`, opened on the first
    /// call. `None` once opening has failed on this lane.
    #[cfg(feature = "nvme-passthru")]
    pub(crate) fn nvme_reader(
        &mut self,
        target: &crate::internal::nvme::NamespaceTarget,
    ) -> Option<&mut crate::internal::nvme::NvmeReader> {
        if matches!(self.nvme, NvmeSlot::Untried) {
            self.nvme = match crate::internal::nvme::NvmeReader::open(target) {
                Ok(reader) => NvmeSlot::Open(Box::new(reader)),
                Err(e) => {
                    debug!("NVMe passthrough reader unavailable on this lane: {e:#}");
                    NvmeSlot::Unavailable
                }
            };
        }
        match &mut self.nvme {
            NvmeSlot::Open(reader) => Some(reader),
            _ => None,
        }
    }

    /// The aligned pool, rebuilt only when the requested geometry outgrows
    /// the cached one.
    ///
    /// A (re)built pool's region is registered with the ring as a fixed
    /// buffer, so reads landing in it use `ReadFixed` — the kernel skips
    /// the per-op page pin/unpin cycle. Registration failure (typically
    /// the locked-memory rlimit) is non-fatal: reads fall back to plain
    /// `Read` on the same buffers.
    pub fn direct_pool(
        &mut self,
        num_slots: usize,
        slot_size: usize,
    ) -> Result<&mut AlignedBufferPool> {
        let rebuild = match &self.pool {
            Some(p) => p.num_slots() < num_slots || p.slot_size() < slot_size,
            None => true,
        };
        if rebuild {
            // The live registration references the allocation replaced
            // below; the kernel must let go of it before it frees.
            self.handle.unregister_buffer_region();
            let mut pool = AlignedBufferPool::try_new(num_slots, slot_size)?;
            // SAFETY: the region lives in `self.pool` beside the handle;
            // this method unregisters before every rebuild, and on drop
            // the handle (declared first) closes the ring before the pool
            // field frees.
            let registered = unsafe {
                self.handle
                    .register_buffer_region(pool.region_ptr(), pool.region_len())
            };
            if let Err(e) = registered {
                warn!("io_uring buffer registration failed ({e}); reads stay unregistered");
            }
            self.pool = Some(pool);
        }
        Ok(self.pool.as_mut().expect("pool populated above"))
    }

    /// The buffered-I/O scratch, grown (never shrunk) to `len` bytes.
    ///
    /// The `f32` backing store makes the returned bytes `f32`-aligned, so
    /// [`scratch_f32`](Self::scratch_f32) can view the same region after a
    /// read without a fallible cast.
    pub fn scratch(&mut self, len: usize) -> &mut [u8] {
        let lanes = len.div_ceil(std::mem::size_of::<f32>());
        if self.scratch.len() < lanes {
            self.scratch.resize(lanes, 0.0);
        }
        &mut bytemuck::cast_slice_mut::<f32, u8>(&mut self.scratch)[..len]
    }

    /// The first `lanes` values of the scratch, viewed as `f32`.
    ///
    /// Callers land a read through [`scratch`](Self::scratch) first; this
    /// reads back the same storage. `lanes` must not exceed the lane count
    /// backing that call.
    pub fn scratch_f32(&self, lanes: usize) -> &[f32] {
        &self.scratch[..lanes]
    }
}

/// Whether rings get a kernel thread that polls their submission queue
/// (SQPOLL, and IOPOLL on an O_DIRECT file), and which CPU it is pinned to.
///
/// Off by default. A poller spares the reading thread its `io_uring_enter`
/// calls, which can shorten a batch that arrives after a pause, but it keeps
/// a core spinning through pauses of up to [`POLLER_IDLE_MS`], and slows
/// batches that follow each other closely. Every ring gets its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Poller {
    Off,
    On { cpu: Option<u32> },
}

/// How long a poller spins without work before it sleeps.
const POLLER_IDLE_MS: u32 = 1000;

impl Poller {
    /// The process's choice, read once from `AETHERGRAPH_SQPOLL` and
    /// `AETHERGRAPH_SQPOLL_CPU`.
    fn configured() -> Self {
        static POLLER: std::sync::OnceLock<Poller> = std::sync::OnceLock::new();
        *POLLER.get_or_init(|| {
            let var = |name| std::env::var(name).ok();
            Self::parse(
                var("AETHERGRAPH_SQPOLL").as_deref(),
                var("AETHERGRAPH_SQPOLL_CPU").as_deref(),
            )
        })
    }

    /// `enable` decides when given; otherwise naming a CPU is the opt-in.
    fn parse(enable: Option<&str>, cpu: Option<&str>) -> Self {
        let pinned = cpu.and_then(|v| match v.trim().parse() {
            Ok(cpu) => Some(cpu),
            Err(_) => {
                warn!("AETHERGRAPH_SQPOLL_CPU={v} is not a CPU number; ignored");
                None
            }
        });
        match enable.map(str::trim) {
            Some("1") => Self::On { cpu: pinned },
            Some("0" | "") => Self::Off,
            Some(other) => {
                warn!("AETHERGRAPH_SQPOLL={other} is neither 0 nor 1; no kernel poller");
                Self::Off
            }
            None => pinned.map_or(Self::Off, |cpu| Self::On { cpu: Some(cpu) }),
        }
    }

    fn cpu(self) -> Option<u32> {
        match self {
            Self::Off => None,
            Self::On { cpu } => cpu,
        }
    }
}

/// Build a ring with no kernel poller, taking the modern setup flags the
/// running kernel supports.
///
/// Two of them apply to a batch submitter like [`batch_read`] whatever the
/// threading, and neither constrains which thread submits:
///
/// - `COOP_TASKRUN` (5.19) lets the kernel run completion task-work when
///   the submitting task next enters the kernel, instead of driving it with
///   an IPI. A batch that submits and then waits is already about to enter,
///   so the interrupt buys nothing and costs both cores a round trip.
/// - `SUBMIT_ALL` (5.18) keeps submitting the rest of a batch after one SQE
///   is rejected, rather than stopping at the first. `batch_read` already
///   records the first error and drains everything it submitted, so
///   partial-submit is the behaviour it wants.
///
/// `DEFER_TASKRUN` (6.1) is the bigger win and the reason [`RingPool`]
/// exists. It stops the kernel running completion work at arbitrary points
/// and defers it to the next `io_uring_enter` with `GETEVENTS` — exactly
/// the submit-then-wait shape of a batch gather. It requires
/// `SINGLE_ISSUER`, and both demand that every submission come from the
/// task that *created* the ring; the kernel refuses any other with `EEXIST`.
/// Pass `single_issuer = true` only for a [`UringHandle<OneThread>`], which
/// cannot leave that thread.
///
/// Each flag is dropped individually if the kernel rejects it, so an older
/// kernel loses only the flags it lacks.
///
/// Recent kernels charge a ring's queues, about 100 bytes an entry, to the
/// user's locked-memory limit along with every registered buffer. When that
/// runs short the ring gets shallower: it then takes more trips to fill the
/// device queue, where no ring at all would mean one read at a time.
fn build_plain_ring(
    entries: u32,
    single_issuer: bool,
) -> Result<(io_uring::IoUring, &'static str)> {
    /// A ring this shallow fits a limit of a few pages.
    const MIN_ENTRIES: u32 = 64;
    let mut depth = entries;
    loop {
        match build_plain_ring_of(depth, single_issuer) {
            Err(e) if e.raw_os_error() == Some(libc::ENOMEM) && depth > MIN_ENTRIES => {
                depth = (depth / 4).max(MIN_ENTRIES);
            }
            built => {
                if built.is_ok() && depth < entries {
                    warn!(
                        depth,
                        "locked-memory limit (ulimit -l) too low for a full io_uring; \
                         using a shallower one"
                    );
                }
                return built.context("failed to create io_uring");
            }
        }
    }
}

/// [`build_plain_ring`] at exactly `entries` deep.
fn build_plain_ring_of(
    entries: u32,
    single_issuer: bool,
) -> std::io::Result<(io_uring::IoUring, &'static str)> {
    // Most capable first; each attempt drops what the previous could not
    // get. The returned label names the rung actually reached, so a silent
    // fall to a lesser setup is observable rather than something that has
    // to be inferred from a benchmark that failed to improve.
    let attempts: &[&[&str]] = if single_issuer {
        &[
            &["single_issuer", "defer_taskrun", "submit_all"],
            &["single_issuer", "coop_taskrun", "submit_all"],
            &["coop_taskrun", "submit_all"],
            &["submit_all"],
            &[],
        ]
    } else {
        &[&["coop_taskrun", "submit_all"], &["submit_all"], &[]]
    };
    let mut last_err = None;
    for flags in attempts {
        let mut builder = io_uring::IoUring::builder();
        if flags.contains(&"single_issuer") {
            builder.setup_single_issuer();
        }
        // DEFER_TASKRUN subsumes the cooperative behaviour; they are not
        // combined.
        if flags.contains(&"defer_taskrun") {
            builder.setup_defer_taskrun();
        } else if flags.contains(&"coop_taskrun") {
            builder.setup_coop_taskrun();
        }
        if flags.contains(&"submit_all") {
            builder.setup_submit_all();
        }
        match builder.build(entries) {
            Ok(ring) => {
                let tier = ring_tier(flags);
                debug!(tier, ?flags, "io_uring initialized without a kernel poller");
                return Ok((ring, tier));
            }
            // No flag changes how much memory the queues take.
            Err(e) if e.raw_os_error() == Some(libc::ENOMEM) => return Err(e),
            Err(e) => last_err = Some(e),
        }
    }
    Err(last_err.unwrap_or_else(|| std::io::Error::other("io_uring setup failed")))
}

/// Name the rung a flag set corresponds to, for logging and assertions.
fn ring_tier(flags: &[&str]) -> &'static str {
    if flags.contains(&"defer_taskrun") {
        "deferred"
    } else if flags.contains(&"single_issuer") {
        "single-issuer"
    } else if flags.contains(&"coop_taskrun") {
        "cooperative"
    } else if flags.contains(&"submit_all") {
        "submit-all"
    } else {
        "plain"
    }
}

/// A job handed to a ring-owning thread.
type RingJob<T> = Box<dyn FnOnce(&mut T) + Send + 'static>;

/// Lane count for a store's ring pool: one per CPU, at most four.
pub fn default_lanes() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().clamp(1, 4))
}

/// A pool of rings, each owned outright by one thread.
///
/// Each lane is created *on* its own thread and never leaves it. Callers
/// send a closure and await its result, so single ownership is a property
/// of the structure rather than something re-established per call.
///
/// That property is what the ring setup depends on. `SINGLE_ISSUER`, and
/// `DEFER_TASKRUN` which requires it, both demand that every submission
/// come from the task that created the ring — see [`build_plain_ring`]. So
/// `T` need not be `Send`: it is built, used and dropped on its lane.
///
/// Owning the ring on a known thread also keeps the async caller off the
/// tokio blocking pool: awaiting a lane's reply occupies no blocking slot
/// for the length of a gather.
pub struct RingPool<T: 'static> {
    /// The one queue every lane takes jobs from: whichever lane is free
    /// serves next, and a dead lane simply stops taking. Declared before
    /// `_threads` so dropping the pool closes it before joining them.
    jobs: crossbeam_channel::Sender<RingJob<T>>,
    /// Lanes that came up.
    live: usize,
    _threads: LaneThreads,
}

/// A pool's threads, joined on drop: a lane owns its ring, so the join is
/// what guarantees no submission outlives the pool.
struct LaneThreads(Vec<std::thread::JoinHandle<()>>);

impl Drop for LaneThreads {
    fn drop(&mut self) {
        for handle in self.0.drain(..) {
            let _ = handle.join();
        }
    }
}

impl<T: 'static> RingPool<T> {
    /// Spawn `lanes` threads, each building its own `T` with `make`.
    ///
    /// `make` runs on the lane thread, which is the whole point: a ring
    /// built here is submitted to only by this thread for its lifetime.
    /// Lanes whose `make` returns `None` never join the pool; `None`
    /// overall means not one came up.
    pub fn new<F>(lanes: usize, name: &str, make: F) -> Option<Self>
    where
        F: Fn(usize) -> Option<T> + Send + Clone + 'static,
    {
        let (jobs, queue) = crossbeam_channel::unbounded::<RingJob<T>>();
        let (ready_tx, ready_rx) = crossbeam_channel::bounded::<()>(lanes);
        let mut threads = Vec::with_capacity(lanes);

        for idx in 0..lanes {
            let queue = queue.clone();
            let make = make.clone();
            let ready_tx = ready_tx.clone();
            let spawned = std::thread::Builder::new()
                .name(format!("{name}-{idx}"))
                .spawn(move || {
                    let Some(mut resource) = make(idx) else {
                        trace!("ring lane {idx} did not initialize");
                        return;
                    };
                    let _ = ready_tx.send(());
                    drop(ready_tx);
                    // Ends when the sender is dropped, i.e. on pool drop.
                    while let Ok(job) = queue.recv() {
                        job(&mut resource);
                    }
                });
            match spawned {
                Ok(handle) => threads.push(handle),
                Err(e) => warn!("failed to spawn ring lane {idx}: {e}"),
            }
        }
        // Only lanes hold receivers, so the queue closes once all are gone.
        drop(queue);
        drop(ready_tx);

        // Ends once every lane has reported or exited, so a pool that
        // returns Some really has rings behind it.
        let live = ready_rx.iter().count();
        let threads = LaneThreads(threads);
        if live == 0 {
            return None;
        }
        let pool = Self {
            jobs,
            live,
            _threads: threads,
        };
        debug!("{name}: {} ring lane(s) initialized", pool.lanes());
        Some(pool)
    }

    /// Number of lanes that came up.
    pub fn lanes(&self) -> usize {
        self.live
    }

    /// Run `job` on the next free lane and hand back its result.
    ///
    /// The returned receiver resolves when the lane finishes. An `Err`
    /// means the lane died running this job (it panicked) or none is left,
    /// which the caller should treat the same as an I/O failure.
    pub fn submit<R, F>(&self, job: F) -> tokio::sync::oneshot::Receiver<R>
    where
        R: Send + 'static,
        F: FnOnce(&mut T) -> R + Send + 'static,
    {
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        self.enqueue(Box::new(move |resource| {
            // A dropped receiver (caller cancelled) is not an error; the
            // work still ran to completion on the lane, which is what keeps
            // the ring's own invariants intact.
            let _ = reply_tx.send(job(resource));
        }));
        reply_rx
    }

    /// Run `job` on the next free lane and wait for its result on this
    /// thread. `None` is [`submit`](Self::submit)'s `Err`.
    pub fn run<R, F>(&self, job: F) -> Option<R>
    where
        R: Send + 'static,
        F: FnOnce(&mut T) -> R + Send + 'static,
    {
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        self.enqueue(Box::new(move |resource| {
            let _ = reply_tx.send(job(resource));
        }));
        reply_rx.recv().ok()
    }

    fn enqueue(&self, job: RingJob<T>) {
        if self.jobs.send(job).is_err() {
            // Dropping the job drops its reply channel, which the caller sees.
            trace!("every ring lane is gone; job dropped");
        }
    }
}

/// Owner of a ring any thread may submit to, one at a time.
#[derive(Debug)]
pub enum AnyThread {}

/// Owner of a ring only the thread that built it may submit to. Not `Send`,
/// so neither is a [`UringHandle`] or a [`UringLane`] marked with it.
#[derive(Debug)]
pub struct OneThread(PhantomData<*const ()>);

/// An io_uring and what is registered with it.
///
/// `Owner` says which threads may use it. [`Self::new_thread_owned`] takes
/// setup flags that tie the ring to its creator, and a batch that can
/// neither submit nor drain aborts the process, so that constructor exists
/// only for [`OneThread`]. The polled ones suit either.
pub struct UringHandle<Owner = AnyThread> {
    ring: io_uring::IoUring,
    /// Registered file descriptor index (if any)
    registered_fd: Option<u32>,
    /// Registered fixed-buffer region as (base address, length), if any.
    registered_buf: Option<(usize, usize)>,
    /// Userspace backing retained for the kernel-provided buffer group.
    provided_buf_ring: Option<ProvidedBufferRing>,
    /// Which rung of the setup ladder this ring reached — see
    /// [`build_plain_ring`]. `"sqpoll"` for the kernel-poller rings, which
    /// do not use that ladder.
    tier: &'static str,
    _owner: PhantomData<Owner>,
}

impl UringHandle<OneThread> {
    /// A ring for the calling thread, which keeps it for its whole life.
    ///
    /// That ownership is what lets the ring ask for `SINGLE_ISSUER` and
    /// `DEFER_TASKRUN`; see [`build_plain_ring`].
    ///
    /// No SQPOLL: the point of deferred task-work is to avoid a kernel
    /// poller burning a core, and the two are mutually exclusive anyway.
    pub fn new_thread_owned(entries: u32) -> Result<Self> {
        let (ring, tier) = build_plain_ring(entries, true)?;
        Ok(Self::over(ring, tier))
    }
}

impl<Owner> UringHandle<Owner> {
    fn over(ring: io_uring::IoUring, tier: &'static str) -> Self {
        Self {
            ring,
            registered_fd: None,
            registered_buf: None,
            provided_buf_ring: None,
            tier,
            _owner: PhantomData,
        }
    }

    /// Create an io_uring handle with SQPOLL + IOPOLL for `file`.
    ///
    /// The kernel rejects every polled read on a file not opened with
    /// O_DIRECT (`EOPNOTSUPP`), so this constructor takes the proof rather
    /// than trusting its caller; a buffered file gets
    /// [`Self::new_sqpoll_only`]. Falls back down the same ladder when the
    /// kernel refuses SQPOLL or IOPOLL.
    ///
    /// # Arguments
    /// * `entries` - Number of SQ/CQ entries (power of 2, typically 256)
    /// * `sqpoll_idle_ms` - Kernel thread idle timeout in ms (typically 1000)
    pub fn new_polled(entries: u32, sqpoll_idle_ms: u32, _file: DirectFile<'_>) -> Result<Self> {
        let mut builder = io_uring::IoUring::builder();
        builder.setup_sqpoll(sqpoll_idle_ms).setup_iopoll();
        if let Some(cpu) = Poller::configured().cpu() {
            builder.setup_sqpoll_cpu(cpu);
        }
        match builder.build(entries) {
            Ok(ring) => Ok(Self::over(ring, "sqpoll")),
            Err(e) => {
                warn!("SQPOLL/IOPOLL failed ({}), trying SQPOLL-only", e);
                // Full fallback chain: SQPOLL+IOPOLL -> SQPOLL-only -> standard io_uring
                Self::new_sqpoll_only(entries, sqpoll_idle_ms)
            }
        }
    }

    /// Create io_uring with SQPOLL only (no IOPOLL).
    ///
    /// Use this when O_DIRECT is not available or file offsets aren't aligned.
    /// SQPOLL still reduces syscalls by having kernel poll the submission queue.
    ///
    /// # Arguments
    /// * `entries` - Number of SQ/CQ entries (power of 2, typically 256)
    /// * `sqpoll_idle_ms` - Kernel thread idle timeout in ms (typically 1000)
    pub fn new_sqpoll_only(entries: u32, sqpoll_idle_ms: u32) -> Result<Self> {
        let mut builder = io_uring::IoUring::builder();
        builder.setup_sqpoll(sqpoll_idle_ms);
        if let Some(cpu) = Poller::configured().cpu() {
            builder.setup_sqpoll_cpu(cpu);
        }
        match builder.build(entries) {
            Ok(ring) => Ok(Self::over(ring, "sqpoll")),
            Err(e) => {
                warn!("SQPOLL failed ({}), trying standard io_uring", e);
                // Standard io_uring, with the cheap modern setup flags where
                // the kernel has them. Not single-issuer: this constructor
                // makes no promise about which thread submits afterwards.
                let (ring, tier) = build_plain_ring(entries, false)?;
                Ok(Self::over(ring, tier))
            }
        }
    }

    /// Whether completions post only on an `io_uring_enter` that carries
    /// `GETEVENTS` (`DEFER_TASKRUN`).
    fn defers_taskrun(&self) -> bool {
        self.tier == "deferred"
    }

    /// Which setup this ring actually got: `"deferred"`, `"single-issuer"`,
    /// `"cooperative"`, `"submit-all"`, `"plain"`, or `"sqpoll"`.
    ///
    /// A ladder that quietly lands a rung lower still works, which is the
    /// point — and also the risk, since the only other symptom is a
    /// benchmark that failed to improve. Reporting the rung makes the
    /// difference checkable.
    pub fn tier(&self) -> &'static str {
        self.tier
    }

    /// Register a file descriptor for fast access.
    ///
    /// Returns the registered index to use with `types::Fixed`.
    pub fn register_fd(&mut self, file: &File) -> Result<u32> {
        let fd = file.as_raw_fd();
        self.ring
            .submitter()
            .register_files(&[fd])
            .context("failed to register file descriptor")?;

        let index = 0u32; // First registered file
        self.registered_fd = Some(index);
        debug!("Registered fd {} at index {}", fd, index);
        Ok(index)
    }

    /// Check if we have a registered file descriptor.
    pub fn registered_fd_index(&self) -> Option<u32> {
        self.registered_fd
    }

    /// Register one contiguous memory region as fixed buffer index 0.
    ///
    /// Reads targeting memory inside the region can then use `ReadFixed`,
    /// which skips the kernel's per-op get_user_pages pin/unpin cycle.
    /// Any prior registration is replaced.
    ///
    /// # Safety
    /// The region must stay allocated until it is unregistered (via
    /// [`Self::unregister_buffer_region`] or a replacing registration) or
    /// the ring is closed, whichever comes first.
    pub unsafe fn register_buffer_region(&mut self, ptr: *mut u8, len: usize) -> Result<()> {
        self.unregister_buffer_region();
        let iov = libc::iovec {
            iov_base: ptr as *mut libc::c_void,
            iov_len: len,
        };
        // SAFETY: caller guarantees the region outlives the registration.
        unsafe { self.ring.submitter().register_buffers(&[iov]) }
            .context("failed to register fixed buffer region")?;
        self.registered_buf = Some((ptr as usize, len));
        debug!("Registered {len}-byte fixed buffer region");
        Ok(())
    }

    /// Drop the fixed-buffer registration, if any. Idempotent.
    pub fn unregister_buffer_region(&mut self) {
        if self.registered_buf.take().is_some()
            && let Err(e) = self.ring.submitter().unregister_buffers()
        {
            warn!("Failed to unregister fixed buffers: {e}");
        }
    }

    /// Allocate, publish, and register a userspace-backed provided-buffer ring.
    ///
    /// A registration replaces any prior provided-buffer ring on this handle.
    /// `spec.entries` must be a non-zero power of two, and each landing buffer
    /// has `buf_len` bytes. Callers use [`Self::provided_buffer_ring_bgid`] as
    /// the buffer group for future `IOSQE_BUFFER_SELECT` SQEs.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "BUFFER_SELECT submission wiring consumes this internal interface after hardware verification"
        )
    )]
    pub fn register_provided_buffer_ring(
        &mut self,
        spec: ProvidedBufferRingSpec,
        buf_len: u32,
    ) -> Result<()> {
        self.unregister_provided_buffer_ring();
        let provided_buf_ring = ProvidedBufferRing::new(spec, buf_len)?;
        provided_buf_ring.register(&self.ring.submitter())?;
        debug!(
            bgid = spec.bgid,
            entries = spec.entries,
            buf_len,
            "registered io_uring provided-buffer ring"
        );
        self.provided_buf_ring = Some(provided_buf_ring);
        Ok(())
    }

    /// Unregister the provided-buffer ring, if any. Idempotent.
    pub fn unregister_provided_buffer_ring(&mut self) {
        let Some(provided_buf_ring) = self.provided_buf_ring.take() else {
            return;
        };
        if let Err(e) = self
            .ring
            .submitter()
            .unregister_buf_ring(provided_buf_ring.spec.bgid)
        {
            warn!(
                bgid = provided_buf_ring.spec.bgid,
                "failed to unregister provided-buffer ring: {e}"
            );
            // Keep the backing allocation alive for a later retry. During
            // `UringHandle::drop`, field order drops `ring` before this
            // allocation, so closing the ring still precedes its release.
            self.provided_buf_ring = Some(provided_buf_ring);
        }
    }

    /// Buffer group id of the registered provided-buffer ring, if any.
    #[allow(dead_code)] // exercised from Linux tests / BUFFER_SELECT callers
    pub fn provided_buffer_ring_bgid(&self) -> Option<u16> {
        self.provided_buf_ring.as_ref().map(|ring| ring.spec.bgid)
    }

    /// Whether this handle currently owns a registered provided-buffer ring.
    #[allow(dead_code)]
    pub fn has_provided_buffer_ring(&self) -> bool {
        self.provided_buf_ring.is_some()
    }

    /// Read up to `len` bytes at `offset` into a buffer the kernel picks from
    /// the registered provided-buffer group.
    ///
    /// The payload is the bytes actually read, so a read ending at end of
    /// file yields fewer than `len`. Requires a prior
    /// [`Self::register_provided_buffer_ring`].
    #[allow(dead_code)]
    pub fn read_buffer_select(
        &mut self,
        fd: std::os::fd::RawFd,
        len: u32,
        offset: u64,
    ) -> Result<SelectedBuffer<'_>> {
        use io_uring::{cqueue, opcode, squeue, types};

        let deferred = self.defers_taskrun();
        let pbuf = self
            .provided_buf_ring
            .as_ref()
            .context("no provided-buffer ring registered")?;
        let (bgid, entries) = (pbuf.spec.bgid, pbuf.spec.entries);
        let mut done = None;
        // SAFETY: with BUFFER_SELECT the kernel writes only the group's own
        // landing slab, which `self` keeps registered and allocated.
        unsafe {
            drive_batch(
                &mut self.ring,
                deferred,
                1,
                |_| {
                    opcode::Read::new(types::Fd(fd), std::ptr::null_mut(), len)
                        .offset(offset)
                        .buf_group(bgid)
                        .build()
                        .flags(squeue::Flags::BUFFER_SELECT)
                },
                |cqe| {
                    done = Some((cqe.result(), cqueue::buffer_select(cqe.flags())));
                    true
                },
            );
        }
        let (res, bid) = done.context("buffer-select read never completed")?;
        if res < 0 {
            return Err(std::io::Error::from_raw_os_error(-res))
                .context("buffer-select read failed");
        }
        let bid = bid
            .filter(|&b| b < entries)
            .context("CQE names no buffer of this group")?;
        Ok(SelectedBuffer {
            ring: pbuf,
            bid,
            len: res as usize,
        })
    }

    /// Registered fixed-buffer region as (base address, length), if any.
    pub fn registered_buf_range(&self) -> Option<(usize, usize)> {
        self.registered_buf
    }

    /// Check if SQPOLL is enabled.
    pub fn is_sqpoll(&self) -> bool {
        self.ring.params().is_setup_sqpoll()
    }

    /// Check if IOPOLL is enabled.
    pub fn is_iopoll(&self) -> bool {
        self.ring.params().is_setup_iopoll()
    }
}

impl<Owner> Drop for UringHandle<Owner> {
    fn drop(&mut self) {
        self.unregister_provided_buffer_ring();
        self.unregister_buffer_region();
        // Unregister file descriptor if registered
        if self.registered_fd.is_some() {
            if let Err(e) = self.ring.submitter().unregister_files() {
                // Just log, don't panic in Drop
                warn!("Failed to unregister files: {}", e);
            } else {
                trace!("Unregistered file descriptors");
            }
        }
    }
}

/// A ring for reading `file` from the calling thread, with `file`
/// registered.
///
/// The one place stores get rings, so a deployment's [`Poller`] choice holds
/// for all of them. `None` when the kernel refuses io_uring, and the caller
/// takes its portable path.
pub fn open_ring(file: &File) -> Option<UringHandle<OneThread>> {
    let mut handle = match Poller::configured() {
        Poller::Off => match UringHandle::new_thread_owned(DEFAULT_RING_ENTRIES) {
            Ok(handle) => handle,
            Err(e) => {
                warn!("io_uring unavailable: {e:#}");
                return None;
            }
        },
        Poller::On { .. } => create_polled_uring(file)?,
    };
    // Name the rung reached, not the one asked for: the ladders degrade
    // silently, and only this tells which setup a deployment runs on.
    debug!(
        tier = handle.tier(),
        sqpoll = handle.is_sqpoll(),
        iopoll = handle.is_iopoll(),
        "io_uring ready"
    );
    if let Err(e) = handle.register_fd(file) {
        warn!("file not registered with its ring: {e:#}");
    }
    Some(handle)
}

/// A ring with a kernel poller for reading `file`, from the best tier the
/// kernel and the file permit:
///
/// 1. O_DIRECT file + SQPOLL + IOPOLL — zero-syscall NVMe polling
/// 2. SQPOLL only — reduced syscalls; any buffered file lands here, as does
///    a direct one whose IOPOLL construction fails
/// 3. no poller, where the kernel withholds SQPOLL
/// 4. `None` — io_uring refused altogether
pub fn create_polled_uring<Owner>(file: &File) -> Option<UringHandle<Owner>> {
    let built = match DirectFile::of(file) {
        Some(direct) => UringHandle::new_polled(DEFAULT_RING_ENTRIES, POLLER_IDLE_MS, direct),
        None => UringHandle::new_sqpoll_only(DEFAULT_RING_ENTRIES, POLLER_IDLE_MS),
    };
    built
        .inspect_err(|e| warn!("io_uring unavailable: {e:#}"))
        .ok()
}

/// Whether a [`batch_read`] error means this ring and fd cannot serve the
/// file at all, rather than that one read failed.
///
/// Two errnos say so, and neither is visible when the ring is built:
///
/// - `EOPNOTSUPP`: a kernel with IOPOLL accepts the ring even when the
///   filesystem underneath cannot do polled I/O, and says so on the first
///   real read.
/// - `EINVAL`: the device's O_DIRECT alignment is stricter than
///   [`DirectIoAlignment::probe`] could learn from this kernel.
///
/// The caller degrades to its portable path, which must read through a
/// buffered fd — the O_DIRECT fd rejects unaligned `pread`s the same way.
pub fn is_ring_unsupported(err: &anyhow::Error) -> bool {
    err.chain()
        .filter_map(|cause| cause.downcast_ref::<std::io::Error>())
        .any(|io| matches!(io.raw_os_error(), Some(libc::EOPNOTSUPP | libc::EINVAL)))
}

/// How long a ring with I/O in flight may refuse every `io_uring_enter`.
const RING_STALL_LIMIT: Duration = Duration::from_secs(60);

/// What to do about a failed `io_uring_enter` on a ring with I/O in flight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EnterFailure {
    /// Interrupted by a signal: enter again.
    Retry,
    /// The kernel is short of a resource: enter again after a pause.
    BackOff,
    /// Entering will not start working again.
    Fatal,
}

impl EnterFailure {
    fn classify(e: &std::io::Error, stalled_for: Duration) -> Self {
        match e.raw_os_error() {
            Some(libc::EINTR) => Self::Retry,
            Some(libc::EAGAIN | libc::EBUSY | libc::ENOMEM) if stalled_for < RING_STALL_LIMIT => {
                Self::BackOff
            }
            _ => Self::Fatal,
        }
    }
}

/// Paces re-entry into a ring that has I/O in flight.
///
/// The kernel may still write the batch's buffers, so there is no caller to
/// hand an error to: a ring that will not work again aborts the process
/// rather than let that memory be freed under the device.
#[derive(Default)]
struct EnterPacer {
    /// When the current run of failures began, and the next pause.
    stalled: Option<(Instant, Duration)>,
}

impl EnterPacer {
    fn settle(&mut self, entered: std::io::Result<usize>, in_flight: usize) {
        let Err(e) = entered else {
            self.stalled = None;
            return;
        };
        let since = self.stalled.map_or(Duration::ZERO, |(at, _)| at.elapsed());
        match EnterFailure::classify(&e, since) {
            EnterFailure::Retry => {}
            EnterFailure::BackOff => {
                let (_, pause) = self
                    .stalled
                    .get_or_insert_with(|| (Instant::now(), Duration::from_micros(50)));
                std::thread::sleep(*pause);
                *pause = (*pause * 2).min(Duration::from_millis(10));
            }
            EnterFailure::Fatal => {
                tracing::error!(
                    error = %e,
                    in_flight,
                    "io_uring stopped accepting enters with I/O in flight; aborting \
                     to keep the device from writing into reclaimed memory"
                );
                std::process::abort();
            }
        }
    }
}

/// Run `total` operations through `ring`, as many in flight as its
/// completion queue holds, and return once every submitted one completed.
/// Yields the number of `io_uring_enter` calls it took.
///
/// `sqe(i)` builds operation `i` and is asked again if the queue was full;
/// its completion carries `user_data == i`. `on_cqe` sees every completion
/// and returns whether to keep submitting. `deferred` says the ring was set
/// up with `DEFER_TASKRUN`.
///
/// The tail is one enter that submits and waits for everything left, so the
/// kernel wakes this thread once rather than per completion.
///
/// # Safety
/// Memory the operations write must stay valid until this returns, and
/// neither closure may unwind: the kernel would keep writing.
pub(crate) unsafe fn drive_batch<S, C>(
    ring: &mut io_uring::IoUring<S, C>,
    deferred: bool,
    total: usize,
    mut sqe: impl FnMut(usize) -> S,
    mut on_cqe: impl FnMut(C) -> bool,
) -> usize
where
    S: io_uring::squeue::EntryMarker,
    C: io_uring::cqueue::EntryMarker,
{
    let (submitter, mut sq, mut cq) = ring.split();
    // Past a CQ's worth in flight the kernel spills completions to an
    // overflow list, a slow path that can lose them under memory pressure.
    let depth = cq.capacity();
    // The device starts on each stride while the next is being built.
    let stride = (sq.capacity() / 4).max(1);

    // A completion no batch claimed would be counted against this one.
    let stale = cq.by_ref().count();
    if stale > 0 {
        warn!("io_uring: discarded {stale} stale completions from a previous batch");
    }

    let (mut pushed, mut completed, mut enters) = (0usize, 0usize, 0usize);
    let mut submitting = true;
    let mut pacer = EnterPacer::default();
    loop {
        if submitting {
            let goal = total.min(pushed + stride).min(completed + depth);
            while pushed < goal {
                let entry = sqe(pushed);
                // SAFETY: the caller keeps what the entry points at valid
                // until this returns, which is after its completion.
                if unsafe { sq.push(&entry) }.is_err() {
                    break;
                }
                pushed += 1;
            }
        }
        let in_flight = pushed - completed;
        let more = submitting && pushed < total;
        let want = if !more {
            if in_flight == 0 {
                return enters;
            }
            in_flight
        } else if in_flight + stride > depth {
            // No room for the next stride until this many finish.
            stride.min(in_flight)
        } else {
            0
        };

        sq.sync();
        let entered = if want == 0 && deferred {
            // Deferred task-work posts completions only on an enter that
            // carries GETEVENTS, which a plain submit does not.
            // SAFETY: no extended argument, and a valid flag.
            unsafe {
                submitter.enter::<libc::sigset_t>(
                    sq.len() as u32,
                    0,
                    io_uring::EnterFlags::GETEVENTS.bits(),
                    None,
                )
            }
        } else {
            submitter.submit_and_wait(want)
        };
        enters += 1;
        sq.sync();
        cq.sync();
        for cqe in &mut cq {
            completed += 1;
            submitting &= on_cqe(cqe);
        }
        pacer.settle(entered, pushed - completed);
    }
}

/// Longest single read handed to the kernel, which truncates anything past
/// `INT_MAX` rounded down to a page. A power of two keeps every piece of a
/// split O_DIRECT read aligned.
const MAX_READ_BYTES: usize = 1 << 30;

/// `reads` with everything past `max` bytes cut into consecutive pieces.
fn split_long_reads(reads: &[(u64, *mut u8, usize)], max: usize) -> Vec<(u64, *mut u8, usize)> {
    reads
        .iter()
        .flat_map(|&(offset, ptr, len)| {
            (0..len.div_ceil(max)).map(move |i| {
                let at = i * max;
                (offset + at as u64, ptr.wrapping_add(at), max.min(len - at))
            })
        })
        .collect()
}

/// Perform a batch of reads using io_uring with proper SQPOLL handling.
///
/// Caller-supplied buffers: each tuple is `(file_offset, dest_buffer_ptr, length)`.
/// This is the canonical batch-read path — the feature-store gather
/// (`features::gather::uring_gather`) and `async_graph` funnel through
/// here so SQPOLL/short-read fixes apply in one place.
///
/// Every SQE handed to the kernel is reaped before this function returns,
/// success or failure: the kernel may DMA into a read's buffer until its
/// CQE arrives, so returning early on the first failed completion would
/// let the caller free buffers the kernel is still writing. The first
/// failed or short read stops further submission and is returned once
/// everything already submitted has completed.
///
/// # Safety
/// Each `dest_buffer_ptr` must point to writable memory of at least `length` bytes
/// and remain valid for the duration of this call.
pub unsafe fn batch_read<Owner>(
    handle: &mut UringHandle<Owner>,
    fd: i32,
    reads: &[(u64, *mut u8, usize)], // (offset, dest_ptr, length)
) -> Result<()> {
    use io_uring::{opcode, types};

    // When a registered fd is present every SQE targets that registered index
    // (`types::Fixed`); the raw `fd` argument is deliberately not used in that
    // mode. Callers must pass the same file they registered — there is no
    // per-call fd override once a fd is registered on the handle.
    let registered_idx = handle.registered_fd_index();
    if registered_idx.is_none() {
        anyhow::ensure!(fd >= 0, "batch_read called with invalid fd {fd}");
    }

    let split;
    let reads = if reads.iter().any(|&(_, _, len)| len > MAX_READ_BYTES) {
        split = split_long_reads(reads, MAX_READ_BYTES);
        split.as_slice()
    } else {
        reads
    };

    // Reads landing entirely inside the registered fixed-buffer region use
    // `ReadFixed` (no per-op page pinning); anything else takes plain `Read`
    // on the same ring.
    let registered_buf = handle.registered_buf_range();
    let in_registered_buf = |ptr: *mut u8, len: usize| {
        registered_buf.is_some_and(|(base, region_len)| {
            let p = ptr as usize;
            p >= base && len <= region_len && p - base <= region_len - len
        })
    };
    // In io-uring 0.7, Fd and Fixed are distinct types with no unifying
    // Target, so the choice is inlined at the opcode call site.
    let sqe = |i: usize| {
        let (offset, ptr, len) = reads[i];
        let len = len as u32;
        match (registered_idx, in_registered_buf(ptr, len as usize)) {
            (Some(idx), true) => opcode::ReadFixed::new(types::Fixed(idx), ptr, len, 0)
                .offset(offset)
                .build(),
            (Some(idx), false) => opcode::Read::new(types::Fixed(idx), ptr, len)
                .offset(offset)
                .build(),
            (None, true) => opcode::ReadFixed::new(types::Fd(fd), ptr, len, 0)
                .offset(offset)
                .build(),
            (None, false) => opcode::Read::new(types::Fd(fd), ptr, len)
                .offset(offset)
                .build(),
        }
        .user_data(i as u64)
    };

    let mut first_err: Option<anyhow::Error> = None;
    let deferred = handle.defers_taskrun();
    // SAFETY: the caller keeps every destination valid for this call, and
    // the closures only index `reads` and build errors.
    let enters = unsafe {
        drive_batch(&mut handle.ring, deferred, reads.len(), sqe, |cqe| {
            match check_read(cqe.user_data(), cqe.result(), reads) {
                Ok(()) => {}
                Err(e) => {
                    first_err.get_or_insert(e);
                }
            }
            first_err.is_none()
        })
    };
    trace!("{} reads in {enters} io_uring enters", reads.len());
    first_err.map_or(Ok(()), Err)
}

/// Check one completion against the read it belongs to.
fn check_read(user_data: u64, result: i32, reads: &[(u64, *mut u8, usize)]) -> Result<()> {
    let &(offset, _, expected) = reads
        .get(user_data as usize)
        .with_context(|| format!("io_uring completion with unknown user_data {user_data}"))?;
    if result < 0 {
        // The errno stays typed: callers branch on it to tell "this ring
        // cannot serve this file" from "this read failed".
        return Err(std::io::Error::from_raw_os_error(-result))
            .with_context(|| format!("io_uring read at offset {offset}"));
    }
    // Short reads on local files mean truncation/corruption.
    anyhow::ensure!(
        result as usize >= expected,
        "io_uring short read at offset {offset}: got {result} bytes, expected {expected} \
         (file may be truncated or corrupted)"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    /// The buffered gather reads an F32 batch back out of the scratch as
    /// `[f32]`, so the byte view must stay `f32`-aligned and the two views
    /// must describe the same storage. Byte lengths that are not multiples
    /// of 4 are the case a naive backing store would get wrong.
    #[test]
    fn scratch_is_f32_aligned_and_aliases_the_lane_view() {
        // Sandboxed CI runners can refuse io_uring entirely; the scratch
        // invariant is unrelated to the ring, so skip rather than fail.
        let Ok(handle) = UringHandle::new_sqpoll_only(8, 0) else {
            eprintln!("io_uring unavailable; skipping scratch alignment check");
            return;
        };
        let mut lane = UringLane::new(handle);

        for len in [1usize, 4, 7, 4096, 4097] {
            let bytes = lane.scratch(len);
            assert_eq!(bytes.len(), len);
            assert_eq!(
                bytes.as_ptr() as usize % std::mem::align_of::<f32>(),
                0,
                "scratch of {len} bytes is not f32-aligned"
            );
        }

        // Writing through the byte view must be visible through the lane
        // view: they are the same allocation, not a copy.
        let written: [f32; 3] = [-1.0, 2.5, 1024.0];
        lane.scratch(12)
            .copy_from_slice(bytemuck::cast_slice(&written));
        assert_eq!(lane.scratch_f32(3), &written);
    }

    /// A fallback ladder is only worth having if it climbs as high as the
    /// kernel allows. Landing a rung low still produces a working ring, so
    /// the sole other symptom is an optimization that quietly does nothing
    /// — exactly the failure this asserts against, without hardcoding a
    /// kernel version: if the top rung builds when asked for directly, the
    /// ladder must have chosen it.
    #[test]
    fn the_ladder_takes_the_best_setup_the_kernel_offers() {
        let Ok((_ring, tier)) = build_plain_ring(8, true) else {
            println!("io_uring unavailable here; skipping");
            return;
        };

        let top_rung: std::io::Result<io_uring::IoUring> = io_uring::IoUring::builder()
            .setup_single_issuer()
            .setup_defer_taskrun()
            .setup_submit_all()
            .build(8);
        let top_rung_builds = top_rung.is_ok();
        if top_rung_builds {
            assert_eq!(
                tier, "deferred",
                "kernel accepts DEFER_TASKRUN but the ladder settled for {tier}"
            );
        }

        let coop: std::io::Result<io_uring::IoUring> = io_uring::IoUring::builder()
            .setup_coop_taskrun()
            .setup_submit_all()
            .build(8);
        let coop_builds = coop.is_ok();
        if coop_builds {
            assert_ne!(
                tier, "plain",
                "kernel accepts COOP_TASKRUN but the ladder fell all the way to plain"
            );
        }

        println!("io_uring setup tier reached: {tier}");
    }

    /// A thread-owned ring used off its thread aborts the process, so it must
    /// not compile: with `Send`, both impls below would apply and the call
    /// would be ambiguous. A polled ring stays free to move.
    #[test]
    fn only_thread_owned_rings_are_tied_to_their_thread() {
        trait NotSend<Proof> {
            fn check() {}
        }
        struct IsSend;
        impl<T: ?Sized> NotSend<()> for T {}
        impl<T: ?Sized + Send> NotSend<IsSend> for T {}
        fn is_send<T: Send>() {}

        <UringHandle<OneThread> as NotSend<_>>::check();
        <UringLane as NotSend<_>>::check();
        is_send::<UringHandle<AnyThread>>();
        is_send::<RingPool<UringLane>>();
    }

    #[test]
    fn a_kernel_poller_is_an_explicit_choice() {
        use Poller::{Off, On};
        for (enable, cpu, want) in [
            (None, None, Off),
            (Some("1"), None, On { cpu: None }),
            (Some("1"), Some("3"), On { cpu: Some(3) }),
            (None, Some("3"), On { cpu: Some(3) }),
            (Some("0"), Some("3"), Off),
            (Some("yes"), None, Off),
            (None, Some("cpu3"), Off),
            (Some("1"), Some("cpu3"), On { cpu: None }),
        ] {
            assert_eq!(Poller::parse(enable, cpu), want, "{enable:?} {cpu:?}");
        }
    }

    /// `run` answers like `submit`, from a plain thread or a runtime's.
    #[tokio::test]
    async fn run_waits_for_the_lane_on_any_thread() {
        let pool = RingPool::new(1, "test-run", Some).expect("lanes construct");
        assert_eq!(pool.run(|idx| *idx + 5), Some(5));
        assert_eq!(pool.run(|_| -> u8 { panic!("lane dies") }), None);
        assert_eq!(pool.run(|idx| *idx), None, "no lane is left");
    }

    /// The pool's whole reason for existing is that a lane's resource is
    /// touched by exactly one thread, which it promises in place of `Send`.
    #[test]
    fn every_job_on_a_lane_runs_on_that_lane_thread() {
        // Each lane's resource records the thread that built it.
        let pool = RingPool::new(3, "test-lane", |_idx| Some(std::thread::current().id()))
            .expect("thread-id lanes always construct");

        // Enough jobs that every lane is used several times over.
        let checks: Vec<_> = (0..30)
            .map(|_| {
                pool.submit(|owner: &mut std::thread::ThreadId| {
                    (*owner, std::thread::current().id())
                })
            })
            .collect();

        for rx in checks {
            let (owner, ran_on) = rx.blocking_recv().expect("lane answered");
            assert_eq!(owner, ran_on, "a job ran off its lane's own thread");
        }
    }

    /// Dropping the pool must join its threads, not merely signal them: a
    /// lane owns its ring, and a submission outliving the pool would touch
    /// a ring whose owner is gone.
    #[test]
    fn dropping_the_pool_joins_every_lane() {
        use std::sync::Arc;
        let running = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let pool = {
            let running = Arc::clone(&running);
            RingPool::new(2, "test-drop", move |_idx| {
                running.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Some(())
            })
            .expect("unit lanes always construct")
        };
        assert_eq!(running.load(std::sync::atomic::Ordering::SeqCst), 2);

        // A job in flight at drop time still completes before drop returns.
        let rx = pool.submit(|()| 7u32);
        drop(pool);
        assert_eq!(rx.blocking_recv().ok(), Some(7));
    }

    /// Every job reaches a lane that came up, whichever order the lanes
    /// finish building in.
    #[test]
    fn jobs_go_only_to_lanes_that_came_up() {
        let pool = RingPool::new(4, "test-partial", |idx| {
            if idx == 0 {
                // Fail last, after every live lane has already reported.
                std::thread::sleep(std::time::Duration::from_millis(50));
                None
            } else {
                Some(idx)
            }
        })
        .expect("three lanes construct");
        assert_eq!(pool.lanes(), 3);

        for _ in 0..12 {
            let lane = pool.submit(|idx: &mut usize| *idx).blocking_recv().unwrap();
            assert!((1..4).contains(&lane), "lane {lane} never came up");
        }
        assert!(RingPool::new(2, "test-none", |_| None::<()>).is_none());
    }

    /// A lane that panics loses the job that killed it and no other.
    #[test]
    fn a_dead_lane_takes_no_further_jobs() {
        let pool = RingPool::new(2, "test-dead", Some).expect("lanes construct");
        assert!(
            pool.submit(|_| panic!("lane dies"))
                .blocking_recv()
                .is_err(),
            "the caller learns its job died"
        );
        for i in 0..20 {
            assert_eq!(pool.submit(move |_| i).blocking_recv(), Ok(i));
        }
    }

    /// While one lane is held up, the other serves everything queued.
    #[test]
    fn a_busy_lane_does_not_hold_up_queued_jobs() {
        let pool = RingPool::new(2, "test-busy", Some).expect("lanes construct");
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let held = pool.submit(move |_| {
            started_tx.send(()).unwrap();
            let _ = release_rx.recv();
        });
        started_rx.recv().unwrap();
        for i in 0..8 {
            assert_eq!(pool.submit(move |_| i).blocking_recv(), Ok(i));
        }
        release_tx.send(()).unwrap();
        held.blocking_recv().unwrap();
    }

    #[test]
    fn only_lasting_shortages_and_dead_rings_are_fatal() {
        let classify = |errno, secs| {
            EnterFailure::classify(
                &std::io::Error::from_raw_os_error(errno),
                Duration::from_secs(secs),
            )
        };
        assert_eq!(classify(libc::EINTR, 3600), EnterFailure::Retry);
        for errno in [libc::EAGAIN, libc::EBUSY, libc::ENOMEM] {
            assert_eq!(classify(errno, 1), EnterFailure::BackOff);
            assert_eq!(classify(errno, 3600), EnterFailure::Fatal);
        }
        assert_eq!(classify(libc::EEXIST, 0), EnterFailure::Fatal);
    }

    #[test]
    fn long_reads_split_into_consecutive_pieces() {
        let base = std::ptr::without_provenance_mut::<u8>(0x1000);
        let reads = [(100u64, base, 25usize), (7, base, 10), (0, base, 0)];
        let got = split_long_reads(&reads, 10);
        assert_eq!(
            got,
            vec![
                (100, base, 10),
                (110, base.wrapping_add(10), 10),
                (120, base.wrapping_add(20), 5),
                (7, base, 10),
            ]
        );
    }

    /// A batch that fits the queue costs one enter however many operations
    /// it holds, and one larger than the queue never overfills it.
    #[test]
    fn batches_complete_in_few_enters() {
        let Ok(mut ring) = io_uring::IoUring::new(64) else {
            println!("io_uring not available; skipping");
            return;
        };
        let mut run = |total: usize| {
            let mut seen = vec![0u32; total];
            let nop = |i: usize| io_uring::opcode::Nop::new().build().user_data(i as u64);
            // SAFETY: Nop references no memory and the closures cannot
            // unwind on in-range indices.
            let enters = unsafe {
                drive_batch(
                    &mut ring,
                    false,
                    total,
                    nop,
                    |cqe: io_uring::cqueue::Entry| {
                        seen[cqe.user_data() as usize] += 1;
                        true
                    },
                )
            };
            assert!(
                seen.iter().all(|&n| n == 1),
                "each operation completes once"
            );
            enters
        };
        assert_eq!(run(0), 0);
        assert_eq!(run(16), 1);
        // 16 per stride, plus the tail.
        assert!(run(1000) <= 1000 / 16 + 2);
    }

    /// After `on_cqe` says stop, what was submitted still drains and
    /// nothing more goes out.
    #[test]
    fn a_stopped_batch_drains_and_leaves_the_ring_clean() {
        let Ok(mut ring) = io_uring::IoUring::new(8) else {
            println!("io_uring not available; skipping");
            return;
        };
        let (mut built, mut done) = (0usize, 0usize);
        // SAFETY: Nop references no memory; the closures cannot unwind.
        unsafe {
            drive_batch(
                &mut ring,
                false,
                1000,
                |i| {
                    built += 1;
                    io_uring::opcode::Nop::new().build().user_data(i as u64)
                },
                |_: io_uring::cqueue::Entry| {
                    done += 1;
                    false
                },
            );
        }
        assert_eq!(built, done, "every operation submitted was reaped");
        assert!(built < 1000, "submission stopped");
        assert_eq!(ring.completion().count(), 0);
    }

    fn alignment(offset: usize, memory: usize) -> DirectIoAlignment {
        DirectIoAlignment { offset, memory }
    }

    /// A layout that clears 512 but not 4096 would be accepted on a 4Kn
    /// device and then fail every read with EINVAL. The decision must
    /// follow the alignment it is given.
    #[test]
    fn layout_compatibility_follows_the_reported_alignment() {
        // 512-aligned but not 4096-aligned.
        let offset = 512u64;
        let size = 1536usize;
        assert!(is_layout_direct_io_compatible_with(
            offset,
            size,
            alignment(512, 4)
        ));
        assert!(
            !is_layout_direct_io_compatible_with(offset, size, alignment(4096, 4)),
            "a 4Kn device must reject a merely 512-aligned layout"
        );

        // Aligned for both.
        assert!(is_layout_direct_io_compatible_with(
            8192,
            4096,
            alignment(512, 512)
        ));
        assert!(is_layout_direct_io_compatible_with(
            8192,
            4096,
            alignment(4096, 4096)
        ));

        // Landing buffers are page-aligned; a device wanting more cannot
        // take them.
        assert!(!is_layout_direct_io_compatible_with(
            8192,
            8192,
            alignment(8192, 8192)
        ));
    }

    /// The probe never answers below a sector, never with a non-power of
    /// two, and never below 4096 unless something authoritative said so.
    #[test]
    fn probed_alignment_is_sane() {
        let temp = NamedTempFile::new().unwrap();
        let file = File::open(temp.path()).unwrap();
        let probed = DirectIoAlignment::probe(&file);
        let a = probed.bytes();
        assert!(a.is_power_of_two() && a >= 512, "alignment {a}");
        assert!(probed.memory.is_power_of_two(), "memory {}", probed.memory);
        let authoritative = DirectIoAlignment::from_statx(&file).is_some()
            || block_fs_logical_block_size(&file).is_some();
        if !authoritative {
            assert!(
                a >= 4096,
                "an unreported alignment must not guess below 4096"
            );
        }
    }

    /// The IOPOLL constructor takes a proof of O_DIRECT, read from the fd
    /// itself: a buffered file never produces one.
    #[test]
    fn direct_file_proof_follows_the_fd_flags() {
        let mut temp = NamedTempFile::new().unwrap();
        temp.write_all(&[0u8; 4096]).unwrap();
        let buffered = File::open(temp.path()).unwrap();
        assert!(DirectFile::of(&buffered).is_none());

        let (file, direct) = open_direct_or_fallback(temp.path()).unwrap();
        assert_eq!(DirectFile::of(&file).is_some(), direct);
        if let Some(handle) = create_polled_uring::<AnyThread>(&buffered) {
            assert!(!handle.is_iopoll(), "a buffered file must never get IOPOLL");
        }
    }

    /// The setup flags degrade one at a time, so a kernel missing any of
    /// them still yields a usable ring rather than failing construction.
    /// Whatever it settles on must be able to submit and reap — the flags
    /// are an optimization, and a ring that carries them but cannot
    /// complete an operation is worse than one without.
    #[test]
    fn plain_ring_builds_and_completes_regardless_of_flag_support() {
        let (mut ring, _tier) = match build_plain_ring(8, true) {
            Ok(r) => r,
            // A sandbox with io_uring disabled entirely is not this test's
            // subject.
            Err(e) => {
                println!("io_uring unavailable here ({e}); skipping");
                return;
            }
        };

        // A no-op SQE is enough to prove submission and completion work
        // under whichever flag combination survived.
        let entry = io_uring::opcode::Nop::new().build().user_data(42);
        {
            let mut sq = ring.submission();
            // SAFETY: Nop references no buffers, so there is nothing that
            // has to outlive the call.
            unsafe { sq.push(&entry) }.expect("8-entry ring accepts one SQE");
        }
        ring.submit_and_wait(1).expect("submit_and_wait");
        let cqe = ring.completion().next().expect("one completion");
        assert_eq!(cqe.user_data(), 42);
        assert!(cqe.result() >= 0, "nop failed: {}", cqe.result());
    }

    #[cfg(all(test, target_os = "linux"))]
    #[test]
    fn provided_buffer_ring_registers_and_unregisters() {
        let (ring, tier) = match build_plain_ring(8, false) {
            Ok(r) => r,
            Err(e) => {
                println!("io_uring unavailable here ({e}); skipping PBUF test");
                return;
            }
        };
        let mut handle = UringHandle::<AnyThread>::over(ring, tier);

        let spec = ProvidedBufferRingSpec::userspace(1, 8);
        match handle.register_provided_buffer_ring(spec, 4096) {
            Ok(()) => {
                assert!(handle.has_provided_buffer_ring());
                assert_eq!(handle.provided_buffer_ring_bgid(), Some(spec.bgid));
                handle.unregister_provided_buffer_ring();
                assert!(!handle.has_provided_buffer_ring());
                assert_eq!(handle.provided_buffer_ring_bgid(), None);
            }
            Err(e) => {
                // PBUF rings need Linux 5.19+. The registration's error is
                // the capability probe; keep older-kernel builders covered.
                println!("provided-buffer rings unsupported here ({e}); skipping");
            }
        }
    }

    #[cfg(all(test, target_os = "linux"))]
    #[test]
    fn provided_buffer_reads_return_their_own_bytes() {
        use std::io::Write;
        use tempfile::NamedTempFile;

        let (ring, tier) = match build_plain_ring(8, false) {
            Ok(r) => r,
            Err(e) => {
                println!("io_uring unavailable ({e}); skipping");
                return;
            }
        };
        let mut handle = UringHandle::<AnyThread>::over(ring, tier);
        let spec = ProvidedBufferRingSpec::userspace(2, 4);
        if let Err(e) = handle.register_provided_buffer_ring(spec, 4096) {
            println!("PBUF unsupported ({e}); skipping BUFFER_SELECT smoke");
            return;
        }

        // Each page of the file is filled with its own index.
        let mut temp = NamedTempFile::new().unwrap();
        for page in 0..12u8 {
            temp.write_all(&[page; 4096]).unwrap();
        }
        temp.write_all(&[12; 100]).unwrap();
        temp.flush().unwrap();
        let file = File::open(temp.path()).unwrap();
        // More reads than buffers, so each must come back to the ring.
        for page in 0..13u8 {
            let want = if page == 12 { 100 } else { 4096 };
            match handle.read_buffer_select(file.as_raw_fd(), 4096, u64::from(page) * 4096) {
                Ok(buf) => {
                    assert!(buf.bid < spec.entries, "bid {} within ring", buf.bid);
                    assert_eq!(buf.len(), want, "page {page}");
                    assert!(buf.iter().all(|&b| b == page), "page {page} contents");
                }
                Err(e) => {
                    // Some kernels register PBUF but reject BUFFER_SELECT on
                    // regular files; treat as skip rather than hard fail.
                    assert_eq!(page, 0, "read {page} failed after others worked: {e:#}");
                    println!("BUFFER_SELECT read skipped ({e})");
                    break;
                }
            }
        }
        handle.unregister_provided_buffer_ring();
    }

    #[test]
    fn test_open_fallback() {
        // Create a temp file (on tmpfs, O_DIRECT may not work)
        let mut temp = NamedTempFile::new().unwrap();
        temp.write_all(b"test data").unwrap();

        // Should succeed with fallback
        let (file, direct) = open_direct_or_fallback(temp.path()).unwrap();

        // If O_DIRECT worked, great; if not, we still have a file
        drop(file);
        println!("O_DIRECT supported: {}", direct);
    }

    #[test]
    fn test_uring_handle_creation() {
        // The polled constructor needs an O_DIRECT file; tmpfs may not
        // offer one. Even if SQPOLL/IOPOLL aren't supported, it should fall
        // back gracefully.
        let mut temp = NamedTempFile::new().unwrap();
        temp.write_all(&[0u8; 4096]).unwrap();
        let (file, _) = open_direct_or_fallback(temp.path()).unwrap();
        let Some(direct) = DirectFile::of(&file) else {
            println!("O_DIRECT unavailable here; skipping");
            return;
        };
        match UringHandle::<AnyThread>::new_polled(32, 1000, direct) {
            Ok(handle) => {
                println!("SQPOLL enabled: {}", handle.is_sqpoll());
                println!("IOPOLL enabled: {}", handle.is_iopoll());
            }
            Err(e) => {
                // io_uring may not be available at all (e.g., old kernel, container)
                println!("io_uring not available: {}", e);
            }
        }
    }

    #[test]
    fn test_uring_handle_sqpoll_only() {
        // Test SQPOLL-only mode (no IOPOLL)
        let result = UringHandle::<AnyThread>::new_sqpoll_only(32, 1000);

        match result {
            Ok(handle) => {
                println!("SQPOLL enabled: {}", handle.is_sqpoll());
                assert!(
                    !handle.is_iopoll(),
                    "IOPOLL should be disabled in sqpoll_only mode"
                );
            }
            Err(e) => {
                // io_uring may not be available
                println!("io_uring not available: {}", e);
            }
        }
    }

    #[test]
    fn error_batch_drains_fully_and_ring_stays_usable() {
        // A batch where one read fails (short read past EOF) must still
        // reap every completion before returning, and the same ring must
        // serve the next batch with no stale-completion crosstalk.
        let mut temp = NamedTempFile::new().unwrap();
        let data: Vec<u8> = (0..8192u32).map(|i| (i % 251) as u8).collect();
        temp.write_all(&data).unwrap();
        temp.flush().unwrap();

        let file = File::open(temp.path()).unwrap();
        let Some(mut handle) = create_polled_uring::<AnyThread>(&file) else {
            println!("io_uring not available; skipping");
            return;
        };
        let fd = file.as_raw_fd();

        let mut bufs: Vec<Vec<u8>> = (0..4).map(|_| vec![0u8; 4096]).collect();
        let ptrs: Vec<*mut u8> = bufs.iter_mut().map(|b| b.as_mut_ptr()).collect();
        let reads: Vec<(u64, *mut u8, usize)> = vec![
            (0, ptrs[0], 4096),
            (4096, ptrs[1], 4096),
            (1 << 20, ptrs[2], 4096), // past EOF → short read
            (4096, ptrs[3], 4096),
        ];
        // SAFETY: every destination is a live 4096-byte Vec owned here.
        let err = unsafe { batch_read(&mut handle, fd, &reads) };
        assert!(err.is_err(), "short read past EOF must surface as Err");

        // Fresh batch on the same handle: must succeed with correct data.
        let mut buf_a = vec![0u8; 4096];
        let mut buf_b = vec![0u8; 4096];
        let reads2: Vec<(u64, *mut u8, usize)> = vec![
            (0, buf_a.as_mut_ptr(), 4096),
            (4096, buf_b.as_mut_ptr(), 4096),
        ];
        // SAFETY: as above.
        unsafe { batch_read(&mut handle, fd, &reads2) }.unwrap();
        assert_eq!(&buf_a[..], &data[..4096]);
        assert_eq!(&buf_b[..], &data[4096..8192]);
    }

    /// A batch many times the CQ's size, on the rings `RingPool` lanes
    /// actually get: completions must be reaped while the batch is still
    /// being pushed (deferred task-work posts them only on a GETEVENTS
    /// enter), and every read must land.
    #[test]
    fn batches_larger_than_the_cq_complete_on_thread_owned_rings() {
        let rows = 300usize;
        let mut temp = NamedTempFile::new().unwrap();
        let data: Vec<u8> = (0..rows * 512).map(|i| (i % 253) as u8).collect();
        temp.write_all(&data).unwrap();
        temp.flush().unwrap();
        let file = File::open(temp.path()).unwrap();

        // Eight SQ entries, sixteen CQ entries.
        let Ok(mut handle) = UringHandle::new_thread_owned(8) else {
            println!("io_uring not available; skipping");
            return;
        };
        println!("ring tier: {}", handle.tier());
        assert!(handle.ring.params().cq_entries() < rows as u32);

        let mut out = vec![0u8; rows * 512];
        // Reversed order, so each read's destination differs from its
        // source position and a misrouted completion would show.
        let reads: Vec<(u64, *mut u8, usize)> = (0..rows)
            .map(|i| {
                let src = rows - 1 - i;
                // SAFETY: `i * 512 + 512 <= out.len()`.
                let dst = unsafe { out.as_mut_ptr().add(i * 512) };
                ((src * 512) as u64, dst, 512)
            })
            .collect();
        for _ in 0..3 {
            out.fill(0);
            // SAFETY: every destination is inside `out`, which outlives
            // the call.
            unsafe { batch_read(&mut handle, file.as_raw_fd(), &reads) }.unwrap();
            for i in 0..rows {
                let src = rows - 1 - i;
                assert_eq!(
                    &out[i * 512..(i + 1) * 512],
                    &data[src * 512..(src + 1) * 512],
                    "row {i}"
                );
            }
        }
    }

    #[test]
    fn registered_buffer_reads_and_pool_rebuild() {
        // Reads landing in the registered pool region take the ReadFixed
        // path; growing the pool must re-register the new region; reads
        // outside the region in the same batch take the plain path. All
        // must return correct data on one lane.
        let mut temp = NamedTempFile::new().unwrap();
        let data: Vec<u8> = (0..65536u32).map(|i| (i % 251) as u8).collect();
        temp.write_all(&data).unwrap();
        temp.flush().unwrap();

        let file = File::open(temp.path()).unwrap();
        let Some(handle) = create_polled_uring(&file) else {
            println!("io_uring not available; skipping");
            return;
        };
        let mut lane = UringLane::new(handle);
        let fd = file.as_raw_fd();

        // Two geometries: the second forces a pool rebuild + re-register.
        for (num_slots, slot_size) in [(4usize, 4096usize), (16, 8192)] {
            let pool = lane.direct_pool(num_slots, slot_size).unwrap();
            let mut reads: Vec<(u64, *mut u8, usize)> = Vec::new();
            for i in 0..4 {
                reads.push(((i * 4096) as u64, pool.slot_ptr(i), 4096));
            }
            // One destination outside the registered region.
            let mut outside = vec![0u8; 4096];
            reads.push(((4 * 4096) as u64, outside.as_mut_ptr(), 4096));

            // SAFETY: the pool slots and `outside` all outlive the call.
            unsafe { batch_read(&mut lane.handle, fd, &reads) }.unwrap();

            let pool = lane.direct_pool(num_slots, slot_size).unwrap();
            for i in 0..4 {
                assert_eq!(
                    pool.slot_slice(i, 4096),
                    &data[i * 4096..(i + 1) * 4096],
                    "slot {i} at geometry {num_slots}x{slot_size}"
                );
            }
            assert_eq!(&outside[..], &data[4 * 4096..5 * 4096]);
        }
    }

    #[test]
    fn test_uring_fallback_chain() {
        // Verify the fallback chain works: SQPOLL+IOPOLL -> SQPOLL -> basic io_uring
        // We can't force failures, but we can verify the code paths exist

        // Try full mode, which needs an O_DIRECT file.
        let mut temp = NamedTempFile::new().unwrap();
        temp.write_all(&[0u8; 4096]).unwrap();
        let (file, _) = open_direct_or_fallback(temp.path()).unwrap();
        if let Some(direct) = DirectFile::of(&file)
            && let Ok(handle) = UringHandle::<AnyThread>::new_polled(32, 1000, direct)
        {
            if handle.is_sqpoll() && handle.is_iopoll() {
                println!("Full SQPOLL+IOPOLL mode available");
            } else if handle.is_sqpoll() {
                println!("SQPOLL only (IOPOLL failed, fell back)");
            } else {
                println!("Basic io_uring (SQPOLL failed, fell back)");
            }
        }

        // Try SQPOLL-only mode
        if let Ok(handle) = UringHandle::<AnyThread>::new_sqpoll_only(32, 1000) {
            if handle.is_sqpoll() {
                println!("SQPOLL-only mode available");
            } else {
                println!("Basic io_uring (SQPOLL failed, fell back)");
            }
        }
    }
}
