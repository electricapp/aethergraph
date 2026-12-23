//! AF_XDP socket lifecycle — create, configure, bind — and the frame
//! traffic between the socket's rings and its UMEM pool.

use super::constants::*;
use super::rings::{ConsumerRing, ProducerRing, RxTxDesc, UmemDesc, XdpMmapOffsets, XdpRingOffset};
use crate::umem::{FRAME_SIZE, Frame, FrameBatch, Umem};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::Arc;

/// UMEM registration struct passed to `setsockopt(XDP_UMEM_REG)`.
///
/// Mirrors the kernel's full `struct xdp_umem_reg`, trailing field included:
/// the size we pass tells the kernel which layout to read, and a kernel that
/// knows `tx_metadata_len` reads it from those bytes, so they must be a
/// real zero rather than padding.
#[repr(C)]
#[derive(Debug)]
pub struct XdpUmemReg {
    /// Base address of the UMEM area.
    pub addr: u64,
    /// Total size in bytes.
    pub len: u64,
    /// Size of each frame.
    pub chunk_size: u32,
    /// Headroom before each frame's data (typically 0).
    pub headroom: u32,
    /// Flags (reserved, set to 0).
    pub flags: u32,
    /// TX metadata area reserved ahead of each frame (0: none).
    pub tx_metadata_len: u32,
}

const _: () = assert!(size_of::<XdpUmemReg>() == 32);

/// Address passed to `bind()` for AF_XDP.
#[repr(C)]
#[derive(Debug)]
pub struct SockaddrXdp {
    pub sxdp_family: u16,
    /// Bind flags (XDP_SHARED_UMEM, XDP_COPY, XDP_ZEROCOPY).
    pub sxdp_flags: u16,
    /// Interface index (from `if_nametoindex`).
    pub sxdp_ifindex: u32,
    /// NIC RX queue index.
    pub sxdp_queue_id: u32,
    /// Shared UMEM fd (when using XDP_SHARED_UMEM).
    pub sxdp_shared_umem_fd: u32,
}

const _: () = assert!(size_of::<SockaddrXdp>() == 16);

/// How packets reach the UMEM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindMode {
    /// The kernel copies each packet in; works on any driver.
    Copy,
    /// The NIC writes the UMEM directly; needs driver support.
    ZeroCopy,
}

impl BindMode {
    fn flags(self) -> u16 {
        let mode = match self {
            Self::Copy => XDP_COPY,
            Self::ZeroCopy => XDP_ZEROCOPY,
        };
        mode | XDP_USE_NEED_WAKEUP
    }
}

/// An AF_XDP socket bound to one NIC queue, with its four kernel-mmap'd
/// rings and the UMEM pool they carry frames of.
///
/// Frames in the FILL ring belong to the kernel until it delivers them.
/// Closing the socket does not bring the undelivered ones back, so give a
/// new socket a new [`Umem`].
pub struct XdpSocket {
    /// First, so the kernel stops using the rings before they unmap.
    fd: OwnedFd,
    pub fill: ProducerRing<UmemDesc>,
    pub rx: ConsumerRing<RxTxDesc>,
    pub tx: ProducerRing<RxTxDesc>,
    pub completion: ConsumerRing<UmemDesc>,
    /// Frames on their way between the pool and a ring; empty between calls.
    scratch: Vec<Frame>,
    /// Keep mmap'd regions alive
    _ring_mmaps: [MmapRegion; 4],
    umem: Arc<Umem>,
}

/// Owned mmap region — unmapped on drop.
struct MmapRegion {
    ptr: *mut u8,
    len: usize,
}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        // SAFETY: ptr/len from our mmap call
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
    }
}

// SAFETY: mmap regions are not aliased.
unsafe impl Send for MmapRegion {}
// SAFETY: mmap regions are not aliased.
unsafe impl Sync for MmapRegion {}

impl XdpSocket {
    /// Create and configure an AF_XDP socket over `umem`.
    ///
    /// # Arguments
    /// * `ring_size` - Size of each ring (must be power of two)
    /// * `ifindex` - Network interface index
    /// * `queue_id` - NIC RX queue to bind
    pub fn create(
        umem: Arc<Umem>,
        ring_size: u32,
        ifindex: u32,
        queue_id: u32,
        mode: BindMode,
    ) -> std::io::Result<Self> {
        if !ring_size.is_power_of_two() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("ring_size {ring_size} must be a power of two"),
            ));
        }

        // 1. Create socket
        // SAFETY: standard socket(2) call; arguments are valid kernel constants.
        let fd = unsafe { libc::socket(AF_XDP, libc::SOCK_RAW, 0) };
        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: socket() just succeeded and we have not consumed `fd`.
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };

        // 2. Register UMEM
        let umem_reg = XdpUmemReg {
            addr: umem.base_addr(),
            len: umem.total_size() as u64,
            chunk_size: FRAME_SIZE as u32,
            headroom: 0,
            flags: 0,
            tx_metadata_len: 0,
        };
        setsockopt_xdp(fd.as_raw_fd(), XDP_UMEM_REG, &umem_reg)?;

        // 3. Set ring sizes
        for opt in [
            XDP_UMEM_FILL_RING,
            XDP_UMEM_COMPLETION_RING,
            XDP_RX_RING,
            XDP_TX_RING,
        ] {
            setsockopt_xdp(fd.as_raw_fd(), opt, &ring_size)?;
        }

        // 4. Get mmap offsets
        let offsets = getsockopt_mmap_offsets(fd.as_raw_fd())?;

        // 5. mmap each ring
        let map = |offsets: &XdpRingOffset, desc_size: usize, pgoff: u64| {
            mmap_ring(fd.as_raw_fd(), offsets, ring_size, desc_size, pgoff)
        };
        let umem_desc = size_of::<UmemDesc>();
        let packet_desc = size_of::<RxTxDesc>();
        let fill_map = map(&offsets.fr, umem_desc, XDP_PGOFF_FILL_RING)?;
        let completion_map = map(&offsets.cr, umem_desc, XDP_PGOFF_COMPLETION_RING)?;
        let rx_map = map(&offsets.rx, packet_desc, XDP_PGOFF_RX_RING)?;
        let tx_map = map(&offsets.tx, packet_desc, XDP_PGOFF_TX_RING)?;
        // SAFETY: each mapping is the named ring at `ring_size` entries,
        // kept alive by `_ring_mmaps`, and wrapped exactly once.
        let fill = unsafe { ProducerRing::from_mmap(fill_map.ptr, &offsets.fr, ring_size) };
        // SAFETY: as above.
        let completion =
            unsafe { ConsumerRing::from_mmap(completion_map.ptr, &offsets.cr, ring_size) };
        // SAFETY: as above.
        let rx = unsafe { ConsumerRing::from_mmap(rx_map.ptr, &offsets.rx, ring_size) };
        // SAFETY: as above.
        let tx = unsafe { ProducerRing::from_mmap(tx_map.ptr, &offsets.tx, ring_size) };

        // 6. Bind to NIC queue
        let addr = SockaddrXdp {
            sxdp_family: AF_XDP as u16,
            sxdp_flags: mode.flags(),
            sxdp_ifindex: ifindex,
            sxdp_queue_id: queue_id,
            sxdp_shared_umem_fd: 0,
        };
        // SAFETY: `fd` is valid; `addr` is a kernel-defined sockaddr_xdp struct.
        let ret = unsafe {
            libc::bind(
                fd.as_raw_fd(),
                &addr as *const _ as *const libc::sockaddr,
                std::mem::size_of::<SockaddrXdp>() as u32,
            )
        };
        if ret < 0 {
            return Err(std::io::Error::last_os_error());
        }

        Ok(Self {
            fd,
            fill,
            rx,
            tx,
            completion,
            scratch: Vec::new(),
            _ring_mmaps: [fill_map, completion_map, rx_map, tx_map],
            umem,
        })
    }

    /// Raw file descriptor (for `poll`/`epoll` if needed).
    pub fn fd(&self) -> i32 {
        self.fd.as_raw_fd()
    }

    /// The pool this socket's frames come from.
    pub fn umem(&self) -> &Arc<Umem> {
        &self.umem
    }

    /// Post up to `max` free frames to the FILL ring for the kernel to
    /// receive into, and wake the driver if it asked for that.
    pub fn refill(&mut self, max: u32) {
        let room = self.fill.room(max);
        self.umem.acquire_batch(room as usize, &mut self.scratch);
        let umem = &self.umem;
        // SAFETY: `lend` consumes each lease, so the frames are the
        // kernel's. There are at most `room`, so every one is published.
        unsafe {
            self.fill
                .produce(self.scratch.drain(..).map(|frame| umem.lend(frame)));
        }
        if self.fill.needs_wakeup() {
            kick_rx(self.fd.as_raw_fd());
        }
    }

    /// Take up to `max` received packets, or `None` when the RX ring is
    /// empty.
    pub fn receive(&mut self, max: u32) -> Option<FrameBatch> {
        let ready = self.rx.ready(max);
        if ready == 0 {
            return None;
        }
        let mut batch = FrameBatch::with_capacity(Arc::clone(&self.umem), ready as usize);
        self.rx
            .consume(ready, |desc| batch.push(desc.addr, desc.len));
        Some(batch)
    }

    /// Return transmitted frames from the COMPLETION ring to the pool.
    pub fn reclaim(&mut self) {
        let (umem, scratch) = (&self.umem, &mut self.scratch);
        self.completion
            .consume(u32::MAX, |addr| match umem.claim(addr, 0) {
                Some((frame, _)) => scratch.push(frame),
                None => tracing::warn!(addr, "completion outside the UMEM; dropping it"),
            });
        if !scratch.is_empty() {
            umem.release_all(scratch);
        }
    }
}

/// Resume the driver's RX/FILL processing. A non-blocking zero-length
/// `recvfrom` is the documented kick; it moves no data. Errors such as
/// `EAGAIN` are expected and ignored — the caller re-checks the flag on its
/// next pass.
fn kick_rx(fd: i32) {
    // SAFETY: `fd` is the live AF_XDP socket; all pointer args are null and
    // the length is 0, so the kernel touches no user buffer.
    unsafe {
        libc::recvfrom(
            fd,
            std::ptr::null_mut(),
            0,
            libc::MSG_DONTWAIT,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
    }
}

fn setsockopt_xdp<T>(fd: i32, optname: i32, value: &T) -> std::io::Result<()> {
    // SAFETY: `value` is live for the call and the length is its own size.
    let ret = unsafe {
        libc::setsockopt(
            fd,
            SOL_XDP,
            optname,
            std::ptr::from_ref(value).cast(),
            size_of::<T>() as u32,
        )
    };
    if ret < 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
    }
}

fn getsockopt_mmap_offsets(fd: i32) -> std::io::Result<XdpMmapOffsets> {
    let mut offsets = XdpMmapOffsets::default();
    let mut len = std::mem::size_of::<XdpMmapOffsets>() as u32;
    // SAFETY: offsets is valid, len is correct
    let ret = unsafe {
        libc::getsockopt(
            fd,
            SOL_XDP,
            XDP_MMAP_OFFSETS,
            &mut offsets as *mut _ as *mut libc::c_void,
            &mut len,
        )
    };
    if ret < 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(offsets)
    }
}

/// mmap a single ring region.
///
/// Ring size in bytes = offsets.desc + ring_size * descriptor size. The
/// kernel rejects (EINVAL) any request larger than the ring's page-aligned
/// allocation, so the size must be exact — no defensive padding.
fn mmap_ring(
    fd: i32,
    offsets: &XdpRingOffset,
    ring_size: u32,
    desc_size: usize,
    pgoff: u64,
) -> std::io::Result<MmapRegion> {
    let len = offsets.desc as usize + ring_size as usize * desc_size;

    // SAFETY: a fresh mapping chosen by the kernel; `pgoff` selects one of
    // the socket's rings.
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED | libc::MAP_POPULATE,
            fd,
            pgoff as i64,
        )
    };

    if ptr == libc::MAP_FAILED {
        return Err(std::io::Error::last_os_error());
    }

    Ok(MmapRegion {
        ptr: ptr as *mut u8,
        len,
    })
}
