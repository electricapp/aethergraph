//! AF_XDP kernel constants not yet exported by libc 0.2.
//!
//! These come from `linux/if_xdp.h` and `linux/socket.h`.
//! Pinned to kernel 5.10+ ABI (stable since 2020).

/// Address family for XDP sockets.
pub const AF_XDP: i32 = 44;

/// Socket option level for XDP.
pub const SOL_XDP: i32 = 283;

// --- setsockopt / getsockopt option names ---

/// Get mmap offsets for all rings.
pub const XDP_MMAP_OFFSETS: i32 = 1;

/// Set RX ring size.
pub const XDP_RX_RING: i32 = 2;

/// Set TX ring size.
pub const XDP_TX_RING: i32 = 3;

/// Register UMEM area with the socket.
pub const XDP_UMEM_REG: i32 = 4;

/// Set UMEM fill ring size.
pub const XDP_UMEM_FILL_RING: i32 = 5;

/// Set UMEM completion ring size.
pub const XDP_UMEM_COMPLETION_RING: i32 = 6;

// --- mmap page offsets (pgoff parameter) ---

/// mmap pgoff for the RX ring.
pub const XDP_PGOFF_RX_RING: u64 = 0;

/// mmap pgoff for the TX ring.
pub const XDP_PGOFF_TX_RING: u64 = 0x80000000;

/// mmap pgoff for the FILL ring.
pub const XDP_PGOFF_FILL_RING: u64 = 0x100000000;

/// mmap pgoff for the COMPLETION ring.
pub const XDP_PGOFF_COMPLETION_RING: u64 = 0x180000000;

// --- bind flags ---

/// Share UMEM between multiple sockets.
pub const XDP_SHARED_UMEM: u16 = 1 << 0;

/// Copy mode (fallback when zero-copy not available).
pub const XDP_COPY: u16 = 1 << 1;

/// Zero-copy mode.
pub const XDP_ZEROCOPY: u16 = 1 << 2;

/// Let the driver go idle and raise [`XDP_RING_NEED_WAKEUP`]. The kernel
/// never sets that flag on a socket bound without this one.
pub const XDP_USE_NEED_WAKEUP: u16 = 1 << 3;

// --- Ring flags (in each ring's `flags` field) ---

/// Set by the kernel in a ring's `flags` field when the driver needs a
/// syscall to resume processing that ring (zero-copy / busy-poll drivers stop
/// draining FILL/TX once caught up). When observed, the userspace side must
/// issue `recvfrom`/`sendto` to kick the driver, or the ring livelocks.
pub const XDP_RING_NEED_WAKEUP: u32 = 1 << 0;
