//! K4.3 — `IORING_REGISTER_PBUF_RING` provided-buffer registration.
//!
//! [`crate::internal::uring::UringHandle`] uses this to register a
//! userspace-backed descriptor ring and landing buffers, allowing the kernel
//! to pick a landing buffer per completion without userspace free-list
//! arbitration. The ring entry itself is `io_uring::types::BufRingEntry`.

/// Registration parameters for `IORING_REGISTER_PBUF_RING`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProvidedBufferRingSpec {
    /// Buffer group id (`bgid`) referenced by SQEs with `IOSQE_BUFFER_SELECT`.
    pub bgid: u16,
    /// Number of entries in the ring (power of two on modern kernels).
    pub entries: u16,
    /// Ring flags (`IOU_PBUF_RING_MMAP` when the kernel maps the ring).
    pub flags: u16,
}

impl ProvidedBufferRingSpec {
    /// Construct a non-mmap userspace-backed ring of `entries` buffers.
    #[must_use]
    pub const fn userspace(bgid: u16, entries: u16) -> Self {
        Self {
            bgid,
            entries,
            flags: 0,
        }
    }

    /// True when `entries` is a non-zero power of two (kernel requirement).
    #[must_use]
    pub const fn entries_ok(self) -> bool {
        self.entries != 0 && self.entries.is_power_of_two()
    }
}

// Wired via `UringHandle::register_provided_buffer_ring` + `read_buffer_select`.
// Pair with DEFER_TASKRUN RingPool for completion work off the app thread.
// TODO(HARDWARE): end-to-end BUFFER_SELECT under load on a rooted Linux VM
// (≥5.19); assert CQE bids land in the published ring without userspace
// free-list pops.

#[cfg(test)]
mod tests {
    use super::ProvidedBufferRingSpec;

    #[test]
    fn provided_ring_requires_power_of_two_entries() {
        assert!(ProvidedBufferRingSpec::userspace(1, 64).entries_ok());
        assert!(!ProvidedBufferRingSpec::userspace(1, 0).entries_ok());
        assert!(!ProvidedBufferRingSpec::userspace(1, 3).entries_ok());
    }
}
