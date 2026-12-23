//! NUMA placement hooks — steer ring allocations onto specific nodes.
//!
//! Both are [`HookSpan::Mapping`] hooks: the policy is in place before any
//! page is faulted in, so the first touch puts each page on its node. That
//! span also covers whole pages, which `mbind` needs — it splits the VMA at
//! its range's ends, and a hugetlb VMA refuses that inside a huge page.

use crate::{HookError, HookSpan, MemoryHook, numa};

/// Places the region on one NUMA node, spilling to others once that node is
/// full.
///
/// The canonical use is DMA locality: memory served by a NIC (RDMA MRs,
/// AF_XDP UMEM) belongs on the NIC's node so device reads never cross
/// the socket interconnect.
pub struct NumaBindHook {
    node: u32,
}

impl NumaBindHook {
    /// Bind to `node` (as reported by e.g. a device's sysfs `numa_node`).
    pub const fn new(node: u32) -> Self {
        Self { node }
    }
}

impl MemoryHook for NumaBindHook {
    fn on_alloc(&self, ptr: *mut u8, size: usize) -> Result<(), HookError> {
        // A strict bind would send an oversized region to the OOM killer
        // while it is populated.
        numa::prefer_region(ptr, size, self.node)
    }

    fn on_dealloc(&self, _ptr: *mut u8, _size: usize) {
        // Policy dies with the mapping; nothing to undo.
    }

    fn span(&self) -> HookSpan {
        HookSpan::Mapping
    }
}

/// Interleaves the region page-round-robin across NUMA nodes so no single
/// memory controller carries every reader of a shared table.
pub struct NumaInterleaveHook {
    nodes: Vec<u32>,
}

impl NumaInterleaveHook {
    /// Interleave across every node that has both CPUs and memory
    /// ([`numa::placement_nodes`]).
    pub fn all_nodes() -> Self {
        Self {
            nodes: numa::placement_nodes(),
        }
    }

    /// Interleave across a caller-chosen node set.
    pub fn new(nodes: Vec<u32>) -> Self {
        Self { nodes }
    }
}

impl MemoryHook for NumaInterleaveHook {
    fn on_alloc(&self, ptr: *mut u8, size: usize) -> Result<(), HookError> {
        // With one node there is nowhere else to place a page; skip the
        // syscall rather than report a meaningless success or refusal.
        if numa::num_nodes() == 1 {
            return Ok(());
        }
        numa::interleave_region(ptr, size, &self.nodes)
    }

    fn on_dealloc(&self, _ptr: *mut u8, _size: usize) {
        // Policy dies with the mapping; nothing to undo.
    }

    fn span(&self) -> HookSpan {
        HookSpan::Mapping
    }
}
