//! Read-through staging tier in front of a remote feature table.
//!
//! Holds the features of nodes `0..num_rows` in managed memory
//! ([`ManagedFeatures`]), which the driver pages between VRAM and host, so
//! the tier can be larger than the card. A batch takes the rows already held
//! from here, fetches only the rest, and leaves what it fetched behind for
//! the next batch. Order the graph so hot nodes come first and the tier
//! catches them.
//!
//! A held row is served as it was first fetched until
//! [`StagingTier::invalidate`]; the remote table's later writes are not
//! seen. Use it for features that do not change during a run, or invalidate
//! when they do.

use std::io;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream, sys};

use super::kernels::rows::{RowCopier, RowPairs};
use super::uvm::ManagedFeatures;

/// Which rows of the tier hold their node's features.
struct Held {
    bits: Vec<u64>,
    rows: usize,
}

/// Where each row of one batch comes from and goes.
#[derive(Debug, Default, PartialEq, Eq)]
struct Plan {
    /// Staged row → output row.
    hits: RowPairs,
    /// Nodes to fetch, in fetch order.
    misses: Vec<u32>,
    /// Fetched row → output row.
    placed: RowPairs,
    /// Fetched row → staged row. No staged row appears twice, even when the
    /// batch repeats a node.
    admitted: RowPairs,
}

impl Held {
    fn new(rows: usize) -> Self {
        Self {
            bits: vec![0; rows.div_ceil(64)],
            rows,
        }
    }

    fn contains(&self, node: u32) -> bool {
        let node = node as usize;
        node < self.rows && self.bits[node / 64] >> (node % 64) & 1 != 0
    }

    fn remove(&mut self, node: u32) {
        self.bits[node as usize / 64] &= !(1 << (node % 64));
    }

    fn clear(&mut self) {
        self.bits.fill(0);
    }

    /// Split a batch, marking what it will admit as held. If the batch then
    /// fails, [`Self::remove`] each admitted row.
    fn plan(&mut self, node_ids: &[u32]) -> Plan {
        let mut plan = Plan::default();
        // Rows admitted by this batch are not readable until it completes,
        // so hits are judged against the state before it.
        for (out, &node) in (0u32..).zip(node_ids) {
            if self.contains(node) {
                plan.hits.push(node, out);
            } else {
                plan.placed.push(plan.misses.len() as u32, out);
                plan.misses.push(node);
            }
        }
        for (fetched, &node) in (0u32..).zip(&plan.misses) {
            if (node as usize) < self.rows && !self.contains(node) {
                self.bits[node as usize / 64] |= 1 << (node % 64);
                plan.admitted.push(fetched, node);
            }
        }
        plan
    }
}

/// Managed-memory feature rows, filled as batches miss them.
pub struct StagingTier {
    rows: ManagedFeatures,
    held: Held,
    copier: RowCopier,
    stream: Arc<CudaStream>,
}

impl StagingTier {
    /// Attach room for nodes `0..num_rows`, copying on `stream`.
    pub fn new(
        ctx: &Arc<CudaContext>,
        device: sys::CUdevice,
        stream: &Arc<CudaStream>,
        num_rows: usize,
        row_bytes: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Ok(Self {
            rows: ManagedFeatures::new(ctx, device, num_rows, row_bytes)?,
            held: Held::new(num_rows),
            copier: RowCopier::new(ctx, stream, row_bytes)?,
            stream: stream.clone(),
        })
    }

    /// Migrate the held rows among `node_ids` onto the device, on `stream`.
    /// Rows not held have nothing to migrate: their batch fetches them.
    pub fn prefetch(&self, node_ids: &[u32], stream: &Arc<CudaStream>) -> io::Result<()> {
        let held: Vec<u32> = node_ids
            .iter()
            .copied()
            .filter(|&node| self.held.contains(node))
            .collect();
        self.rows.prefetch_rows(&held, stream)
    }

    /// Forget every row, so later batches fetch them afresh.
    pub fn invalidate(&mut self) {
        self.held.clear();
    }

    /// Write `node_ids`' rows to `out`, calling `fetch` at most once for the
    /// ones not held. The copies have completed when this returns.
    ///
    /// `fetch(nodes, at)` must leave `nodes`' rows complete at `at`. It is
    /// handed `out` when the whole batch misses, and `scratch` otherwise.
    ///
    /// # Safety
    /// `out` and `scratch` must be 16-byte aligned device memory on this
    /// tier's context with room for `node_ids.len()` rows each, not
    /// overlapping, and used by nothing else until this returns.
    pub(super) unsafe fn fill(
        &mut self,
        node_ids: &[u32],
        out: sys::CUdeviceptr,
        scratch: sys::CUdeviceptr,
        fetch: impl FnOnce(&[u32], sys::CUdeviceptr) -> Result<(), Box<dyn std::error::Error>>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let plan = self.held.plan(node_ids);
        // SAFETY: forwarded contract.
        let filled = unsafe { self.run(&plan, out, scratch, fetch) };
        if filled.is_err() {
            for (_, node) in plan.admitted.iter() {
                self.held.remove(node);
            }
        }
        filled
    }

    /// # Safety
    /// As [`Self::fill`], with `plan` made for that batch.
    unsafe fn run(
        &self,
        plan: &Plan,
        out: sys::CUdeviceptr,
        scratch: sys::CUdeviceptr,
        fetch: impl FnOnce(&[u32], sys::CUdeviceptr) -> Result<(), Box<dyn std::error::Error>>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let staged = self.rows.device_ptr();
        let all_missed = plan.hits.is_empty();
        if !plan.misses.is_empty() {
            // With no hits the fetch order is the output order.
            let fetched = if all_missed { out } else { scratch };
            fetch(&plan.misses, fetched)?;
            // SAFETY: the plan's fetched rows are below `misses.len()` and
            // its staged rows below the tier's row count, each once.
            unsafe { self.copier.copy(fetched, staged, &plan.admitted)? };
            if !all_missed {
                // SAFETY: as above; output rows are batch positions, once
                // each, and the caller sized `out` for the batch.
                unsafe { self.copier.copy(fetched, out, &plan.placed)? };
            }
        }
        // SAFETY: as above. Hits exclude rows admitted by this batch.
        unsafe { self.copier.copy(staged, out, &plan.hits)? };
        self.stream.synchronize()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pairs(list: &[(u32, u32)]) -> RowPairs {
        let mut pairs = RowPairs::default();
        for &(src, dst) in list {
            pairs.push(src, dst);
        }
        pairs
    }

    #[test]
    fn a_cold_batch_fetches_everything_and_admits_what_fits() {
        let mut held = Held::new(100);
        let plan = held.plan(&[7, 250, 99]);
        assert!(plan.hits.is_empty());
        assert_eq!(plan.misses, [7, 250, 99]);
        assert_eq!(plan.placed, pairs(&[(0, 0), (1, 1), (2, 2)]));
        // Node 250 is past the tier.
        assert_eq!(plan.admitted, pairs(&[(0, 7), (2, 99)]));
    }

    #[test]
    fn a_warm_batch_fetches_only_what_is_missing() {
        let mut held = Held::new(100);
        held.plan(&[7, 99]);
        let plan = held.plan(&[3, 99, 250, 7]);
        assert_eq!(plan.hits, pairs(&[(99, 1), (7, 3)]));
        assert_eq!(plan.misses, [3, 250]);
        assert_eq!(plan.placed, pairs(&[(0, 0), (1, 2)]));
        assert_eq!(plan.admitted, pairs(&[(0, 3)]));
    }

    /// Two copies into one staged row could interleave two versions of it.
    #[test]
    fn a_repeated_node_is_admitted_once() {
        let mut held = Held::new(100);
        let plan = held.plan(&[5, 5, 5]);
        assert_eq!(plan.misses, [5, 5, 5]);
        assert_eq!(plan.admitted, pairs(&[(0, 5)]));
    }

    #[test]
    fn rows_leave_one_by_one_or_all_at_once() {
        let mut held = Held::new(130);
        held.plan(&[63, 64, 129]);
        held.remove(64);
        assert!(held.contains(63) && !held.contains(64) && held.contains(129));
        held.clear();
        assert!((0..130).all(|node| !held.contains(node)));
    }
}
