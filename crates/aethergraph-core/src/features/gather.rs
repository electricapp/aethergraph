//! Shared io_uring gather for feature rows.
//!
//! `AsyncFeatureStore` reads through [`RowRings`] and each loader worker
//! through a lane of its own; both gather with [`uring_gather`], so the
//! O_DIRECT/buffered branching, buffer-lifetime rules, and dtype decode live
//! in one place.

#![cfg(target_os = "linux")]

use super::header::FeatureHeader;
use super::rows::{RowFile, RowIds};
use crate::graph::NodeId;
use crate::internal::aligned::DIRECT_IO_ALIGNMENT;
use crate::internal::uring::{RingPool, UringLane, batch_read, default_lanes, is_ring_unsupported};
use anyhow::{Context, Result};
use std::num::NonZeroUsize;
use std::os::unix::io::AsRawFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tracing::{trace, warn};

#[cfg(feature = "nvme-passthru")]
use crate::internal::nvme::{ExtentMap, NamespaceTarget};

/// Ring lanes reading one feature file, for as long as they can serve it.
pub(crate) struct RowRings {
    rows: Arc<RowFile>,
    lanes: RingPool<UringLane>,
    /// Set once the ring has failed in a way only a portable path can serve:
    /// polled I/O the filesystem refuses (`EOPNOTSUPP`), or an O_DIRECT
    /// alignment the device rejects (`EINVAL`).
    disabled: AtomicBool,
    /// Passthrough, tried before the ring when the file supports it.
    #[cfg(feature = "nvme-passthru")]
    nvme: Option<Arc<NvmeGather>>,
}

impl RowRings {
    /// `None` when the host has no usable ring. Lanes are named after
    /// `name`.
    pub(crate) fn open(rows: &Arc<RowFile>, name: &str) -> Option<Self> {
        let lane_rows = Arc::clone(rows);
        Some(Self {
            lanes: RingPool::new(default_lanes(), name, move |_| lane_rows.lane())?,
            rows: Arc::clone(rows),
            disabled: AtomicBool::new(false),
            #[cfg(feature = "nvme-passthru")]
            nvme: None,
        })
    }

    /// Try NVMe passthrough before the rings, where the file supports it.
    #[cfg(feature = "nvme-passthru")]
    pub(crate) fn with_passthrough(mut self) -> Self {
        self.nvme = NvmeGather::build(&self.rows).map(Arc::new);
        self
    }

    /// Gather `nodes` on a lane, or `None` when the caller's portable path
    /// must serve them.
    pub(crate) async fn gather(&self, nodes: &Arc<RowIds<'static>>) -> Result<Option<Vec<f32>>> {
        if self.disabled.load(Ordering::Relaxed) {
            return Ok(None);
        }
        self.settle(self.lanes.submit(self.job(nodes)).await.ok())
    }

    fn job(
        &self,
        nodes: &Arc<RowIds<'static>>,
    ) -> impl FnOnce(&mut UringLane) -> Result<Vec<f32>> + Send + use<> {
        let (rows, nodes) = (Arc::clone(&self.rows), Arc::clone(nodes));
        #[cfg(feature = "nvme-passthru")]
        let nvme = self.nvme.clone();
        move |lane| {
            // Passthrough lands rows in the lane's own aligned pool, which a
            // fall-through to the ring reuses.
            #[cfg(feature = "nvme-passthru")]
            if let Some(nvme) = &nvme
                && let Some(features) = nvme.gather(lane, &rows, &nodes)?
            {
                return Ok(features);
            }
            uring_gather(lane, &rows, &nodes)
        }
    }

    /// Tell a file the rings cannot serve from a read that failed. A missing
    /// answer means the lane died.
    fn settle(&self, gathered: Option<Result<Vec<f32>>>) -> Result<Option<Vec<f32>>> {
        match gathered.context("io_uring lane thread stopped before answering")? {
            Err(e) if is_ring_unsupported(&e) => {
                if !self.disabled.swap(true, Ordering::Relaxed) {
                    warn!("io_uring cannot serve this feature file ({e:#}); reading without it");
                }
                Ok(None)
            }
            gathered => gathered.map(Some),
        }
    }

    /// Behave as if the ring had just proved unable to serve this file.
    #[cfg(test)]
    pub(crate) fn disable(&self) {
        self.disabled.store(true, Ordering::Relaxed);
    }
}

/// NVMe passthrough gather backend: the store file's namespace geometry
/// and extent map, shared by every lane. Each lane opens its own reader
/// (char-device handle plus ring) on first use, so lanes never contend.
///
/// Built once when the feature store opens; used only when the whole
/// request is mapped, otherwise the caller stays on the io_uring O_DIRECT
/// path. The first device failure turns the backend off for good: the
/// caller re-reads that batch and every later one through io_uring.
#[cfg(feature = "nvme-passthru")]
pub(crate) struct NvmeGather {
    target: NamespaceTarget,
    extents: ExtentMap,
    disabled: AtomicBool,
}

#[cfg(feature = "nvme-passthru")]
impl NvmeGather {
    /// Probe the backend for `rows`. `None` when the layout or the platform
    /// can't support passthrough (rows that are not whole device blocks, not
    /// an NVMe namespace, CoW or unmappable filesystem, no `/dev/ng*`
    /// access) — the caller then relies on the io_uring path.
    pub(crate) fn build(rows: &RowFile) -> Option<Self> {
        let store_file = rows.direct()?;
        let target = NamespaceTarget::for_file(store_file)?;
        let extents = match ExtentMap::build(store_file, &target) {
            Ok(m) => m,
            Err(e) => {
                trace!("NVMe passthrough disabled: {e}");
                return None;
            }
        };
        // Rows and their start must be whole blocks for device reads to
        // line up.
        let (lba, header) = (u64::from(target.lba_bytes()), rows.header());
        if !header.features_start_offset.is_multiple_of(lba)
            || !(header.feature_size as u64).is_multiple_of(lba)
        {
            return None;
        }
        // Open one reader now so a node the process cannot use is found
        // at open time, not on the first batch.
        if let Err(e) = crate::internal::nvme::NvmeReader::open(&target) {
            trace!("NVMe passthrough disabled: {e:#}");
            return None;
        }
        Some(Self {
            target,
            extents,
            disabled: AtomicBool::new(false),
        })
    }

    /// Gather rows via NVMe passthrough into one contiguous decoded
    /// buffer, landing them in `lane`'s aligned pool.
    ///
    /// Reads are the same coalesced, repeat-free runs the io_uring path
    /// issues, cut only at extent boundaries and the longest command the
    /// device takes.
    ///
    /// `Ok(None)` sends the caller to the io_uring path for this batch: a
    /// row in a hole, a lane that cannot open its reader, or a failed
    /// command. The last two also disable the backend.
    pub(crate) fn gather(
        &self,
        lane: &mut UringLane,
        rows: &RowFile,
        nodes: &RowIds<'_>,
    ) -> Result<Option<Vec<f32>>> {
        if self.disabled.load(Ordering::Relaxed) || nodes.is_empty() {
            return Ok(None);
        }

        let landing = Landing::new(lane, rows.header(), nodes, true)?;
        let Some(reader) = lane.nvme_reader(&self.target) else {
            self.disable("a lane could not open its passthrough reader");
            return Ok(None);
        };
        let lba = u64::from(self.target.lba_bytes());
        let longest = u64::from(reader.max_transfer()) / lba * lba;
        let mut reqs: Vec<(u64, *mut u8, u32)> = Vec::with_capacity(landing.plan.runs.len());
        for (offset, dest, len) in landing.reads() {
            let mapped = self.extents.pieces(offset, len as u64, |device, at, len| {
                for cut in (0..len).step_by(longest as usize) {
                    reqs.push((
                        device + cut,
                        dest.wrapping_add((at + cut) as usize),
                        longest.min(len - cut) as u32,
                    ));
                }
            });
            if !mapped {
                return Ok(None);
            }
        }

        // SAFETY: every destination lies in the lane's pool, which the
        // exclusive `lane` borrow keeps alive and unmoved until this call
        // returns; `read_batch` reaps every submitted command before
        // returning, on success and on error.
        if let Err(e) = unsafe { reader.read_batch(&reqs) } {
            self.disable(&format!("{e:#}"));
            return Ok(None);
        }
        trace!(
            "Completed {} rows in {} passthrough reads",
            landing.plan.rows,
            reqs.len()
        );
        // SAFETY: `read_batch` returned Ok, so every run was read in full,
        // and nothing has touched the lane's pool since.
        Ok(Some(unsafe { landing.decode() }))
    }

    fn disable(&self, why: &str) {
        if !self.disabled.swap(true, Ordering::Relaxed) {
            warn!("NVMe passthrough gather disabled, using io_uring: {why}");
        }
    }
}

/// Largest single read a coalesced run may issue. Adjacent rows merge up
/// to this, so one request replaces many while each stays a size the
/// device queue splits cheaply.
const MAX_RUN_BYTES: usize = 1 << 20;

/// Where each requested row lands, and the reads that land them.
///
/// Distinct nodes are laid out back to back in ascending order, so rows
/// with consecutive IDs sit next to each other in the file *and* in the
/// landing buffer and merge into one read. A repeated node is read once.
struct LandingPlan {
    /// Landing position (in rows) of each requested node, in `nodes` order.
    slot_of: Vec<u32>,
    /// `(first node, landing position, rows)` per coalesced read.
    runs: Vec<(NodeId, u32, u32)>,
    /// Distinct rows landed.
    rows: usize,
}

impl LandingPlan {
    fn new(nodes: &[NodeId], row_bytes: NonZeroUsize) -> Self {
        let max_run_rows = (MAX_RUN_BYTES / row_bytes).max(1) as u32;
        // Positions packed with the node in the high half: one integer sort.
        let mut order: Vec<u64> = nodes
            .iter()
            .enumerate()
            .map(|(i, &n)| (u64::from(n) << 32) | i as u64)
            .collect();
        order.sort_unstable();

        let mut slot_of = vec![0u32; nodes.len()];
        let mut runs: Vec<(NodeId, u32, u32)> = Vec::new();
        let mut rows = 0u32;
        let mut prev: Option<NodeId> = None;
        for packed in order {
            let node = (packed >> 32) as NodeId;
            let idx = packed as u32 as usize;
            if prev != Some(node) {
                // Distinct rows land consecutively, so a run extends exactly
                // when the file rows are consecutive too.
                match runs.last_mut() {
                    Some((first, _, len))
                        if *len < max_run_rows
                            && u64::from(*first) + u64::from(*len) == u64::from(node) =>
                    {
                        *len += 1;
                    }
                    _ => runs.push((node, rows, 1)),
                }
                rows += 1;
                prev = Some(node);
            }
            slot_of[idx] = rows - 1;
        }
        Self {
            slot_of,
            runs,
            rows: rows as usize,
        }
    }

    /// Whether the rows land exactly in request order (ascending, no
    /// repeats), so the landing buffer already is the output layout.
    fn is_identity(&self) -> bool {
        self.rows == self.slot_of.len()
            && self
                .slot_of
                .iter()
                .enumerate()
                .all(|(i, &s)| s as usize == i)
    }
}

/// A [`LandingPlan`] bound to the lane memory its reads land in.
///
/// Distinct rows sit packed at `feature_size` stride — in the lane's
/// aligned pool under `direct_io`, in its scratch otherwise. The O_DIRECT
/// layout makes `feature_size` a multiple of the device alignment, so
/// packed rows stay aligned without padding each to a page.
struct Landing<'a> {
    header: &'a FeatureHeader,
    plan: LandingPlan,
    /// Start of the landing bytes. Stays put until the lane's next
    /// `direct_pool` or `scratch` call.
    base: *mut u8,
}

impl<'a> Landing<'a> {
    fn new(
        lane: &mut UringLane,
        header: &'a FeatureHeader,
        nodes: &RowIds<'_>,
        direct_io: bool,
    ) -> Result<Self> {
        let plan = LandingPlan::new(nodes, header.row_bytes());
        let feature_size = header.feature_size;
        let bytes = plan.rows.checked_mul(feature_size).ok_or_else(|| {
            anyhow::anyhow!(
                "buffer size overflow: {} rows * {} bytes",
                plan.rows,
                feature_size
            )
        })?;
        let base = if direct_io {
            // Whole rounded slots covering the packed rows.
            let slot = feature_size.next_multiple_of(DIRECT_IO_ALIGNMENT);
            let pool = lane.direct_pool(bytes.div_ceil(slot), feature_size)?;
            debug_assert!(pool.region_len() >= bytes);
            pool.region_ptr()
        } else {
            lane.scratch(bytes).as_mut_ptr()
        };
        Ok(Self { header, plan, base })
    }

    /// `(file offset, destination, length)` of each coalesced read.
    fn reads(&self) -> impl Iterator<Item = (u64, *mut u8, usize)> {
        let stride = self.header.feature_size;
        self.plan.runs.iter().map(move |&(first, at, len)| {
            (
                self.header.row_start(first),
                self.base.wrapping_add(at as usize * stride),
                len as usize * stride,
            )
        })
    }

    /// Decode the landed rows into one `f32` buffer in request order.
    ///
    /// # Safety
    /// Every read from [`Self::reads`] must have completed in full, with the
    /// lane's landing memory untouched since.
    unsafe fn decode(&self) -> Vec<f32> {
        let (stride, feature_dim) = (self.header.feature_size, self.header.feature_dim.get());
        // SAFETY: `new` sized the landing memory for the plan's rows, and
        // the caller guarantees the reads filled it.
        let landed =
            unsafe { std::slice::from_raw_parts(self.base.cast_const(), self.plan.rows * stride) };
        let decoder = self.header.dtype.row_decoder();
        let slots = &self.plan.slot_of;
        let row = |slot: u32| {
            let start = slot as usize * stride;
            &landed[start..start + stride]
        };
        if decoder.is_f32_passthrough() {
            // Both landing buffers are f32-aligned and the stride is a whole
            // number of lanes, so every row views as `[f32]` directly.
            if self.plan.is_identity() {
                return bytemuck::cast_slice(landed).to_vec();
            }
            let mut features: Vec<f32> = Vec::with_capacity(slots.len() * feature_dim);
            for &slot in slots {
                features.extend_from_slice(bytemuck::cast_slice(row(slot)));
            }
            return features;
        }
        let mut features = vec![0f32; slots.len() * feature_dim];
        if self.plan.is_identity() {
            decoder.decode_row(landed, &mut features);
        } else {
            for (out, &slot) in features.chunks_exact_mut(feature_dim).zip(slots) {
                decoder.decode_row(row(slot), out);
            }
        }
        features
    }
}

/// Read the rows of `nodes` through `lane`'s ring and decode them into one
/// contiguous `f32` buffer in `nodes` order.
///
/// Runs of consecutive node IDs merge into single reads (see
/// [`LandingPlan`]), and the whole batch goes through one pipelined
/// [`batch_read`] submission. `lane` must come from [`RowFile::lane`] on
/// this `rows`: its ring reads the descriptor registered there.
pub(crate) fn uring_gather(
    lane: &mut UringLane,
    rows: &RowFile,
    nodes: &RowIds<'_>,
) -> Result<Vec<f32>> {
    if nodes.is_empty() {
        return Ok(Vec::new());
    }

    let landing = Landing::new(lane, rows.header(), nodes, rows.direct().is_some())?;
    let reads: Vec<(u64, *mut u8, usize)> = landing.reads().collect();
    let fd = rows.ring_file().as_raw_fd();
    // SAFETY: every destination lies in the lane's pool or scratch, which
    // nothing touches until this call returns; batch_read reaps every
    // submitted completion before returning — on success AND on error.
    unsafe { batch_read(&mut lane.handle, fd, &reads)? };
    trace!(
        "Completed {} rows in {} reads via io_uring",
        landing.plan.rows,
        reads.len()
    );
    // SAFETY: batch_read returned Ok, so every run was read in full, and
    // nothing has touched the lane's landing memory since.
    Ok(unsafe { landing.decode() })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan_of(nodes: &[NodeId], row_bytes: usize) -> LandingPlan {
        LandingPlan::new(nodes, NonZeroUsize::new(row_bytes).unwrap())
    }

    #[test]
    fn plan_merges_consecutive_ids_and_reads_repeats_once() {
        let plan = plan_of(&[7, 3, 4, 5, 9, 4, 10, 3], 16);
        assert_eq!(plan.rows, 6); // 3 4 5 7 9 10
        assert_eq!(plan.runs, vec![(3, 0, 3), (7, 3, 1), (9, 4, 2)]);
        assert_eq!(plan.slot_of, vec![3, 0, 1, 2, 4, 1, 5, 0]);
        assert!(!plan.is_identity());
        assert!(plan_of(&[1, 2, 5], 16).is_identity());
        assert!(!plan_of(&[1, 1], 16).is_identity());
    }

    #[test]
    fn plan_caps_a_run_at_the_read_limit() {
        let rows = MAX_RUN_BYTES / 4096;
        let nodes: Vec<NodeId> = (0..rows as u32 * 2 + 1).collect();
        let plan = plan_of(&nodes, 4096);
        let lens: Vec<u32> = plan.runs.iter().map(|r| r.2).collect();
        assert_eq!(lens, vec![rows as u32, rows as u32, 1]);
        assert!(plan.is_identity());
    }
}
