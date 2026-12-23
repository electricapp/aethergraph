//! CUDA row validation and feature compaction kernel.
//!
//! After a batch's READs land in the VRAM staging region, this kernel runs on
//! the GPU to:
//! 1. Recompute each slot's stamp from the version and payload received, and
//!    compare it with the stamp the slot carries
//! 2. Compact the features of matching rows into the caller's output
//! 3. Give the others a verdict: read again, or never written
//!
//! The CUDA source lives in `validate_and_compact.cu` alongside this file.
//!
//! One warp per row, so the staged reads and the compacted write are
//! coalesced; the grid is sized in warps and grid-strides. Rows listed by
//! [`SeqlockValidator::rejected_rows`] hold undefined bytes in the output: a
//! row is copied while its stamp is still being summed rather than pay a second
//! pass over it.
//!
//! # K5.0 — captured launch graphs
//!
//! Every validate launches the kernel directly.
//! [`SeqlockValidator::set_use_graph`] switches to replaying one captured
//! [`CudaGraph`] instead. A graph freezes its kernel's parameters, so the
//! replayed entry reads the batch — staging, output, row count — from a
//! host-mapped control block: one capture serves every batch size and output
//! buffer. RDMA READs stay outside the graph.
//!
//! The rejected count comes back through the same control block, so the host
//! reads it after the stream synchronizes with no copy.

use crate::gpu::driver::MappedHost;
use crate::rdma::layout::{RowState, SlotGeometry};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaGraph, CudaSlice, CudaStream, DevicePtr, DevicePtrMut,
    PushKernelArg, sys,
};
use std::mem::offset_of;
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

pub(super) const KERNEL_SRC: &str = concat!(
    include_str!("../common.cuh"),
    "\n",
    include_str!("validate_and_compact.cu")
);

/// Ceiling on the validate grid; 4096 blocks of 8 warps oversubscribes any
/// current part, and the kernel's grid-stride loop takes the rest.
const MAX_VALIDATE_BLOCKS: u32 = 4096;

/// Alignment the kernel's `.v4` loads and stores need from every base.
const VECTOR_ALIGN: u64 = 16;

/// The staged slots a validate reads: `rows` of them at the geometry's
/// stride. Construction is the proof the kernel's reads stay inside and its
/// vector loads are aligned; `'a` ties the region to the allocation behind it.
#[derive(Debug, Clone, Copy)]
pub struct StagingRegion<'a> {
    base: u64,
    rows: usize,
    geometry: SlotGeometry,
    _alloc: std::marker::PhantomData<&'a ()>,
}

impl StagingRegion<'_> {
    /// Describe `rows` staged slots at `geometry`.
    ///
    /// `base` must be 16-byte aligned — with the geometry's 16-aligned stride
    /// that keeps every payload on a vector boundary.
    ///
    /// # Safety
    /// `[base, base + rows * stride)` must be device memory on the validator's
    /// context that stays allocated for the lifetime the returned region
    /// carries.
    pub unsafe fn new(
        base: u64,
        rows: usize,
        geometry: SlotGeometry,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if !base.is_multiple_of(VECTOR_ALIGN) {
            return Err(
                format!("staging pointer {base:#x} is not {VECTOR_ALIGN}-byte aligned").into(),
            );
        }
        if i32::try_from(rows).is_err() {
            return Err(format!("{rows} staging rows exceed the kernel's i32 index").into());
        }
        Ok(Self {
            base,
            rows,
            geometry,
            _alloc: std::marker::PhantomData,
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn geometry(&self) -> &SlotGeometry {
        &self.geometry
    }
}

/// Batch parameters for a replayed launch, and the rejected count for both
/// kinds. Mirrors `ValidateControl` in validate_and_compact.cu.
#[repr(C)]
struct ValidateControl {
    staging: AtomicU64,
    output: AtomicU64,
    row_state: AtomicU64,
    batch_size: AtomicI32,
    /// Device → host: rows of the last batch not accepted.
    rejected: AtomicI32,
}

const _: () = assert!(size_of::<ValidateControl>() == 32);
const _: () = assert!(offset_of!(ValidateControl, row_state) == 16);
const _: () = assert!(offset_of!(ValidateControl, rejected) == 28);

/// What a verdict the kernel left stands for; anything unknown is not accepted.
fn row_state(verdict: i32) -> RowState {
    [RowState::Stable, RowState::Unwritten]
        .into_iter()
        .find(|&state| state as i32 == verdict)
        .unwrap_or(RowState::Contended)
}

/// A graph of one replayed launch.
struct CapturedValidate(CudaGraph);

// SAFETY: the graph and its exec handle are owned by the validator and only
// launched through `&mut SeqlockValidator`, so uses are serialized; the CUDA
// objects themselves are not tied to a thread.
unsafe impl Send for CapturedValidate {}

/// GPU-side row validator and feature compactor.
pub struct SeqlockValidator {
    stream: Arc<CudaStream>,
    func: CudaFunction,
    replay_func: CudaFunction,
    /// One verdict per row; its length is the row capacity.
    row_state: CudaSlice<i32>,
    geometry: SlotGeometry,
    control: MappedHost,
    graph: Option<CapturedValidate>,
}

impl SeqlockValidator {
    /// Compile the validation kernel for `geometry`'s slots, with room to
    /// judge `max_rows` rows.
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        max_rows: usize,
        geometry: &SlotGeometry,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let module = super::load_unit(ctx, KERNEL_SRC)?;
        Ok(Self {
            stream: stream.clone(),
            func: module.load_function("validate_and_compact")?,
            replay_func: module.load_function("validate_and_compact_replay")?,
            row_state: stream.alloc_zeros(max_rows.max(1))?,
            geometry: *geometry,
            control: MappedHost::zeroed(ctx, size_of::<ValidateControl>())?,
            graph: None,
        })
    }

    /// Replay a captured graph for every later validate, or go back to
    /// direct launches (the default).
    ///
    /// Capturing needs a stream of its own: the legacy default stream cannot
    /// be captured, and asking for it is an error, as is a driver that
    /// refuses the capture.
    pub fn set_use_graph(&mut self, enabled: bool) -> Result<(), Box<dyn std::error::Error>> {
        self.graph = if enabled { Some(self.capture()?) } else { None };
        Ok(())
    }

    /// Whether validates replay a captured graph.
    pub fn has_captured_graph(&self) -> bool {
        self.graph.is_some()
    }

    /// Rows a validate can take.
    pub fn max_rows(&self) -> usize {
        self.row_state.len()
    }

    /// Grow so `needed` rows fit. On an error the capacity is unchanged.
    pub fn ensure_capacity(&mut self, needed: usize) -> Result<(), Box<dyn std::error::Error>> {
        if needed > self.max_rows() {
            self.row_state = self.stream.alloc_zeros(needed.next_power_of_two())?;
        }
        Ok(())
    }

    /// Validate the first `batch_size` rows of `staging`, compacting them
    /// into `out`; returns how many were not accepted.
    ///
    /// `out` is row-major, `feature_dim` wide. The stream has synchronized
    /// when this returns, so rows not listed by [`Self::rejected_rows`] are
    /// complete.
    pub fn validate(
        &mut self,
        staging: &StagingRegion<'_>,
        batch_size: usize,
        out: &mut impl DevicePtrMut<f32>,
    ) -> Result<usize, Box<dyn std::error::Error>> {
        if staging.geometry != self.geometry {
            return Err(format!(
                "staging geometry {:?} differs from the validator's {:?}",
                staging.geometry, self.geometry
            )
            .into());
        }
        if batch_size > self.max_rows().min(staging.rows) {
            return Err(format!(
                "batch_size {batch_size} exceeds {} validator rows / {} staging rows",
                self.max_rows(),
                staging.rows
            )
            .into());
        }
        let needed = batch_size
            .checked_mul(self.geometry.feature_dim())
            .ok_or("output size overflows usize")?;
        if out.len() < needed {
            return Err(format!("output holds {} f32, needs {needed}", out.len()).into());
        }
        if batch_size == 0 {
            return Ok(0);
        }

        // `_record` orders later uses of `out` after the kernel, on every
        // path out of here.
        let (output, _record) = out.device_ptr_mut(&self.stream);
        if !output.is_multiple_of(VECTOR_ALIGN) {
            return Err(format!("output {output:#x} is not {VECTOR_ALIGN}-byte aligned").into());
        }
        let row_state = {
            let (ptr, _record) = self.row_state.device_ptr(&self.stream);
            ptr
        };
        // In range: `StagingRegion` bounds the row count.
        let batch = batch_size as i32;

        // The previous validate synchronized, so no kernel is using these.
        let control = self.control();
        control.rejected.store(0, Ordering::Relaxed);
        if let Some(CapturedValidate(graph)) = &self.graph {
            control.staging.store(staging.base, Ordering::Relaxed);
            control.output.store(output, Ordering::Relaxed);
            control.row_state.store(row_state, Ordering::Relaxed);
            control.batch_size.store(batch, Ordering::Relaxed);
            graph.launch()?;
        } else {
            let rejected = self.control.device() + offset_of!(ValidateControl, rejected) as u64;
            let (feature_dim, slot_size) = self.kernel_geometry();
            // SAFETY: args match validate_and_compact. The staging reads stay
            // in the region `StagingRegion` vouches for (batch_size <= rows at
            // the geometry's stride, tail inside the stride); `out` and the
            // verdicts hold `batch_size` rows.
            unsafe {
                self.stream
                    .launch_builder(&self.func)
                    .arg(&staging.base)
                    .arg(&output)
                    .arg(&row_state)
                    .arg(&rejected)
                    .arg(&feature_dim)
                    .arg(&batch)
                    .arg(&slot_size)
                    .launch(super::warp_per_row(batch_size, MAX_VALIDATE_BLOCKS))?;
            }
        }
        self.stream.synchronize()?;
        Ok(usize::try_from(control.rejected.load(Ordering::Relaxed))?)
    }

    /// Feature dim and slot stride as the kernels take them.
    fn kernel_geometry(&self) -> (i32, i32) {
        // `SlotGeometry` bounds the stride, and so the dim, by i32::MAX.
        (
            self.geometry.feature_dim() as i32,
            self.geometry.stride() as i32,
        )
    }

    fn control(&self) -> &ValidateControl {
        // SAFETY: the mapping is page-aligned, zero-initialized, and sized
        // for the block, whose fields are atomics, so sharing it with the
        // device is sound.
        unsafe { self.control.host().cast::<ValidateControl>().as_ref() }
    }

    /// Capture the replayed entry, its grid sized for the current capacity;
    /// the grid-stride loop covers any later growth.
    fn capture(&self) -> Result<CapturedValidate, Box<dyn std::error::Error>> {
        if self.stream.cu_stream().is_null() {
            return Err("the legacy default stream cannot be captured".into());
        }
        let control = self.control.device();
        let (feature_dim, slot_size) = self.kernel_geometry();
        // Thread-local mode: CUDA calls other threads make meanwhile are
        // unaffected.
        self.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        // SAFETY: args match validate_and_compact_replay. Capturing runs
        // nothing; each replay reads a batch `validate` has checked. Raw
        // addresses, so no event bookkeeping enters the graph.
        let launched = unsafe {
            self.stream
                .launch_builder(&self.replay_func)
                .arg(&control)
                .arg(&feature_dim)
                .arg(&slot_size)
                .launch(super::warp_per_row(self.max_rows(), MAX_VALIDATE_BLOCKS))
        };
        // End the capture whether or not the launch was accepted.
        let graph = self.stream.end_capture(sys::CUgraphInstantiate_flags(0));
        launched?;
        let graph = graph?.ok_or("stream capture produced no graph")?;
        graph.upload()?;
        Ok(CapturedValidate(graph))
    }

    /// Stream used by this validator (for callers that need stream-ordered access).
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// Slot layout this validator reads.
    pub fn geometry(&self) -> &SlotGeometry {
        &self.geometry
    }

    /// The rows the last `batch_size`-row validate did not accept, in order,
    /// each with why.
    pub fn rejected_rows(
        &self,
        batch_size: usize,
    ) -> Result<Vec<(usize, RowState)>, Box<dyn std::error::Error>> {
        let verdicts = self
            .row_state
            .try_slice(0..batch_size)
            .ok_or_else(|| format!("batch_size {batch_size} exceeds {} rows", self.max_rows()))?;
        let mut host = vec![0i32; batch_size];
        self.stream.memcpy_dtoh(&verdicts, &mut host)?;
        Ok(host
            .iter()
            .map(|&verdict| row_state(verdict))
            .enumerate()
            .filter(|&(_, state)| state != RowState::Stable)
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_verdicts_are_not_accepted() {
        for state in [RowState::Stable, RowState::Contended, RowState::Unwritten] {
            assert_eq!(row_state(state as i32), state);
        }
        assert_eq!(row_state(-1), RowState::Contended);
    }

    /// Refused before any pointer is used, so no device is needed.
    #[test]
    fn staging_refuses_what_the_kernel_cannot_read() {
        let g = SlotGeometry::packed(128).unwrap();
        // SAFETY: construction is refused before the pointer is used.
        assert!(unsafe { StagingRegion::new(0x1008, 4, g) }.is_err());
        // SAFETY: as above.
        assert!(unsafe { StagingRegion::new(0x1000, i32::MAX as usize + 1, g) }.is_err());
        // SAFETY: never launched.
        let ok = unsafe { StagingRegion::new(0x1000, 4, g) }.unwrap();
        assert_eq!(ok.rows(), 4);
        assert_eq!(ok.geometry(), &g);
    }
}
