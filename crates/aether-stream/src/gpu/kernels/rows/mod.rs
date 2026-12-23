//! Indexed row copies between device buffers.
//!
//! The staging tier serves a batch from two places — rows it already holds
//! and rows just fetched — so each lands at its own position in the output.
//! One launch moves a whole list of `(source row, destination row)` pairs.

use cudarc::driver::{CudaContext, CudaFunction, CudaStream, PushKernelArg, sys};
use std::sync::Arc;

pub(super) const KERNEL_SRC: &str = concat!(
    include_str!("../common.cuh"),
    "\n",
    include_str!("copy_rows.cu")
);

/// Ceiling on the grid; the kernel grid-strides past it.
const MAX_COPY_BLOCKS: u32 = 4096;

/// Row pairs to copy: `src[i]` to `dst[i]`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct RowPairs {
    src: Vec<u32>,
    dst: Vec<u32>,
}

impl RowPairs {
    pub fn push(&mut self, src: u32, dst: u32) {
        self.src.push(src);
        self.dst.push(dst);
    }

    pub fn len(&self) -> usize {
        self.src.len()
    }

    pub fn is_empty(&self) -> bool {
        self.src.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (u32, u32)> {
        self.src.iter().copied().zip(self.dst.iter().copied())
    }
}

/// Compiled row copier for rows of a fixed width.
pub struct RowCopier {
    stream: Arc<CudaStream>,
    func: CudaFunction,
    row_words: i32,
}

impl RowCopier {
    /// Compile the kernel for rows of `row_bytes`, a multiple of 4.
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        row_bytes: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if row_bytes == 0 || !row_bytes.is_multiple_of(4) {
            return Err(format!("row width {row_bytes} is not a whole number of f32").into());
        }
        Ok(Self {
            stream: stream.clone(),
            func: super::load_unit(ctx, KERNEL_SRC)?.load_function("copy_rows")?,
            row_words: i32::try_from(row_bytes / 4)?,
        })
    }

    /// Enqueue a copy of every pair from the rows at `src` to those at `dst`.
    ///
    /// # Safety
    /// Both bases must be 16-byte aligned device-accessible memory on this
    /// copier's context holding every row the pairs name, and stay allocated
    /// until the stream has run the copy. No destination row may appear
    /// twice, or overlap a source row. Work on other streams that touches
    /// either side must be ordered by the caller.
    pub unsafe fn copy(
        &self,
        src: sys::CUdeviceptr,
        dst: sys::CUdeviceptr,
        pairs: &RowPairs,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if pairs.is_empty() {
            return Ok(());
        }
        let count = i32::try_from(pairs.len())?;
        let src_rows = self.stream.clone_htod(&pairs.src)?;
        let dst_rows = self.stream.clone_htod(&pairs.dst)?;
        // SAFETY: arguments match copy_rows; both index arrays hold `count`
        // entries and free behind the launch in stream order. The rows are
        // the caller's contract.
        unsafe {
            self.stream
                .launch_builder(&self.func)
                .arg(&src)
                .arg(&src_rows)
                .arg(&dst)
                .arg(&dst_rows)
                .arg(&self.row_words)
                .arg(&count)
                .launch(super::warp_per_row(pairs.len(), MAX_COPY_BLOCKS))?;
        }
        Ok(())
    }
}
