//! The VRAM feature pool: one object composing the GPU orchestration
//! primitives into the allocation the gather path actually uses.
//!
//! Without it each `gather()` calls `cudaMalloc` for its output — a
//! synchronizing, allocator-locking operation on the per-batch critical
//! path, and one whose cost grows with fragmentation over a long training
//! run. The pool replaces that with a single virtual reservation
//! ([`vmm::GrowableVram`]) that is committed once and reused: batches land
//! at a stable device pointer, and physical VRAM is added only when a
//! batch genuinely needs more than has ever been needed before.
//!
//! Around that core it wires the remaining orchestration pieces to the
//! things they are actually for:
//!
//! - [`StagingTier`] is the optional read-through tier. Rows it holds skip
//!   the remote fetch, and the sampler knows the *next* batch's node IDs
//!   while the current one trains, so [`FeaturePool::prefetch_next`] pages
//!   them in on a side stream and the migration overlaps compute.
//! - [`ipc`] exports the pool's physical handle so a second process maps
//!   the same VRAM: one copy of a cached feature block per GPU rather
//!   than per worker. That process reads it through a [`PoolReader`].
//! - `gdrcopy` gives the CPU a BAR1 window into the pool's header, so a
//!   generation stamp is a store, not a driver copy — sub-microsecond, and
//!   orderable against RDMA writes.
//!
//! Every piece past the reservation is optional: a host without gdrdrv, or
//! a build without the `gdrcopy` feature, gets a pool that still serves
//! gathers.
//!
//! # Sharing
//!
//! The header's first word is a seqlock over the rows: odd while a batch is
//! being written, `2 * generation` once it is complete. A reader that sees
//! the same even stamp before and after its read had one whole batch.

use std::io;
use std::marker::PhantomData;
use std::os::fd::OwnedFd;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream, DevicePtrMut, DeviceSlice, SyncOnDrop, sys};

use super::driver::{bind, check};
use super::staging::StagingTier;
use super::{ipc, vmm};

/// Bytes at the base of the pool reserved for control words rather than
/// feature rows.
///
/// The stamp lives here so the CPU can write it through the BAR1 window
/// without touching row data. One GPU page keeps the rows page-aligned,
/// which is what `gdr_pin_buffer` and `cuMemMap` both want anyway.
pub const HEADER_BYTES: usize = 65_536;

/// Alignment the kernels' vector loads and stores need from a row base.
const VECTOR_ALIGN: usize = 16;

/// Stamp while the batch after `generation` is being written.
fn writing(generation: u64) -> u64 {
    2 * generation + 1
}

/// Stamp once `generation` is complete.
fn complete(generation: u64) -> u64 {
    2 * generation
}

/// The generation a reader saw, given the stamp `before` and `after` its
/// read: `None` when no batch was complete throughout.
fn settled(before: u64, after: u64) -> Option<u64> {
    (before == after && before != 0 && before.is_multiple_of(2)).then_some(before / 2)
}

/// Pool rows borrowed as the target of a launch.
///
/// No events track pool memory: the borrow keeps this process to one writer
/// at a time, and every pool batch synchronizes its stream before it ends.
pub struct PoolRows<'a> {
    ptr: sys::CUdeviceptr,
    /// Length in `f32`s.
    len: usize,
    stream: &'a Arc<CudaStream>,
    _exclusive: PhantomData<&'a mut FeaturePool>,
}

impl DeviceSlice<f32> for PoolRows<'_> {
    fn len(&self) -> usize {
        self.len
    }

    fn stream(&self) -> &Arc<CudaStream> {
        self.stream
    }
}

impl DevicePtrMut<f32> for PoolRows<'_> {
    fn device_ptr_mut<'a>(
        &'a mut self,
        _stream: &'a CudaStream,
    ) -> (sys::CUdeviceptr, SyncOnDrop<'a>) {
        (self.ptr, SyncOnDrop::Record(None))
    }
}

/// A reusable VRAM region for gather output, plus the optional staging,
/// sharing, and stamping paths built on it.
pub struct FeaturePool {
    /// Optional BAR1 window over the header for CPU-side stamping. Declared
    /// before `vram`: the pin must go before the memory it pins.
    #[cfg(feature = "gdrcopy")]
    stamp_window: Option<super::gdrcopy::GdrMapping>,
    vram: vmm::GrowableVram,
    ctx: Arc<CudaContext>,
    device: sys::CUdevice,
    max_rows: usize,
    row_bytes: usize,
    /// Bytes from row 0 to the scratch rows a staged batch fetches into:
    /// `max_rows` rows, rounded up to keep the scratch base aligned.
    scratch_offset: usize,
    /// Optional read-through tier in front of the fetch.
    staging: Option<StagingTier>,
    /// Batches completed so far.
    generation: u64,
    /// A peer may be reading, so batches are stamped.
    shared: bool,
}

impl FeaturePool {
    /// Reserve address space for batches of up to `max_rows` rows of
    /// `row_bytes`.
    ///
    /// Nothing is committed yet: physical VRAM is taken on the first
    /// [`Self::ensure_rows`], and only grows from there.
    pub fn reserve(
        ctx: &Arc<CudaContext>,
        device: sys::CUdevice,
        max_rows: usize,
        row_bytes: usize,
    ) -> io::Result<Self> {
        if row_bytes == 0 || !row_bytes.is_multiple_of(size_of::<f32>()) {
            return Err(io::Error::other(format!(
                "row_bytes {row_bytes} must be a nonzero whole number of f32"
            )));
        }
        // Room for the rows twice: a batch mixing staged and fetched rows
        // fetches into the second half. Address space alone costs nothing.
        let overflow = || io::Error::other("pool size overflows usize");
        let scratch_offset = max_rows
            .checked_mul(row_bytes)
            .and_then(|b| b.checked_next_multiple_of(VECTOR_ALIGN))
            .ok_or_else(overflow)?;
        let total = scratch_offset
            .checked_mul(2)
            .and_then(|b| b.checked_add(HEADER_BYTES))
            .ok_or_else(overflow)?;

        Ok(Self {
            #[cfg(feature = "gdrcopy")]
            stamp_window: None,
            vram: vmm::GrowableVram::reserve(ctx, device, total)?,
            ctx: ctx.clone(),
            device,
            max_rows,
            row_bytes,
            scratch_offset,
            staging: None,
            generation: 0,
            shared: false,
        })
    }

    /// Device pointer to row 0. Stable for the pool's whole life, even
    /// across growth — that stability is the point of reserving the range
    /// up front rather than reallocating.
    pub fn rows_ptr(&self) -> sys::CUdeviceptr {
        self.vram.device_ptr() + HEADER_BYTES as u64
    }

    /// Device pointer to row `row`.
    pub fn row_ptr(&self, row: usize) -> sys::CUdeviceptr {
        self.rows_ptr() + (row * self.row_bytes) as u64
    }

    /// Bytes per row.
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Batch rows currently backed by physical VRAM.
    pub fn committed_rows(&self) -> usize {
        let rows = self.vram.committed().saturating_sub(HEADER_BYTES) / self.row_bytes;
        rows.min(self.max_rows)
    }

    /// Commit enough physical VRAM for a batch of `rows`, growing if it is
    /// larger than any before it. A no-op once the high-water mark is
    /// reached, which is the steady state after the first few batches.
    pub fn ensure_rows(&mut self, rows: usize) -> io::Result<()> {
        if rows > self.max_rows {
            return Err(io::Error::other(format!(
                "a batch of {rows} rows exceeds the pool's {}",
                self.max_rows
            )));
        }
        self.vram.grow_to(HEADER_BYTES + rows * self.row_bytes)
    }

    /// Attach a read-through tier for nodes `0..num_rows`, copying on
    /// `stream`, which must be the one passed to [`Self::gather`]. Commits
    /// the full batch width, and as much again to fetch into.
    ///
    /// Rows it holds are served as first fetched until
    /// [`StagingTier::invalidate`]; see there for when that is right.
    pub fn with_staging(
        &mut self,
        num_rows: usize,
        stream: &Arc<CudaStream>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        // The rows first, so they are the chunk an export covers.
        self.ensure_rows(self.max_rows)?;
        self.vram.grow_to(HEADER_BYTES + 2 * self.scratch_offset)?;
        self.staging = Some(StagingTier::new(
            &self.ctx,
            self.device,
            stream,
            num_rows,
            self.row_bytes,
        )?);
        Ok(())
    }

    /// The staging tier, if one was attached.
    pub fn staging(&self) -> Option<&StagingTier> {
        self.staging.as_ref()
    }

    /// The staging tier, if one was attached.
    pub fn staging_mut(&mut self) -> Option<&mut StagingTier> {
        self.staging.as_mut()
    }

    /// Migrate the staged rows the *next* batch will read onto the device,
    /// on `stream`.
    ///
    /// Call this right after sampling the next batch and before training
    /// on the current one: the migration then overlaps compute rather
    /// than faulting inside it. Returns `Ok(false)` when no staging tier
    /// is attached, so a caller can wire the call unconditionally.
    pub fn prefetch_next(&self, node_ids: &[u32], stream: &Arc<CudaStream>) -> io::Result<bool> {
        match &self.staging {
            Some(staging) => {
                staging.prefetch(node_ids, stream)?;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Write a batch of `node_ids`' rows, reusing the pool's VRAM, and
    /// return its generation.
    ///
    /// `fetch(nodes, rows)` must leave `nodes`' rows complete in `rows`,
    /// working on `stream`; staged rows are not asked for. On an error the
    /// rows are undefined, and readers of a shared pool are held off until a
    /// later batch succeeds.
    pub fn gather(
        &mut self,
        node_ids: &[u32],
        stream: &Arc<CudaStream>,
        fetch: impl FnOnce(&[u32], &mut PoolRows<'_>) -> Result<(), Box<dyn std::error::Error>>,
    ) -> Result<u64, Box<dyn std::error::Error>> {
        self.ensure_rows(node_ids.len())?;
        let out = self.rows_ptr();
        let scratch = out + self.scratch_offset as u64;
        let row_len = self.row_bytes / size_of::<f32>();
        let fetch_at = |nodes: &[u32], ptr: sys::CUdeviceptr| {
            fetch(
                nodes,
                &mut PoolRows {
                    ptr,
                    len: nodes.len() * row_len,
                    stream,
                    _exclusive: PhantomData,
                },
            )
        };

        self.stamp(writing(self.generation), stream)?;
        match &mut self.staging {
            // SAFETY: the pool's two halves, both committed at `max_rows`
            // when the tier was attached and aligned by construction;
            // `&mut self` makes this batch their only user.
            Some(staging) => unsafe { staging.fill(node_ids, out, scratch, fetch_at)? },
            None => fetch_at(node_ids, out)?,
        }
        // The rows must be in place before a stamp announces them, and
        // before a consumer on another stream is handed the pointer.
        stream.synchronize()?;
        self.generation += 1;
        self.stamp(complete(self.generation), stream)?;
        Ok(self.generation)
    }

    /// Write the header's stamp, if a peer could be reading it. Ordered
    /// before any work later queued on `stream`; work before it must have
    /// completed.
    fn stamp(&self, value: u64, stream: &CudaStream) -> io::Result<()> {
        if !self.shared {
            return Ok(());
        }
        let bytes = value.to_le_bytes();
        #[cfg(feature = "gdrcopy")]
        if let Some(window) = &self.stamp_window {
            // A store through BAR1, fenced before this returns.
            return window.copy_to(0, &bytes);
        }
        bind(&self.ctx)?;
        // SAFETY: the header is committed (a shared pool has been exported,
        // which needs a chunk) and `bytes` is pageable, so the driver has
        // read it when the call returns.
        let res = unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                self.vram.device_ptr(),
                bytes.as_ptr().cast(),
                bytes.len(),
                stream.cu_stream(),
            )
        };
        check(res, "stamping the pool header")
    }

    /// Export the pool's physical allocation as a file descriptor a peer
    /// process can import with [`PoolReader::import`]. From here on every
    /// batch is stamped, so that peer can tell a whole batch from one being
    /// overwritten.
    ///
    /// Returns the fd and the exported byte length. Errors before the
    /// first [`Self::ensure_rows`] — there is no physical allocation to
    /// export until then. Only the first chunk is exported, so commit the
    /// full batch width first. Send the fd over a Unix socket with
    /// `SCM_RIGHTS`; the length must travel with it, since the importer
    /// cannot infer it.
    pub fn export_fd(&mut self, stream: &CudaStream) -> io::Result<(OwnedFd, usize)> {
        let (handle, len) = self
            .vram
            .first_chunk()
            .ok_or_else(|| io::Error::other("nothing committed yet; call ensure_rows first"))?;
        // SAFETY: a live chunk of this pool's `GrowableVram`, which creates
        // them all POSIX-fd shareable.
        let fd = unsafe { ipc::export_handle_to_fd(handle)? };
        self.shared = true;
        // The rows may already hold a batch.
        self.stamp(complete(self.generation), stream)?;
        stream
            .synchronize()
            .map_err(|e| io::Error::other(format!("stamping the pool header: {e}")))?;
        Ok((fd, len))
    }

    /// Open a BAR1 window over the pool's header so the CPU stamps it with
    /// a plain store instead of a driver copy.
    ///
    /// Best-effort: returns `Ok(false)` when gdrdrv is absent or the
    /// mapping is refused, leaving stamps to the driver.
    #[cfg(feature = "gdrcopy")]
    pub fn enable_stamping(&mut self) -> io::Result<bool> {
        if self.vram.committed() < HEADER_BYTES {
            return Err(io::Error::other(
                "nothing committed yet; call ensure_rows first",
            ));
        }
        if !self.vram.rdma_capable() {
            tracing::debug!("device lacks GPUDirect RDMA on VMM memory; no BAR1 stamping");
            return Ok(false);
        }
        match super::gdrcopy::GdrMapping::new(self.vram.device_ptr(), HEADER_BYTES) {
            Ok(m) => {
                self.stamp_window = Some(m);
                Ok(true)
            }
            Err(e) => {
                tracing::debug!("GDRCopy stamping unavailable: {e}");
                Ok(false)
            }
        }
    }

    /// Batches completed so far; the last one's generation.
    pub fn generation(&self) -> u64 {
        self.generation
    }
}

/// A peer process's view of an exported [`FeaturePool`].
pub struct PoolReader {
    vram: ipc::ImportedVram,
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    row_bytes: usize,
}

impl PoolReader {
    /// Map a pool exported by [`FeaturePool::export_fd`], reading its stamps
    /// on `stream`.
    ///
    /// # Safety
    /// `fd` and `size` must be what `export_fd` returned in a trusted peer,
    /// for a pool of `row_bytes` rows.
    pub unsafe fn import(
        stream: &Arc<CudaStream>,
        fd: OwnedFd,
        size: usize,
        row_bytes: usize,
    ) -> io::Result<Self> {
        if size < HEADER_BYTES || row_bytes == 0 {
            return Err(io::Error::other(format!(
                "a {size}-byte export with {row_bytes}-byte rows is not a feature pool"
            )));
        }
        let ctx = stream.context();
        // SAFETY: forwarded contract.
        let vram = unsafe { ipc::ImportedVram::import(ctx, ctx.cu_device(), fd, size)? };
        Ok(Self {
            vram,
            ctx: ctx.clone(),
            stream: stream.clone(),
            row_bytes,
        })
    }

    /// Rows the export covers.
    pub fn rows(&self) -> usize {
        (self.vram.size() - HEADER_BYTES) / self.row_bytes
    }

    /// Run `read` over the pool's rows, handing it the device pointer to
    /// row 0, and return its result with the batch's generation.
    ///
    /// `None` means the owner was replacing the batch before or during the
    /// read, so the result was discarded: try again. `read` must have
    /// finished with the rows, device work included, when it returns.
    pub fn read_batch<T>(
        &self,
        read: impl FnOnce(sys::CUdeviceptr) -> io::Result<T>,
    ) -> io::Result<Option<(u64, T)>> {
        let before = self.stamp()?;
        if settled(before, before).is_none() {
            return Ok(None);
        }
        let result = read(self.vram.device_ptr() + HEADER_BYTES as u64)?;
        Ok(settled(before, self.stamp()?).map(|generation| (generation, result)))
    }

    fn stamp(&self) -> io::Result<u64> {
        bind(&self.ctx)?;
        let mut bytes = [0u8; 8];
        // SAFETY: the header is inside the mapping, and the synchronize
        // below ends the copy before `bytes` is read or goes away.
        let res = unsafe {
            sys::cuMemcpyDtoHAsync_v2(
                bytes.as_mut_ptr().cast(),
                self.vram.device_ptr(),
                bytes.len(),
                self.stream.cu_stream(),
            )
        };
        let synced = self.stream.synchronize();
        check(res, "reading the pool stamp")?;
        synced.map_err(|e| io::Error::other(format!("reading the pool stamp: {e}")))?;
        Ok(u64::from_le_bytes(bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_batch_replaced_during_the_read_is_not_accepted() {
        // Generation 3 complete throughout.
        assert_eq!(settled(complete(3), complete(3)), Some(3));
        // Its successor started, or finished, meanwhile.
        assert_eq!(settled(complete(3), writing(3)), None);
        assert_eq!(settled(complete(3), complete(4)), None);
        // Mid-write at both ends.
        assert_eq!(settled(writing(3), writing(3)), None);
        // Nothing published yet.
        assert_eq!(settled(complete(0), complete(0)), None);
    }

    #[test]
    fn stamps_only_ever_increase() {
        for generation in 0..4 {
            assert!(complete(generation) < writing(generation));
            assert!(writing(generation) < complete(generation + 1));
        }
    }
}
