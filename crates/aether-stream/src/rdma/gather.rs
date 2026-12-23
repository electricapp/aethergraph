//! RDMA-backed feature gather that integrates with aethergraph-core's
//! sampling pipeline. Wraps RdmaFeatureClient to produce GPU feature
//! tensors from sampled node IDs.
//!
//! This is the bridge between graph sampling (aethergraph-core) and
//! feature serving (aether-stream): the Python loader calls `gather()` with
//! each sampled batch's node IDs, on the thread that asked for the batch.

use crate::gpu::FeaturePool;
use crate::gpu::driver::CallerContext;
use crate::rdma::client::RdmaFeatureClient;
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr};
use std::mem::ManuallyDrop;
use std::os::fd::OwnedFd;
use std::sync::Arc;

/// VRAM holding one gathered batch.
///
/// Complete when handed out: the kernel that wrote it has finished, so a
/// consumer on any stream may read it. Freed stream-ordered behind everything
/// enqueued on the CUDA legacy default stream when it drops — the stream a
/// framework consumer such as PyTorch computes on by default. A consumer on
/// a non-blocking stream must synchronize that stream before releasing the
/// tensor, as PyTorch's own `record_stream` contract requires for memory
/// used across streams.
#[derive(Debug)]
pub struct GatheredRows {
    slice: Option<CudaSlice<f32>>,
}

impl GatheredRows {
    /// Raw device pointer (`CUdeviceptr`) to the rows.
    pub fn device_ptr(&self) -> u64 {
        let slice = self.slice.as_ref().expect("present until drop");
        let (ptr, _record) = slice.device_ptr(slice.stream());
        ptr
    }
}

impl Drop for GatheredRows {
    fn drop(&mut self) {
        let Some(slice) = self.slice.take() else {
            return;
        };
        // Runs on whichever thread releases the tensor.
        let _caller = CallerContext::save();
        // The allocation's stream may reuse it as soon as the free is
        // ordered; order the free after work consumers queued on the legacy
        // stream up to this moment. On failure, leak rather than free early.
        let stream = slice.stream().clone();
        let legacy = stream.context().default_stream();
        let ordered = legacy
            .record_event(None)
            .and_then(|event| stream.wait(&event));
        match ordered {
            Ok(()) => drop(slice),
            Err(e) => {
                tracing::warn!(error = %e, "could not order a gather buffer's free; leaking it");
                std::mem::forget(slice);
            }
        }
    }
}

/// Feature tensor in VRAM, owned by this handle.
///
/// The buffer is a fresh per-call allocation the kernel compacts into, so
/// the tensor stays valid across subsequent `gather()` calls and after the
/// [`RdmaFeatureGather`] drops — the VRAM is freed when the last clone of
/// `buf` is dropped (see [`GatheredRows`] for the ordering).
#[derive(Debug, Clone)]
pub struct OwnedGpuFeatures {
    /// Owned device buffer holding the tensor.
    /// Layout: contiguous `[num_nodes, feature_dim]` row-major f32.
    pub buf: Arc<GatheredRows>,
    /// Number of nodes (rows) in the tensor.
    pub num_nodes: usize,
    /// Feature dimension (columns).
    pub feature_dim: usize,
    /// CUDA device ordinal.
    pub gpu_id: i32,
}

impl OwnedGpuFeatures {
    /// Raw CUDA device pointer (`CUdeviceptr`) to the tensor data.
    pub fn device_ptr(&self) -> u64 {
        self.buf.device_ptr()
    }
}

/// A batch of features living in the gather's [`FeaturePool`].
///
/// Unlike [`OwnedGpuFeatures`], this **borrows** the pool's VRAM: the next
/// [`RdmaFeatureGather::gather_pooled`] overwrites it. That is the whole
/// point — no per-batch `cudaMalloc` on the critical path — but it means a
/// consumer must finish with the tensor (or copy it) before asking for the
/// next batch. The lifetime ties it to the `&mut` borrow of the gather, so
/// the compiler enforces exactly that. The rows are complete when handed
/// out.
#[derive(Debug)]
pub struct PooledGpuFeatures<'a> {
    /// Device pointer to the batch's first row, inside the pool.
    pub device_ptr: u64,
    /// Number of nodes (rows).
    pub num_nodes: usize,
    /// Feature dimension (columns).
    pub feature_dim: usize,
    /// CUDA device ordinal.
    pub gpu_id: i32,
    /// The batch's generation: how many the pool has completed, this one
    /// included. Peers reading a shared pool see the same number.
    pub generation: u64,
    _pool: std::marker::PhantomData<&'a ()>,
}

/// RDMA feature gather — connects to a remote FeatureTable and pulls
/// features directly into VRAM for a batch of node IDs.
///
/// Every method leaves the calling thread's current CUDA device as it found
/// it, whatever `gpu_id` this gathers on.
pub struct RdmaFeatureGather {
    /// Dropped by hand, with the caller's context saved.
    client: ManuallyDrop<RdmaFeatureClient>,
    gpu_id: i32,
    /// Optional reusable output pool. When present,
    /// [`Self::gather_pooled`] writes batches here instead of allocating.
    pool: Option<FeaturePool>,
    /// Side stream the staging tier's prefetches run on, so migrations
    /// overlap the gather instead of queueing behind it.
    prefetch_stream: Option<Arc<CudaStream>>,
}

impl Drop for RdmaFeatureGather {
    fn drop(&mut self) {
        let _caller = CallerContext::save();
        self.pool = None;
        self.prefetch_stream = None;
        // SAFETY: dropped once, here, and not used afterwards.
        unsafe { ManuallyDrop::drop(&mut self.client) };
    }
}

impl RdmaFeatureGather {
    /// Connect to a feature server and set up GPUDirect RDMA.
    ///
    /// `server_addr` is `"host:port"` of the RDMA control plane.
    /// `gpu_id` selects which GPU to allocate VRAM on.
    /// `max_batch_nodes` is the upper bound on nodes per gather call.
    /// `gid_index` is the local GID table index — pass the routable RoCEv2
    /// IPv4-mapped GID (typically 1 on Linux; verify with `show_gids`). No
    /// auto-probing; callers must know their fabric.
    pub fn connect(
        server_addr: &str,
        gpu_id: usize,
        max_batch_nodes: usize,
        gid_index: u8,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let _caller = CallerContext::save();
        let client = RdmaFeatureClient::connect(server_addr, gpu_id, max_batch_nodes, gid_index)?;
        Ok(Self {
            client: ManuallyDrop::new(client),
            gpu_id: gpu_id as i32,
            pool: None,
            prefetch_stream: None,
        })
    }

    /// Switch gathers onto a reusable [`FeaturePool`] sized for
    /// `max_batch_nodes`.
    ///
    /// After this, [`Self::gather_pooled`] writes each batch into the same
    /// committed VRAM instead of allocating a fresh buffer per call — the
    /// allocator leaves the per-batch critical path entirely. `staging_rows`,
    /// when non-zero, additionally attaches a managed-memory tier holding
    /// nodes `0..staging_rows`: a pooled gather takes the rows it already
    /// holds from there and fetches only the rest, and
    /// [`Self::prefetch_next`] pages the next batch's held rows in early.
    /// Held rows are served as first fetched until
    /// [`Self::invalidate_staging`].
    ///
    /// The plain [`Self::gather`] keeps its owned-allocation behaviour, so
    /// enabling the pool never changes existing callers.
    pub fn enable_pool(
        &mut self,
        max_batch_nodes: usize,
        staging_rows: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let _caller = CallerContext::save();
        let ctx = self.client.cuda_context().clone();
        let device = ctx.cu_device();
        let row_bytes = self.client.feature_dim() * std::mem::size_of::<f32>();

        let mut pool = FeaturePool::reserve(&ctx, device, max_batch_nodes, row_bytes)?;
        // Commit the full batch width up front: the first gather would
        // otherwise grow mid-flight, which is exactly the allocator work
        // the pool exists to remove.
        pool.ensure_rows(max_batch_nodes)?;
        if staging_rows > 0 {
            pool.with_staging(staging_rows, self.client.validator().stream())?;
            self.prefetch_stream = Some(ctx.new_stream()?);
        }
        #[cfg(feature = "gdrcopy")]
        {
            // Best-effort: a host without gdrdrv still gets a working pool,
            // its stamps going through the driver.
            pool.enable_stamping()?;
        }
        self.pool = Some(pool);
        Ok(())
    }

    /// Forget every row the staging tier holds, so later batches fetch them
    /// afresh. Call when the remote features have changed.
    pub fn invalidate_staging(&mut self) {
        if let Some(staging) = self.pool.as_mut().and_then(FeaturePool::staging_mut) {
            staging.invalidate();
        }
    }

    /// Migrate the rows the *next* batch will read onto the device.
    ///
    /// Call after sampling batch N+1 and before training on batch N, so
    /// the migration overlaps compute. Returns `false` when no pool or no
    /// staging tier is attached.
    pub fn prefetch_next(&self, rows: &[u32]) -> Result<bool, Box<dyn std::error::Error>> {
        let _caller = CallerContext::save();
        match (&self.pool, &self.prefetch_stream) {
            (Some(pool), Some(stream)) => Ok(pool.prefetch_next(rows, stream)?),
            _ => Ok(false),
        }
    }

    /// Export the pool's VRAM as a file descriptor a peer process can map,
    /// returning `(fd, bytes)`. Errors when no pool is attached.
    ///
    /// Pair with `SCM_RIGHTS` to hand a second worker the same physical
    /// feature block — one copy per GPU rather than per process. The worker
    /// reads it through a [`crate::gpu::PoolReader`], which rejects a batch
    /// this gather was overwriting.
    pub fn export_pool_fd(&mut self) -> Result<(OwnedFd, usize), Box<dyn std::error::Error>> {
        let _caller = CallerContext::save();
        let pool = self
            .pool
            .as_mut()
            .ok_or("no feature pool attached; call enable_pool first")?;
        Ok(pool.export_fd(self.client.validator().stream())?)
    }

    /// Gather a batch into the pool, reusing its VRAM.
    ///
    /// The returned tensor borrows the pool and is invalidated by the next
    /// call — copy it if it must outlive the batch. Errors when no pool is
    /// attached; [`Self::gather`] is the allocating alternative.
    pub fn gather_pooled(
        &mut self,
        node_ids: &[u32],
    ) -> Result<PooledGpuFeatures<'_>, Box<dyn std::error::Error>> {
        let _caller = CallerContext::save();
        let pool = self
            .pool
            .as_mut()
            .ok_or("no feature pool attached; call enable_pool first")?;
        let client = &mut *self.client;
        let feature_dim = client.feature_dim();
        let stream = client.validator().stream().clone();
        let generation = pool.gather(node_ids, &stream, |nodes, rows| {
            client.gather_into(nodes, rows)
        })?;

        Ok(PooledGpuFeatures {
            device_ptr: pool.rows_ptr(),
            num_nodes: node_ids.len(),
            feature_dim,
            gpu_id: self.gpu_id,
            generation,
            _pool: std::marker::PhantomData,
        })
    }

    /// Gather features for a batch of node IDs into VRAM.
    ///
    /// Seqlock validation compacts the rows straight into a fresh per-call
    /// allocation, so the returned [`OwnedGpuFeatures`] owns its VRAM
    /// outright. The rows are complete when this returns.
    pub fn gather(
        &mut self,
        node_ids: &[u32],
    ) -> Result<OwnedGpuFeatures, Box<dyn std::error::Error>> {
        let _caller = CallerContext::save();
        let rows = self.client.gather(node_ids)?;
        Ok(OwnedGpuFeatures {
            buf: Arc::new(GatheredRows { slice: Some(rows) }),
            num_nodes: node_ids.len(),
            feature_dim: self.client.feature_dim(),
            gpu_id: self.gpu_id,
        })
    }

    /// Refuse a table that lacks rows for some of the `num_nodes` nodes a
    /// graph can sample. Checked once at connect, it fails the loader there
    /// rather than on the first batch to draw a missing node.
    pub fn require_nodes(&self, num_nodes: usize) -> Result<(), Box<dyn std::error::Error>> {
        self.client.table().require_nodes(num_nodes as u64)?;
        Ok(())
    }

    /// Feature dimension from the remote schema.
    pub fn feature_dim(&self) -> usize {
        self.client.feature_dim()
    }
}
