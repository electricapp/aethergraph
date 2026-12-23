//! High-level RDMA feature gather client.
//!
//! Ties together: RdmaContext → QP → GpuGatherBuffer → SeqlockValidator
//! into a single `gather(node_ids)` call that returns a contiguous
//! `[batch_size, feature_dim]` f32 tensor in VRAM.

use crate::gpu::buffer::GpuGatherBuffer;
use crate::gpu::driver::check;
use crate::gpu::kernels::SeqlockValidator;
use crate::rdma::context::{RdmaContext, closest_device_to_pci};
use crate::rdma::control;
use crate::rdma::layout::{RemoteTable, RowState};
use crate::rdma::qp::{RESPONDER_QP_CAP, RdmaQp, RdmaRead, required_cq_depth};
use crate::rdma::retry::Backoff;
use cudarc::driver::{CudaContext, CudaSlice, DevicePtrMut, sys};
use std::io;
use std::sync::Arc;

/// How the NIC's writes to VRAM become visible to device work launched
/// after their completion is polled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WriteVisibility {
    /// The device orders them itself.
    Native,
    /// The host must flush first.
    HostFlush,
}

impl WriteVisibility {
    /// Read `ctx`'s device once. A device that neither orders remote writes
    /// nor lets the host flush them is refused: staging is reused, so a
    /// gather there could accept the previous batch's rows.
    fn of(ctx: &CudaContext) -> Result<Self, Box<dyn std::error::Error>> {
        use sys::CUdevice_attribute as A;
        let ordering = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING)?;
        let options = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS)?;
        Self::from_attributes(ordering, options).ok_or_else(|| {
            "this GPU neither orders GPUDirect RDMA writes nor supports a host flush".into()
        })
    }

    fn from_attributes(ordering: i32, options: i32) -> Option<Self> {
        let native = sys::CUGPUDirectRDMAWritesOrdering::CU_GPU_DIRECT_RDMA_WRITES_ORDERING_OWNER;
        let host =
            sys::CUflushGPUDirectRDMAWritesOptions::CU_FLUSH_GPU_DIRECT_RDMA_WRITES_OPTION_HOST;
        if ordering >= native as i32 {
            Some(Self::Native)
        } else if options & host as i32 != 0 {
            Some(Self::HostFlush)
        } else {
            None
        }
    }
}

/// GPUDirect RDMA feature client.
///
/// Connects to a feature server's control plane, exchanges QP endpoints,
/// then gathers features for batches of node IDs directly into VRAM.
///
/// A READ that fails, a post that is refused, or a completion that never
/// arrives stops the QP — every READ it was given has finished or been
/// flushed before the error returns — and the client refuses further work.
/// An RC QP in the error state needs a fresh connection.
pub struct RdmaFeatureClient {
    // The QP drops before the staging it targets.
    qp: RdmaQp,
    buffer: GpuGatherBuffer,
    validator: SeqlockValidator,
    ctx: RdmaContext,
    table: RemoteTable,
    cuda_ctx: Arc<CudaContext>,
    visibility: WriteVisibility,
    /// Cumulative torn-slot detections across all gathers — every slot the
    /// validator rejected (first pass and retries). Nonzero means writer
    /// contention actually interleaved with RDMA reads.
    torn_slots_detected: u64,
}

/// PCI address (`dddd:bb:dd.0`) of the GPU behind `ctx`, from the driver.
fn gpu_pci_bus_id(ctx: &CudaContext) -> Option<String> {
    use sys::CUdevice_attribute as A;
    let domain = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID).ok()?;
    let bus = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_PCI_BUS_ID).ok()?;
    let device = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID).ok()?;
    Some(format!("{domain:04x}:{bus:02x}:{device:02x}.0"))
}

impl RdmaFeatureClient {
    /// Connect to a feature server's control plane and set up GPUDirect
    /// RDMA through the NIC nearest `gpu_id` in the PCIe topology.
    ///
    /// `gid_index` is the local GID table index — typically 1 for the RoCEv2
    /// IPv4-mapped GID; 0 is link-local IPv6 and not routable over Ethernet.
    /// See [`Self::connect_on_device`] to name the NIC explicitly.
    pub fn connect(
        server_addr: &str,
        gpu_id: usize,
        max_batch_size: usize,
        gid_index: u8,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::connect_on_device(server_addr, gpu_id, max_batch_size, gid_index, None)
    }

    /// [`Self::connect`] on RDMA device `device_index` (see
    /// [`crate::rdma::context::enumerate_devices`]); `None` picks the device
    /// sharing the deepest PCIe bridge with the GPU, else device 0.
    ///
    /// 1. Opens the RDMA device
    /// 2. Connects to the server's TCP control plane, parses its table, and
    ///    exchanges QP endpoints
    /// 3. Allocates the VRAM staging buffer and registers it with the NIC
    /// 4. Compiles the GPU validation kernel on its own stream
    pub fn connect_on_device(
        server_addr: &str,
        gpu_id: usize,
        max_batch_size: usize,
        gid_index: u8,
        device_index: Option<usize>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let cuda_ctx = CudaContext::new(gpu_id)
            .map_err(|e| io::Error::other(format!("CUDA init failed: {e}")))?;
        let visibility = WriteVisibility::of(&cuda_ctx)?;
        let device_index = device_index
            .or_else(|| gpu_pci_bus_id(&cuda_ctx).and_then(|bdf| closest_device_to_pci(&bdf)))
            .unwrap_or(0);

        // The client's QP brings its own CQ; the context's stays unused.
        let rdma_ctx = RdmaContext::open_on_device(
            required_cq_depth(&RESPONDER_QP_CAP),
            device_index,
            gid_index,
        )?;
        let (table, qp) = control::connect_with_qp(server_addr, &rdma_ctx)?;

        // A stream of our own: capturable for the validate graph, and not
        // serialized behind whatever else runs on the legacy stream.
        let stream = cuda_ctx.new_stream()?;
        let buffer = GpuGatherBuffer::new(
            &rdma_ctx,
            &cuda_ctx,
            &stream,
            max_batch_size,
            table.geometry(),
        )?;
        let validator =
            SeqlockValidator::new(&cuda_ctx, &stream, max_batch_size, table.geometry())?;

        Ok(Self {
            qp,
            buffer,
            validator,
            ctx: rdma_ctx,
            table,
            cuda_ctx,
            visibility,
            torn_slots_detected: 0,
        })
    }

    /// Cumulative number of torn-slot detections across all gathers on this
    /// client. Observability hook for writer/reader contention: each unit is
    /// one slot validation the kernel rejected and the gather loop
    /// re-read.
    pub fn torn_slots_detected(&self) -> u64 {
        self.torn_slots_detected
    }

    /// Gather features for a batch of node IDs into a fresh VRAM
    /// allocation, `node_ids.len() * feature_dim` row-major `f32`.
    /// See [`Self::gather_into`].
    pub fn gather(
        &mut self,
        node_ids: &[u32],
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        let len = node_ids
            .len()
            .checked_mul(self.feature_dim())
            .ok_or("batch size overflows usize")?;
        // SAFETY: a gather that succeeds writes every element, and one that
        // fails drops the allocation unread. A zero-length allocation is an
        // error to the driver.
        let mut out = unsafe { self.validator.stream().alloc::<f32>(len.max(1))? };
        self.gather_into(node_ids, &mut out)?;
        Ok(out)
    }

    /// Gather features for a batch of node IDs into `out`, row-major.
    ///
    /// The rows are complete when this returns: the validator's stream has
    /// been synchronized. On an error `out` is undefined.
    ///
    /// Each row is READ once into staging VRAM, and the GPU kernel accepts it
    /// by its stamp (the RDMA reader contract in `feature_table.rs`). Rows a
    /// writer holds are read again, with backoff, for up to a second; a row
    /// never written fails the batch at once, naming the node. Every node id is
    /// checked against the table before anything is posted.
    pub fn gather_into(
        &mut self,
        node_ids: &[u32],
        out: &mut impl DevicePtrMut<f32>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let remote: Vec<u64> = node_ids
            .iter()
            .map(|&id| self.table.slot_addr(u64::from(id)))
            .collect::<io::Result<_>>()?;
        let batch_size = node_ids.len();
        self.reserve_rows(batch_size)?;

        let mut pending: Vec<usize> = (0..batch_size).collect();
        let mut backoff = Backoff::start();
        loop {
            self.read_rows(&remote, &pending)?;
            let staging = self.buffer.staging_region()?;
            if self.validator.validate(&staging, batch_size, out)? == 0 {
                return Ok(());
            }
            let rejected = self.validator.rejected_rows(batch_size)?;
            if let Some((row, _)) = rejected.iter().find(|(_, s)| *s == RowState::Unwritten) {
                return Err(format!(
                    "node {} has no features: nothing has been written to its row",
                    node_ids[*row]
                )
                .into());
            }
            self.torn_slots_detected += rejected.len() as u64;
            pending = rejected.into_iter().map(|(row, _)| row).collect();
            if !backoff.wait() {
                // `out` holds rows no write published; the caller must not see
                // it as a batch.
                return Err(format!(
                    "{} rows still being written, node {} among them",
                    pending.len(),
                    node_ids[pending[0]]
                )
                .into());
            }
        }
    }

    /// Grow so a batch of `rows` fits both the staging and the validator —
    /// both, or on an error neither. Re-registering with the NIC is
    /// amortized: only a batch larger than any before it gets here.
    fn reserve_rows(&mut self, rows: usize) -> Result<(), Box<dyn std::error::Error>> {
        if rows <= self.buffer.max_batch_size().min(self.validator.max_rows()) {
            return Ok(());
        }
        let staging = GpuGatherBuffer::new(
            &self.ctx,
            &self.cuda_ctx,
            self.validator.stream(),
            rows.next_power_of_two(),
            self.table.geometry(),
        )?;
        self.validator.ensure_capacity(rows)?;
        self.buffer = staging;
        Ok(())
    }

    /// READ each row in `rows` into its staging slot and make the bytes
    /// visible to the GPU. `remote[i]` is row `i`'s slot address, already
    /// checked against the table.
    fn read_rows(
        &mut self,
        remote: &[u64],
        rows: &[usize],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let geometry = self.table.geometry();
        let reads: Vec<RdmaRead> = rows
            .iter()
            .map(|&i| RdmaRead {
                local_addr: self.buffer.slot_addr(i),
                local_lkey: self.buffer.lkey(),
                remote_addr: remote[i],
                remote_rkey: self.table.rkey(),
                // The rest of the stride is padding, not worth the traffic.
                length: geometry.live_len(),
            })
            .collect();
        self.qp.read_all(&reads, |_| {
            std::hint::spin_loop();
            Ok(())
        })?;
        self.flush_gpudirect_writes()
    }

    /// Make third-party DMA writes (the NIC's RDMA READ completions) visible
    /// to subsequently launched device work. A CPU-observed CQE orders the
    /// data for the CPU, not for the GPU; this flush closes that gap where
    /// the device does not close it itself.
    fn flush_gpudirect_writes(&self) -> Result<(), Box<dyn std::error::Error>> {
        if self.visibility == WriteVisibility::Native {
            return Ok(());
        }
        // The flush acts on the calling thread's current context, and a
        // gather may run on any thread: make it ours.
        self.cuda_ctx.bind_to_thread()?;
        // SAFETY: no pointers involved; both enum arguments are valid, and
        // this client's context is current on the calling thread.
        let res = unsafe {
            sys::cuFlushGPUDirectRDMAWrites(
                sys::CUflushGPUDirectRDMAWritesTarget::CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX,
                sys::CUflushGPUDirectRDMAWritesScope::CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER,
            )
        };
        check(res, "cuFlushGPUDirectRDMAWrites")?;
        Ok(())
    }

    /// Access the validator, whose stream the gathers run on.
    pub fn validator(&self) -> &SeqlockValidator {
        &self.validator
    }

    /// Feature dimension.
    pub fn feature_dim(&self) -> usize {
        self.table.geometry().feature_dim()
    }

    /// The remote feature table, as parsed from the server's advertisement.
    pub fn table(&self) -> &RemoteTable {
        &self.table
    }

    /// The CUDA context the gathers land in.
    pub fn cuda_context(&self) -> &Arc<CudaContext> {
        &self.cuda_ctx
    }
}

#[cfg(test)]
mod tests {
    use super::WriteVisibility;

    /// Ordering 0/100/200 is none/owner/all devices; option bit 1 is the
    /// host flush, bit 2 the stream-memop one, which this client does not use.
    #[test]
    fn a_device_that_cannot_show_remote_writes_is_refused() {
        let of = WriteVisibility::from_attributes;
        assert_eq!(of(100, 0), Some(WriteVisibility::Native));
        assert_eq!(of(200, 3), Some(WriteVisibility::Native));
        assert_eq!(of(0, 1), Some(WriteVisibility::HostFlush));
        assert_eq!(of(0, 3), Some(WriteVisibility::HostFlush));
        assert_eq!(of(0, 0), None);
        assert_eq!(of(0, 2), None);
    }
}
