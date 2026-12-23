//! K2.1 IBGDA GPU WQE poster (NVRTC).

use crate::gpu::driver::{bind, check};
use aethergraph_core::{IbgdaQueue, Mlx5RdmaReadWqe};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg, sys,
};
use std::ffi::c_void;
use std::io;
use std::sync::Arc;

pub(super) const KERNEL_SRC: &str = include_str!("ibgda_post.cu");
const KERNEL_NAME: &str = "ibgda_post_rdma_read";

/// mlx5 WQE basic-block size in bytes; one RDMA READ WQE per block.
const WQE_BB: usize = 64;

/// One batch of RDMA READs as device arrays, all the same length.
pub struct IbgdaReadBatch<'a> {
    local_addrs: &'a CudaSlice<u64>,
    lkeys: &'a CudaSlice<u32>,
    byte_counts: &'a CudaSlice<u32>,
    remote_addrs: &'a CudaSlice<u64>,
    rkeys: &'a CudaSlice<u32>,
    len: usize,
}

impl<'a> IbgdaReadBatch<'a> {
    /// Pair up the per-READ arrays; errors unless every one holds the same
    /// number of READs and every length is one a data segment can carry
    /// ([`Mlx5RdmaReadWqe::valid_byte_count`]): zero would read 2 GiB.
    ///
    /// Checking the lengths copies `byte_counts` to the host, after everything
    /// queued on its stream; a batch can be posted any number of times.
    pub fn new(
        local_addrs: &'a CudaSlice<u64>,
        lkeys: &'a CudaSlice<u32>,
        byte_counts: &'a CudaSlice<u32>,
        remote_addrs: &'a CudaSlice<u64>,
        rkeys: &'a CudaSlice<u32>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let len = local_addrs.len();
        let lens = [
            lkeys.len(),
            byte_counts.len(),
            remote_addrs.len(),
            rkeys.len(),
        ];
        if lens.iter().any(|&l| l != len) {
            return Err(format!(
                "IBGDA batch arrays differ in length: {len} local addresses vs {lens:?}"
            )
            .into());
        }
        let mut lengths = vec![0u32; len];
        if len > 0 {
            byte_counts
                .stream()
                .memcpy_dtoh(byte_counts, &mut lengths)?;
        }
        if let Some((i, bytes)) = lengths
            .iter()
            .enumerate()
            .find(|&(_, &bytes)| !Mlx5RdmaReadWqe::valid_byte_count(bytes))
        {
            return Err(format!("READ {i}: a data segment cannot carry {bytes} bytes").into());
        }
        Ok(Self {
            local_addrs,
            lkeys,
            byte_counts,
            remote_addrs,
            rkeys,
            len,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// A QP's UAR doorbell register mapped into the GPU's address space, so a
/// kernel can ring the NIC itself.
pub struct UarMapping {
    ctx: Arc<CudaContext>,
    page: *mut c_void,
    device: sys::CUdeviceptr,
}

// SAFETY: the pointer is only an identity handed back to the driver; the
// register is written by device code, never through this struct.
unsafe impl Send for UarMapping {}
// SAFETY: as above.
unsafe impl Sync for UarMapping {}

impl UarMapping {
    /// UARs are mapped in units of this many bytes.
    const PAGE: usize = 4096;

    /// Map the page holding `register` for the GPU behind `ctx`.
    ///
    /// # Safety
    /// `register` must be the doorbell register of a live UAR this process
    /// has mapped (`mlx5dv_devx_uar::reg_addr`), and stay mapped until the
    /// value drops. No one else may ring it meanwhile.
    pub unsafe fn new(ctx: &Arc<CudaContext>, register: *mut c_void) -> io::Result<Self> {
        bind(ctx)?;
        let offset = register.addr() % Self::PAGE;
        let page = register.wrapping_byte_sub(offset);
        // SAFETY: `page` is one mapped page of device registers per the
        // caller; IOMEMORY is how such a range is registered.
        let res = unsafe {
            sys::cuMemHostRegister_v2(
                page,
                Self::PAGE,
                sys::CU_MEMHOSTREGISTER_IOMEMORY | sys::CU_MEMHOSTREGISTER_DEVICEMAP,
            )
        };
        check(res, "cuMemHostRegister on the UAR")?;
        // Registered from here on, so an error below unregisters it.
        let mut this = Self {
            ctx: ctx.clone(),
            page,
            device: 0,
        };
        // SAFETY: `page` was just registered with DEVICEMAP; `device` is a
        // valid out-pointer.
        let res = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut this.device, page, 0) };
        check(res, "cuMemHostGetDevicePointer on the UAR")?;
        this.device += offset as u64;
        Ok(this)
    }
}

impl Drop for UarMapping {
    fn drop(&mut self) {
        if let Err(e) = bind(&self.ctx) {
            tracing::warn!(error = %e, "UAR mapping: unregister without its context");
        }
        // SAFETY: `page` was registered in `new` and is unregistered once.
        let res = unsafe { sys::cuMemHostUnregister(self.page) };
        if let Err(e) = check(res, "cuMemHostUnregister on the UAR") {
            tracing::warn!(error = %e, "UAR mapping teardown");
        }
    }
}

/// Compiled IBGDA post kernel plus the queue state it posts against.
///
/// The host owns the producer count: a batch takes the next `len` WQE
/// indices, and one that would overwrite a slot the HCA has not consumed is
/// refused before launch. Retire completed WQEs with [`Self::retire`] as
/// their CQEs are polled.
pub struct IbgdaPoster {
    stream: Arc<CudaStream>,
    func: CudaFunction,
    uar: UarMapping,
    qpn: u32,
    depth: u32,
    /// WQEs written in the running batch (device-side counter).
    done: CudaSlice<u32>,
    posted: u64,
    retired: u64,
    /// A launch failed, so whether its WQEs went out is unknown.
    failed: bool,
}

impl IbgdaPoster {
    /// Compile the kernel for a send queue of `depth` WQEs on QP `qpn`,
    /// whose doorbell register is `uar`.
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        uar: UarMapping,
        qpn: u32,
        depth: u32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if !depth.is_power_of_two() || depth > IbgdaQueue::MAX_DEPTH {
            return Err(format!(
                "IBGDA depth {depth} must be a power of two in 1..={}",
                IbgdaQueue::MAX_DEPTH
            )
            .into());
        }
        if qpn > 0x00ff_ffff {
            return Err("mlx5 QPN exceeds 24 bits".into());
        }
        Ok(Self {
            stream: stream.clone(),
            func: super::load_unit(ctx, KERNEL_SRC)?.load_function(KERNEL_NAME)?,
            uar,
            qpn,
            depth,
            done: stream.alloc_zeros(1)?,
            posted: 0,
            retired: 0,
            failed: false,
        })
    }

    /// WQEs posted and not yet retired.
    pub fn in_flight(&self) -> u64 {
        self.posted - self.retired
    }

    /// Mark `n` WQEs complete, freeing their slots. A batch raises one CQE,
    /// on its last WQE, which completes all of it.
    pub fn retire(&mut self, n: u64) -> Result<(), Box<dyn std::error::Error>> {
        if n > self.in_flight() {
            return Err(
                format!("retiring {n} WQEs but only {} in flight", self.in_flight()).into(),
            );
        }
        self.retired += n;
        Ok(())
    }

    /// Post one RDMA READ WQE per entry of `batch` into `ring` (the send
    /// queue, `depth` 64-byte blocks), publish them through `dbr` (the
    /// two-word doorbell record), and ring the NIC.
    ///
    /// After a failed launch the queue's contents are unknown and every
    /// later post is refused; the QP needs a reset and a new poster.
    pub fn post(
        &mut self,
        ring: &mut CudaSlice<u8>,
        dbr: &mut CudaSlice<u32>,
        batch: &IbgdaReadBatch<'_>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if self.failed {
            return Err("an earlier IBGDA launch failed; reset the QP".into());
        }
        if batch.is_empty() {
            return Ok(());
        }
        if ring.len() < self.depth as usize * WQE_BB {
            return Err(format!(
                "ring holds {} bytes, needs {} for {} WQEs",
                ring.len(),
                self.depth as usize * WQE_BB,
                self.depth
            )
            .into());
        }
        if dbr.len() < 2 {
            return Err("doorbell record needs two words".into());
        }
        let free = u64::from(self.depth) - self.in_flight();
        if batch.len() as u64 > free {
            return Err(format!(
                "{} WQEs exceed the {free} free send-queue slots; retire completions first",
                batch.len()
            )
            .into());
        }
        let n = i32::try_from(batch.len())?;
        let depth_mask = self.depth - 1;
        // WQE indices are 16-bit, so the low word of the count is enough.
        let base = self.posted as u32;
        let threads = 256u32;
        // SAFETY: matches ibgda_post_rdma_read. Every array holds `n`
        // entries (checked by `IbgdaReadBatch`), the ring holds `depth`
        // blocks, the record two words, and the batch takes at most `free`
        // indices, so no slot the HCA still owns is overwritten.
        let launched = unsafe {
            self.stream
                .launch_builder(&self.func)
                .arg(ring)
                .arg(dbr)
                .arg(&self.uar.device)
                .arg(&self.qpn)
                .arg(&depth_mask)
                .arg(&base)
                .arg(&mut self.done)
                .arg(batch.local_addrs)
                .arg(batch.lkeys)
                .arg(batch.byte_counts)
                .arg(batch.remote_addrs)
                .arg(batch.rkeys)
                .arg(&n)
                .launch(LaunchConfig {
                    grid_dim: ((n as u32).div_ceil(threads), 1, 1),
                    block_dim: (threads, 1, 1),
                    shared_mem_bytes: 0,
                })
        };
        self.failed = launched.is_err();
        launched?;
        self.posted += batch.len() as u64;
        Ok(())
    }
}
