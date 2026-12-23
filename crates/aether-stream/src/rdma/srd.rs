//! AWS EFA SRD (Scalable Reliable Datagram) RDMA READ path.
//!
//! EFA on AWS does not expose classic RC QPs — `ibv_create_qp` with
//! `IBV_QPT_RC` returns failure against an EFA device. The supported
//! transport is SRD: a reliable-delivery, datagram-style protocol that
//! carries RDMA READ (and WRITE, ATOMIC on modern firmware) on top of a
//! driver QP (`IBV_QPT_DRIVER` + `efadv_create_qp_ex` with
//! `driver_qp_type = SRD`). Completions come off an `ibv_cq_ex` via the
//! builder API.
//!
//! Callers pick up an `SrdContext`, create an `SrdQp` on it, exchange
//! endpoints (GID + QPN + QKEY) with the peer, and post RDMA READs. The
//! builder calls behind a post or a poll are wrapped to a single FFI crossing
//! by the C shim in `csrc/ibv_shim.c`, so Rust never chases `ibv_qp_ex`'s
//! function-pointer builder at the FFI boundary.
//!
//! Every verbs object holds an `Arc` to what it was created on (QP → CQ →
//! device), so teardown runs child-before-parent however handles drop.

use super::context::{RegisteredMr, verb_error};
use super::efa_ffi::*;
use super::ffi::{
    IBV_ACCESS_LOCAL_WRITE, IBV_QP_PKEY_INDEX, IBV_QP_PORT, IBV_QP_QKEY, IBV_QP_SQ_PSN,
    IBV_QP_STATE, IBV_QPS_ERR, IBV_QPS_INIT, IBV_QPS_RTR, IBV_QPS_RTS, IBV_WC_SUCCESS, IbvAhAttr,
    IbvContext, IbvDevice, IbvGid, IbvGlobalRoute, IbvPd, IbvQp, IbvQpAttr, IbvQpCap,
};
use super::layout::{RemoteTable, RowState};
use super::retry::Backoff;
use super::session;
use crate::feature_table::FeatureSchema;
use serde::{Deserialize, Serialize};
use std::alloc::Layout;
use std::collections::HashMap;
use std::io;
use std::net::TcpStream;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

/// Default SRD QP capabilities. `max_send_sge` is capped at 2 on current
/// EFA firmware — callers wanting longer per-WR SGLs need to chain WRs.
/// `max_recv_wr` must be ≥ 1 on SRD; the EFA driver rejects INIT transitions
/// on QPs whose recv queue is zero-sized even when no receives will be
/// posted. Upper bounds against the device's `max_sq_wr`/`max_rq_wr`
/// (currently 4096/1 on c6gn.16xlarge) are the caller's responsibility —
/// `srd_qp_cap_ablation` in `tests/srd_e2e.rs` sweeps the supported space.
pub const DEFAULT_SRD_QP_CAP: IbvQpCap = IbvQpCap {
    max_send_wr: 4096,
    max_recv_wr: 1,
    max_send_sge: 1,
    max_recv_sge: 1,
    max_inline_data: 0,
};

/// Q-key used on the SRD path. EFA does not enforce any particular value,
/// but both ends must agree — we hardcode a single constant so the control
/// plane doesn't need to carry it.
pub const DEFAULT_SRD_QKEY: u32 = 0x1111_1111;

/// Wall-clock bound on draining one posted batch before the QP is forced
/// into the error state to flush it.
const DRAIN_DEADLINE: Duration = Duration::from_secs(30);

/// Everything a peer needs to address us: GID + QPN + QKEY. Exchange these
/// out-of-band (TCP control plane) before posting reads. The peer creates
/// their OWN `ibv_ah` pointing at our GID — AHN is a local identifier the
/// kernel assigns to that handle, not something the peer needs from us.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SrdEndpoint {
    /// Local GID that identifies the EFA port.
    pub gid: [u8; 16],
    /// Our SRD QP number.
    pub qpn: u32,
    /// Shared QKEY. Mismatch between sender and receiver produces
    /// `IBV_WC_GENERAL_ERR` on completion.
    pub qkey: u32,
}

/// SRD advertisement: everything a client needs to read from our feature
/// table over SRD — MR rkey, base address, schema, plus our SRD endpoint
/// so the client can address us.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SrdAdvertisement {
    /// Base virtual address of the feature table on the server.
    pub base_addr: u64,
    /// Remote key from the server's `ibv_reg_mr`.
    pub rkey: u32,
    /// Feature table layout.
    pub schema: FeatureSchema,
    /// Server's SRD endpoint (GID + QPN + QKEY).
    pub endpoint: SrdEndpoint,
}

/// An advertisement plus the control connection behind it. The server answers
/// this client's READs for as long as the connection stays open.
#[derive(Debug)]
pub struct SrdSession {
    pub advertisement: SrdAdvertisement,
    _conn: Option<TcpStream>,
}

/// For an application that carries the advertisement itself and keeps the
/// server's address handle for this client alive by its own means.
impl From<SrdAdvertisement> for SrdSession {
    fn from(advertisement: SrdAdvertisement) -> Self {
        Self {
            advertisement,
            _conn: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Context
// ---------------------------------------------------------------------------

/// An open EFA device and its protection domain, kept alive by every object
/// created on it.
struct SrdDevice {
    context: *mut IbvContext,
    pd: *mut IbvPd,
}

// SAFETY: ibverbs contexts and PDs are thread-safe after creation.
unsafe impl Send for SrdDevice {}
// SAFETY: see Send impl above.
unsafe impl Sync for SrdDevice {}

impl Drop for SrdDevice {
    fn drop(&mut self) {
        // SAFETY: every object on this PD holds an `Arc<SrdDevice>`, so
        // none is left.
        let rc = unsafe { super::ffi::ibv_dealloc_pd(self.pd) };
        if rc != 0 {
            tracing::warn!(rc, "ibv_dealloc_pd failed");
        }
        // SAFETY: opened in `SrdContext::open`; nothing created on it remains.
        let rc = unsafe { super::ffi::ibv_close_device(self.context) };
        if rc != 0 {
            tracing::warn!(rc, "ibv_close_device failed");
        }
    }
}

/// The extended CQ, kept alive by every QP created on it.
struct SrdCq {
    cq_ex: *mut IbvCqEx,
    // Released after `Drop::drop` destroys the CQ.
    _dev: Arc<SrdDevice>,
}

// SAFETY: ibverbs CQs are thread-safe after creation.
unsafe impl Send for SrdCq {}
// SAFETY: see Send impl above.
unsafe impl Sync for SrdCq {}

impl Drop for SrdCq {
    fn drop(&mut self) {
        // SAFETY: `cq_ex` was created in `SrdContext::open` and is live.
        let cq = unsafe { aether_ibv_cq_ex_to_cq(self.cq_ex) };
        // SAFETY: every QP on the CQ holds an `Arc<SrdCq>`, so none is left.
        let rc = unsafe { super::ffi::ibv_destroy_cq(cq) };
        if rc != 0 {
            tracing::warn!(rc, "ibv_destroy_cq failed");
        }
    }
}

/// The verbs device list, freed on drop.
struct DeviceList {
    list: *mut *mut IbvDevice,
    len: usize,
}

impl DeviceList {
    fn get() -> io::Result<Self> {
        let mut n: i32 = 0;
        // SAFETY: ibverbs FFI; `n` is a valid out-param.
        let list = unsafe { super::ffi::ibv_get_device_list(&mut n) };
        if list.is_null() {
            return Err(verb_error("ibv_get_device_list"));
        }
        Ok(Self {
            list,
            len: usize::try_from(n).unwrap_or(0),
        })
    }

    /// Open device `index` if it is an EFA device that can RDMA READ.
    fn open(&self, index: usize) -> io::Result<*mut IbvContext> {
        if index >= self.len {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("device {index} of {}", self.len),
            ));
        }
        // SAFETY: `index < len`, so the slot is in-bounds of the live list.
        let slot = unsafe { self.list.add(index) };
        // SAFETY: as above; every slot below `len` holds a device pointer.
        let dev = unsafe { *slot };
        // SAFETY: `dev` is a valid device pointer from the live list.
        let context = unsafe { super::ffi::ibv_open_device(dev) };
        if context.is_null() {
            return Err(verb_error("ibv_open_device"));
        }
        let mut attr = EfadvDeviceAttr::default();
        // SAFETY: `context` is open; `attr` is a valid out-param of the size
        // passed. Non-EFA devices return an error.
        let rc =
            unsafe { efadv_query_device(context, &mut attr, size_of::<EfadvDeviceAttr>() as u32) };
        if rc != 0 || attr.device_caps & EFADV_DEVICE_ATTR_CAPS_RDMA_READ == 0 {
            // SAFETY: opened above and handed to nobody.
            unsafe { super::ffi::ibv_close_device(context) };
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("device {index} is not an EFA device with RDMA_READ capability"),
            ));
        }
        Ok(context)
    }
}

impl Drop for DeviceList {
    fn drop(&mut self) {
        // SAFETY: returned by `ibv_get_device_list` and not yet freed.
        unsafe { super::ffi::ibv_free_device_list(self.list) };
    }
}

/// An opened EFA device with a PD and an extended CQ.
pub struct SrdContext {
    dev: Arc<SrdDevice>,
    cq: Arc<SrdCq>,
    cq_depth: u32,
    port_gid: IbvGid,
    gid_index: u8,
}

impl SrdContext {
    /// Indices of the EFA devices on this host that can RDMA READ, for
    /// [`Self::open_on_device`]. Multi-NIC instances have several; having none
    /// is an error, so the list is never empty.
    pub fn devices() -> io::Result<Vec<usize>> {
        let list = DeviceList::get()?;
        let mut capable = Vec::new();
        for index in 0..list.len {
            if let Ok(context) = list.open(index) {
                // SAFETY: just opened, with nothing created on it.
                unsafe { super::ffi::ibv_close_device(context) };
                capable.push(index);
            }
        }
        if capable.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "no EFA device with RDMA_READ capability",
            ));
        }
        Ok(capable)
    }

    /// Open the first EFA device; see [`Self::open_on_device`].
    pub fn open(cq_size: u32, gid_index: u8) -> io::Result<Self> {
        Self::open_on_device(cq_size, gid_index, Self::devices()?[0])
    }

    /// Open EFA device `device_index` and allocate a PD + extended CQ.
    /// The CQ is sized to `cq_size` CQEs, WITH `IBV_WC_EX_WITH_BYTE_LEN` so
    /// completions carry a byte count.
    pub fn open_on_device(cq_size: u32, gid_index: u8, device_index: usize) -> io::Result<Self> {
        let context = DeviceList::get()?.open(device_index)?;
        tracing::debug!(device_index, "opened EFA device");

        // SAFETY: `context` is the just-opened device context.
        let pd = unsafe { super::ffi::ibv_alloc_pd(context) };
        if pd.is_null() {
            let err = verb_error("ibv_alloc_pd");
            // SAFETY: `context` is non-null and not yet closed.
            unsafe { super::ffi::ibv_close_device(context) };
            return Err(err);
        }
        // From here every early return unwinds through the RAII owners.
        let dev = Arc::new(SrdDevice { context, pd });

        let mut cq_attr = IbvCqInitAttrEx::zeroed();
        cq_attr.cqe = cq_size;
        cq_attr.wc_flags = IBV_WC_EX_WITH_BYTE_LEN;
        // SAFETY: `context` is open; `cq_attr` is initialized above.
        let cq_ex = unsafe { ibv_create_cq_ex(context, &mut cq_attr) };
        if cq_ex.is_null() {
            return Err(verb_error("ibv_create_cq_ex"));
        }
        let cq = Arc::new(SrdCq {
            cq_ex,
            _dev: dev.clone(),
        });

        // SAFETY: zeroed init of POD struct is sound.
        let mut port_gid: IbvGid = unsafe { std::mem::zeroed() };
        // SAFETY: `context` is open; `port_gid` is a valid out-param.
        let rc = unsafe { super::ffi::ibv_query_gid(context, 1, gid_index as i32, &mut port_gid) };
        if rc != 0 {
            return Err(io::Error::other(format!(
                "ibv_query_gid({gid_index}) rc={rc}"
            )));
        }

        Ok(Self {
            dev,
            cq,
            cq_depth: cq_size,
            port_gid,
            gid_index,
        })
    }

    /// Register a memory region for local write (SGE destination) or remote
    /// read (peer source). The MR keeps the PD alive until it deregisters.
    ///
    /// # Safety
    /// Same contract as [`super::context::RdmaContext::reg_mr`]:
    /// `[addr, addr + len)` must stay valid until the MR drops and every WR
    /// referencing it has completed, and no Rust reference to bytes a WR
    /// targets may be live while that WR is in flight.
    pub unsafe fn reg_mr(
        &self,
        addr: *mut u8,
        len: usize,
        access: i32,
    ) -> io::Result<RegisteredMr> {
        // SAFETY: the PD is alive; `addr/len/access` are the caller's contract.
        let mr =
            unsafe { super::ffi::ibv_reg_mr(self.dev.pd, addr as *mut libc::c_void, len, access) };
        if mr.is_null() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `mr` is a fresh registration on this context's PD.
        Ok(unsafe { RegisteredMr::from_raw(mr, self.dev.clone()) })
    }

    /// Raw PD pointer. Using it is `unsafe`; it lives as long as this
    /// context or anything created on it.
    pub fn pd(&self) -> *mut IbvPd {
        self.dev.pd
    }

    /// Raw extended-CQ pointer; same lifetime rule as [`Self::pd`].
    pub fn cq_ex(&self) -> *mut IbvCqEx {
        self.cq.cq_ex
    }

    /// Raw context pointer; same lifetime rule as [`Self::pd`].
    pub fn context_ptr(&self) -> *mut IbvContext {
        self.dev.context
    }

    /// Local GID. Peers need this to create an AH pointing at us.
    pub fn gid(&self) -> [u8; 16] {
        self.port_gid.raw
    }

    /// GID index we queried.
    pub fn gid_index(&self) -> u8 {
        self.gid_index
    }

    /// Drain one CQE through the extended-CQ builder API. Returns:
    ///   Ok(Some(snapshot)) on a real completion,
    ///   Ok(None) if the CQ was empty,
    ///   Err(_) on hard failure.
    pub fn poll_one(&self) -> io::Result<Option<AetherCqeSnapshot>> {
        let mut out = [AetherCqeSnapshot::default()];
        let got = self.poll_many(&mut out)?;
        Ok((got == 1).then_some(out[0]))
    }

    /// Drain up to `out.len()` CQEs in one FFI crossing.
    pub fn poll_many(&self, out: &mut [AetherCqeSnapshot]) -> io::Result<usize> {
        let want = u32::try_from(out.len()).unwrap_or(u32::MAX);
        // SAFETY: the CQ is alive; `out` has room for `want` snapshots.
        let got = unsafe { aether_ibv_poll_cq_ex_many(self.cq.cq_ex, out.as_mut_ptr(), want) };
        if got < 0 {
            return Err(io::Error::from_raw_os_error(-got));
        }
        Ok(got as usize)
    }
}

// ---------------------------------------------------------------------------
// Address handle
// ---------------------------------------------------------------------------

/// Wraps an `ibv_ah` with its AHN. Drop calls `ibv_destroy_ah`.
pub struct SrdAddressHandle {
    ah: *mut IbvAh,
    ahn: u16,
    // Released after `Drop::drop` destroys the AH.
    _dev: Arc<SrdDevice>,
}

// SAFETY: ibverbs AH handles are thread-safe to share.
unsafe impl Send for SrdAddressHandle {}
// SAFETY: see Send impl above.
unsafe impl Sync for SrdAddressHandle {}

impl SrdAddressHandle {
    /// Create an AH in the context's PD pointing at `remote_gid`, then
    /// extract the AHN via `efadv_query_ah`.
    pub fn create(ctx: &SrdContext, remote_gid: &[u8; 16]) -> io::Result<Self> {
        let mut ah_attr = IbvAhAttr {
            grh: IbvGlobalRoute {
                dgid: IbvGid { raw: *remote_gid },
                flow_label: 0,
                sgid_index: ctx.gid_index,
                hop_limit: 64,
                traffic_class: 0,
            },
            is_global: 1,
            port_num: 1,
            ..Default::default()
        };
        // SAFETY: the PD is alive; `ah_attr` is fully initialized above.
        let ah = unsafe { ibv_create_ah(ctx.dev.pd, &mut ah_attr) };
        if ah.is_null() {
            return Err(io::Error::last_os_error());
        }
        let mut efa = EfadvAhAttr::default();
        // SAFETY: `ah` is the just-created AH; `efa` is a valid out-param of
        // the size passed.
        let rc = unsafe { efadv_query_ah(ah, &mut efa, std::mem::size_of::<EfadvAhAttr>() as u32) };
        if rc != 0 {
            // SAFETY: `ah` is live and being abandoned on this error path.
            unsafe { ibv_destroy_ah(ah) };
            return Err(io::Error::other(format!("efadv_query_ah rc={rc}")));
        }
        Ok(Self {
            ah,
            ahn: efa.ahn,
            _dev: ctx.dev.clone(),
        })
    }

    pub fn ahn(&self) -> u16 {
        self.ahn
    }
    pub fn as_ptr(&self) -> *mut IbvAh {
        self.ah
    }
}

impl Drop for SrdAddressHandle {
    fn drop(&mut self) {
        // SAFETY: `self.ah` was created in `create` and is live until now.
        let rc = unsafe { ibv_destroy_ah(self.ah) };
        if rc != 0 {
            tracing::warn!(rc, "ibv_destroy_ah failed");
        }
    }
}

// ---------------------------------------------------------------------------
// SRD queue pair
// ---------------------------------------------------------------------------

/// An SRD QP, ready to send: SRD is connectionless, so nothing about reaching
/// that state depends on a peer.
pub struct SrdQp {
    qp: *mut IbvQp,
    qp_ex: *mut IbvQpEx,
    qkey: u32,
    max_send_wr: u32,
    /// Whether to post many READs per provider transaction. Cleared once the
    /// provider refuses a batch whose READs it then takes one by one.
    batches: AtomicBool,
    // Released after `Drop::drop` destroys the QP.
    cq: Arc<SrdCq>,
    _dev: Arc<SrdDevice>,
}

// SAFETY: ibverbs QP/QpEx handles are thread-safe after creation; the provider
// holds the send-queue lock across each builder transaction.
unsafe impl Send for SrdQp {}
// SAFETY: see Send impl above.
unsafe impl Sync for SrdQp {}

/// Where a batch of READs goes: the peer, and its MR's key.
struct SrdTarget<'a> {
    ah: &'a SrdAddressHandle,
    qpn: u32,
    qkey: u32,
    rkey: u32,
}

impl SrdQp {
    /// Create an SRD QP on the given context, using the extended-QP init path
    /// so we can post RDMA READ via the builder API, and bring it to RTS.
    pub fn create(ctx: &SrdContext, cap: &IbvQpCap) -> io::Result<Self> {
        Self::create_with_qkey(ctx, cap, DEFAULT_SRD_QKEY)
    }

    pub fn create_with_qkey(ctx: &SrdContext, cap: &IbvQpCap, qkey: u32) -> io::Result<Self> {
        // SAFETY: the extended CQ is alive.
        let cq_plain = unsafe { aether_ibv_cq_ex_to_cq(ctx.cq.cq_ex) };
        let mut attr = IbvQpInitAttrEx::zeroed();
        attr.send_cq = cq_plain;
        attr.recv_cq = cq_plain;
        attr.cap = *cap;
        attr.qp_type = IBV_QPT_DRIVER;
        attr.comp_mask = IBV_QP_INIT_ATTR_PD | IBV_QP_INIT_ATTR_SEND_OPS_FLAGS;
        attr.pd = ctx.dev.pd;
        attr.send_ops_flags = IBV_QP_EX_WITH_RDMA_READ;
        let mut efa = EfadvQpInitAttr {
            comp_mask: 0,
            driver_qp_type: EFADV_QP_DRIVER_TYPE_SRD,
            flags: 0,
            sl: 0,
            reserved: 0,
        };
        // SAFETY: the context is open; `attr` and `efa` are fully
        // initialized with the sizes passed.
        let qp = unsafe {
            efadv_create_qp_ex(
                ctx.dev.context,
                &mut attr,
                &mut efa,
                std::mem::size_of::<EfadvQpInitAttr>() as u32,
            )
        };
        if qp.is_null() {
            return Err(verb_error("efadv_create_qp_ex"));
        }
        // SAFETY: `qp` is the just-created QP.
        let qp_ex = unsafe { aether_ibv_qp_to_qp_ex(qp) };
        if qp_ex.is_null() {
            // SAFETY: `qp` is live and being abandoned on this error path.
            unsafe { super::ffi::ibv_destroy_qp(qp) };
            return Err(io::Error::other("ibv_qp_to_qp_ex failed"));
        }
        let this = Self {
            qp,
            qp_ex,
            qkey,
            max_send_wr: cap.max_send_wr,
            batches: AtomicBool::new(true),
            cq: ctx.cq.clone(),
            _dev: ctx.dev.clone(),
        };
        this.bring_up()?;
        Ok(this)
    }

    /// QP number — ship to the peer so they can target us.
    pub fn qpn(&self) -> u32 {
        // SAFETY: `self.qp` is live for this wrapper's lifetime; `qp_num` is
        // a plain field of the ibverbs-owned struct.
        unsafe { (*self.qp).qp_num }
    }

    /// Raw `ibv_qp_ex *` for callers that need to drive the builder API
    /// directly (e.g. the batched-read shim). Lifetime-tied to this `SrdQp`.
    pub fn qp_ex_ptr(&self) -> *mut IbvQpEx {
        self.qp_ex
    }

    /// Agreed-upon Q-key — ship to the peer with the endpoint.
    pub fn qkey(&self) -> u32 {
        self.qkey
    }

    /// Everything a peer needs to post RDMA READs targeting this QP:
    /// our GID + QPN + QKEY. The peer builds their own `ibv_ah` from our GID.
    pub fn endpoint(&self, ctx: &SrdContext) -> SrdEndpoint {
        SrdEndpoint {
            gid: ctx.gid(),
            qpn: self.qpn(),
            qkey: self.qkey,
        }
    }

    /// Run the full RESET → INIT → RTR → RTS state machine. SRD's RTS needs
    /// only the send-queue PSN; no timeout/retry_cnt knobs exist on SRD.
    fn bring_up(&self) -> io::Result<()> {
        // INIT — needs PKEY_INDEX + PORT + QKEY.
        // SAFETY: zeroed init of POD struct is sound.
        let mut attr: IbvQpAttr = unsafe { std::mem::zeroed() };
        attr.qp_state = IBV_QPS_INIT;
        attr.pkey_index = 0;
        attr.port_num = 1;
        attr.qkey = self.qkey;
        let mask = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_QKEY;
        // SAFETY: `self.qp` is live; `attr` is initialized for `mask`.
        let rc = unsafe { super::ffi::ibv_modify_qp(self.qp, &mut attr, mask) };
        if rc != 0 {
            return Err(io::Error::other(format!("SRD INIT rc={rc}")));
        }
        // RTR — bare state transition.
        // SAFETY: zeroed init of POD struct is sound.
        let mut attr: IbvQpAttr = unsafe { std::mem::zeroed() };
        attr.qp_state = IBV_QPS_RTR;
        // SAFETY: `self.qp` is live; `attr` is initialized for the mask.
        let rc = unsafe { super::ffi::ibv_modify_qp(self.qp, &mut attr, IBV_QP_STATE) };
        if rc != 0 {
            return Err(io::Error::other(format!("SRD RTR rc={rc}")));
        }
        // RTS — sq_psn only.
        // SAFETY: zeroed init of POD struct is sound.
        let mut attr: IbvQpAttr = unsafe { std::mem::zeroed() };
        attr.qp_state = IBV_QPS_RTS;
        attr.sq_psn = 0;
        // SAFETY: `self.qp` is live; `attr` is initialized for the mask.
        let rc =
            unsafe { super::ffi::ibv_modify_qp(self.qp, &mut attr, IBV_QP_STATE | IBV_QP_SQ_PSN) };
        if rc != 0 {
            return Err(io::Error::other(format!("SRD RTS rc={rc}")));
        }
        Ok(())
    }

    /// Move the QP to the error state, flushing every outstanding WR with
    /// an error completion. The QP is unusable afterwards.
    pub fn to_error(&self) -> io::Result<()> {
        // SAFETY: zeroed init of POD struct is sound.
        let mut attr: IbvQpAttr = unsafe { std::mem::zeroed() };
        attr.qp_state = IBV_QPS_ERR;
        // SAFETY: `self.qp` is live; `attr` is initialized for the mask.
        let rc = unsafe { super::ffi::ibv_modify_qp(self.qp, &mut attr, IBV_QP_STATE) };
        if rc != 0 {
            return Err(io::Error::other(format!("SRD → ERR rc={rc}")));
        }
        Ok(())
    }

    /// Post a single signaled RDMA READ on this SRD QP, addressed by the
    /// peer's AH + QPN + QKEY. Returns once the provider has taken it —
    /// the caller must still drain the CQ to observe the result.
    pub fn post_rdma_read(
        &self,
        wr_id: u64,
        ah: &SrdAddressHandle,
        remote_qpn: u32,
        remote_qkey: u32,
        local: &LocalBuf,
        remote: RemoteBuf,
    ) -> io::Result<()> {
        let to = SrdTarget {
            ah,
            qpn: remote_qpn,
            qkey: remote_qkey,
            rkey: remote.rkey,
        };
        let read = AetherSrdRead {
            remote_addr: remote.addr,
            local_addr: local.addr,
            length: remote.len,
            _pad: 0,
        };
        match self.post_reads(&to, wr_id, local.lkey, &[read]) {
            (_, Some(e)) => Err(e),
            (_, None) => Ok(()),
        }
    }

    /// Post `reads`, READ `i` carrying `base_wr_id + i`. Returns how many are
    /// in flight — each yields one completion to drain — and the provider's
    /// refusal, if it stopped short.
    fn post_reads(
        &self,
        to: &SrdTarget<'_>,
        base_wr_id: u64,
        lkey: u32,
        reads: &[AetherSrdRead],
    ) -> (usize, Option<io::Error>) {
        let refused = |rc: i32| {
            let err = io::Error::from_raw_os_error(rc);
            io::Error::new(err.kind(), format!("SRD READ post failed: {err}"))
        };
        if reads.len() > 1 && self.batches.load(Ordering::Relaxed) {
            match self.transact(to, base_wr_id, lkey, reads) {
                0 => return (reads.len(), None),
                // Nothing of the batch is in flight; try its READs singly.
                rc => tracing::debug!(rc, n = reads.len(), "SRD batch post refused"),
            }
        }
        for (i, read) in reads.iter().enumerate() {
            let wr_id = base_wr_id.wrapping_add(i as u64);
            let rc = self.transact(to, wr_id, lkey, std::slice::from_ref(read));
            if rc != 0 {
                return (i, Some(refused(rc)));
            }
        }
        if reads.len() > 1 {
            // Each READ was acceptable alone, so batching is what it refused.
            self.batches.store(false, Ordering::Relaxed);
        }
        (reads.len(), None)
    }

    /// One provider transaction: all of `reads` or, on a nonzero errno, none.
    fn transact(
        &self,
        to: &SrdTarget<'_>,
        base_wr_id: u64,
        lkey: u32,
        reads: &[AetherSrdRead],
    ) -> i32 {
        let n = u32::try_from(reads.len()).expect("bounded by the send queue");
        // SAFETY: the QP and AH are live and `reads` holds `n` entries; the NIC
        // bounds each local write by the lkey's MR, whose memory the (unsafe)
        // registration vouched for.
        unsafe {
            aether_ibv_post_rdma_reads_srd_batch(
                self.qp_ex,
                to.ah.as_ptr(),
                to.qpn,
                to.qkey,
                to.rkey,
                lkey,
                base_wr_id,
                reads.as_ptr(),
                n,
            )
        }
    }
}

impl Drop for SrdQp {
    fn drop(&mut self) {
        // SAFETY: `self.qp` was created in `create_with_qkey` and is live until now.
        let rc = unsafe { super::ffi::ibv_destroy_qp(self.qp) };
        if rc != 0 {
            tracing::warn!(rc, "ibv_destroy_qp failed");
        }
    }
}

// ---------------------------------------------------------------------------
// LocalBuf — small carrier for (lkey, addr). Keeps the post-site tidy.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct LocalBuf {
    pub lkey: u32,
    pub addr: u64,
}

impl LocalBuf {
    pub fn new(mr: &RegisteredMr, addr: *const u8) -> Self {
        Self {
            lkey: mr.lkey(),
            addr: addr as u64,
        }
    }
}

/// Remote-side counterpart of [`LocalBuf`]: the peer MR's rkey plus the
/// start address and byte length of the range to READ.
#[derive(Debug, Clone, Copy)]
pub struct RemoteBuf {
    pub rkey: u32,
    pub addr: u64,
    pub len: u32,
}

// ---------------------------------------------------------------------------
// Control plane (TCP) — carries the SRD advertisement + endpoint exchange
// ---------------------------------------------------------------------------

/// Serve the SRD advertisement over TCP. For each connecting client:
///   1. Receive the client's `SrdEndpoint` (GID + QPN + QKEY).
///   2. Create a local `ibv_ah` pointing at the client's GID — this
///      populates the server's EFA hardware peer table so that when the
///      server processes an incoming RDMA READ request from that client,
///      it can route the response back. Without this step, EFA rejects
///      incoming one-sided reads from an unknown peer (vendor_err=14,
///      `REMOTE_ERROR_UNKNOWN_PEER` on the client's completion).
///   3. Reply with the advertisement.
///
/// Handshakes run one at a time, each bounded as a whole. Clients behind one
/// GID share an address handle, which lives until the last of them closes its
/// control connection. Blocks forever; run in a dedicated thread.
pub fn serve_srd_control_plane(
    bind_addr: &str,
    adv: &SrdAdvertisement,
    ctx: &SrdContext,
) -> io::Result<()> {
    let mut peers: HashMap<[u8; 16], Weak<SrdAddressHandle>> = HashMap::new();
    session::serve(bind_addr, "SRD control plane", |conn, deadline| {
        let SrdEndpoint { gid, .. } = session::recv(conn, deadline)?;
        peers.retain(|_, ah| ah.strong_count() > 0);
        let ah = match peers.get(&gid).and_then(Weak::upgrade) {
            Some(ah) => ah,
            None => {
                let ah = Arc::new(SrdAddressHandle::create(ctx, &gid)?);
                peers.insert(gid, Arc::downgrade(&ah));
                ah
            }
        };
        session::send(conn, adv, deadline)?;
        Ok(Some(ah))
    })
}

/// Connect to a SRD server: send our local endpoint, then receive the
/// advertisement. The exchange is bounded as a whole. Keep the returned session
/// for as long as the endpoint is reading.
pub fn exchange_srd_endpoints(addr: &str, local: &SrdEndpoint) -> io::Result<SrdSession> {
    let mut conn = TcpStream::connect(addr)?;
    let deadline = session::handshake_deadline();
    session::send(&mut conn, local, deadline)?;
    Ok(SrdSession {
        advertisement: session::recv(&mut conn, deadline)?,
        _conn: Some(conn),
    })
}

// ---------------------------------------------------------------------------
// SrdFeatureClient — cross-node RDMA READ gather over SRD
// ---------------------------------------------------------------------------

/// Page-aligned, zeroed heap memory the NIC writes into. Held as a raw
/// pointer, never a `Box` or slice, so no Rust reference asserts exclusive
/// access while a READ lands in it.
struct DmaBuffer {
    ptr: NonNull<u8>,
    layout: Layout,
    /// The NIC may still write here: never free it.
    leaked: bool,
}

// SAFETY: the buffer is uniquely owned; access is gated by `&`/`&mut`
// borrows of the client that holds it.
unsafe impl Send for DmaBuffer {}
// SAFETY: see Send impl above; shared access is read-only.
unsafe impl Sync for DmaBuffer {}

impl DmaBuffer {
    fn zeroed(len: usize) -> io::Result<Self> {
        let layout = Layout::from_size_align(len.max(1), 4096)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        // SAFETY: `layout` has nonzero size.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(raw)
            .ok_or_else(|| io::Error::new(io::ErrorKind::OutOfMemory, "DMA buffer allocation"))?;
        Ok(Self {
            ptr,
            layout,
            leaked: false,
        })
    }

    fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }
}

impl Drop for DmaBuffer {
    fn drop(&mut self) {
        if self.leaked {
            return;
        }
        // SAFETY: allocated in `zeroed` with this layout.
        unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

/// Next per-batch tag for the high half of a READ's `wr_id`: never 0, which
/// marks no batch.
fn next_generation(g: u32) -> u32 {
    g.checked_add(1).unwrap_or(1)
}

/// Gather features from a remote SRD server into a locally-registered MR.
///
/// The client holds its own `SrdContext` + `SrdQp` (brought to RTS), a
/// locally-allocated + registered destination buffer, and an AH aimed at
/// the server's GID. Every row is READ once and accepted by its stamp, the
/// RDMA reader contract in `feature_table.rs`; a torn one is read again.
/// `gather` lends out the rows it validated, so they can be neither read
/// before a gather succeeded nor held while the NIC overwrites them.
///
/// If a drain cannot account for every posted READ, the QP is forced into
/// the error state and the client refuses further work; should even that
/// fail, the destination buffer is leaked rather than freed under the NIC.
pub struct SrdFeatureClient {
    // Drop order: the QP stops DMA, the MR deregisters, then the buffer it
    // covered is freed. The session goes last: the server answers until then.
    qp: SrdQp,
    dst_mr: RegisteredMr,
    dst: DmaBuffer,
    ah: SrdAddressHandle,
    ctx: SrdContext,
    session: SrdSession,
    table: RemoteTable,
    /// Rows the destination buffer holds.
    max_inflight: usize,
    /// Tags each post's `wr_id`s so its completions are told from any other's.
    generation: u32,
    /// Set once the QP has been forced into the error state.
    failed: bool,
}

impl SrdFeatureClient {
    /// Connect to `addr`: open a local SRD context + QP, ship our endpoint
    /// so the server can register us as a known EFA peer (required —
    /// otherwise the server's incoming RDMA READ handler rejects us with
    /// `REMOTE_ERROR_UNKNOWN_PEER`), then receive the advertisement and
    /// build a destination buffer of `max_inflight` slots.
    ///
    /// `gid_index`: which GID slot to use locally (typically 0 on EFA).
    pub fn connect(addr: &str, gid_index: u8, max_inflight: usize) -> io::Result<Self> {
        let device = SrdContext::devices()?[0];
        Self::connect_on_device(addr, gid_index, max_inflight, device)
    }

    /// [`Self::connect`] through the EFA device at `device_index`, one of
    /// [`SrdContext::devices`].
    pub fn connect_on_device(
        addr: &str,
        gid_index: u8,
        max_inflight: usize,
        device_index: usize,
    ) -> io::Result<Self> {
        let depth = u32::try_from(max_inflight)
            .ok()
            .filter(|&d| d > 0)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("max_inflight {max_inflight} must be in 1..=u32::MAX"),
                )
            })?;
        // Every READ is signaled and at most `max_inflight` are outstanding.
        let ctx = SrdContext::open_on_device(depth.max(16), gid_index, device_index)?;
        let cap = IbvQpCap {
            max_send_wr: depth.max(64),
            max_recv_wr: 1,
            max_send_sge: 1,
            max_recv_sge: 1,
            max_inline_data: 0,
        };
        let qp = SrdQp::create(&ctx, &cap)?;
        let local_ep = qp.endpoint(&ctx);
        let session = exchange_srd_endpoints(addr, &local_ep)?;
        let remote_qkey = session.advertisement.endpoint.qkey;
        // Sanity: server advertises a qkey we can match. If not, the QP we
        // already brought up has the wrong qkey and we can't talk to this
        // server — caller must rebuild with a matching qkey.
        if remote_qkey != local_ep.qkey {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "qkey mismatch: local {:#x} vs server {:#x}",
                    local_ep.qkey, remote_qkey
                ),
            ));
        }
        Self::from_components(ctx, qp, session, max_inflight)
    }

    /// Build a client from a QP and session the application set up itself.
    ///
    /// `qp` must have been created on `ctx`, and both its send queue and
    /// `ctx`'s CQ must hold `max_inflight` READs: every one is signaled, and a
    /// completion lost to a shallow CQ would never be drained.
    pub fn from_components(
        ctx: SrdContext,
        qp: SrdQp,
        session: impl Into<SrdSession>,
        max_inflight: usize,
    ) -> io::Result<Self> {
        let session = session.into();
        let adv = &session.advertisement;
        let table = RemoteTable::parse(adv.base_addr, adv.rkey, &adv.schema)?;
        if !Arc::ptr_eq(&qp.cq, &ctx.cq) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the SRD QP completes on another context's CQ",
            ));
        }
        let depth = qp.max_send_wr.min(ctx.cq_depth);
        if max_inflight == 0 || max_inflight > depth as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("max_inflight {max_inflight} must be in 1..={depth} for this QP and CQ"),
            ));
        }
        let ah = SrdAddressHandle::create(&ctx, &adv.endpoint.gid)?;

        let dst_len = max_inflight
            .checked_mul(table.geometry().stride())
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "destination buffer size overflows usize",
                )
            })?;
        let dst = DmaBuffer::zeroed(dst_len)?;
        // SAFETY: `dst` is owned by the client, freed only after the MR
        // deregisters (field order) and never once `leaked`; the NIC writes it
        // only inside `gather`, which holds `&mut self`.
        let dst_mr = unsafe { ctx.reg_mr(dst.as_ptr(), dst_len, IBV_ACCESS_LOCAL_WRITE) }?;

        Ok(Self {
            qp,
            dst_mr,
            dst,
            ah,
            ctx,
            session,
            table,
            max_inflight,
            generation: 0,
            failed: false,
        })
    }

    /// Remote schema — caller needs it to parse the returned slot bytes.
    pub fn schema(&self) -> &FeatureSchema {
        &self.session.advertisement.schema
    }

    /// The remote table, as parsed from the advertisement.
    pub fn table(&self) -> &RemoteTable {
        &self.table
    }

    /// The buffer's first `n` slots, back to back at the table's stride.
    fn rows(&self, n: usize) -> &[u8] {
        let len = n.min(self.max_inflight) * self.table.geometry().stride();
        // SAFETY: the owned buffer holds `max_inflight` strides; no READ is in
        // flight outside `gather`, which drains its own before looking here.
        unsafe { std::slice::from_raw_parts(self.dst.as_ptr(), len) }
    }

    /// Remote slot addresses for `nodes`, each checked against the table.
    fn remote_addrs(&self, nodes: &[usize]) -> io::Result<Vec<u64>> {
        if nodes.len() > self.max_inflight {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "{} nodes exceed max_inflight {}",
                    nodes.len(),
                    self.max_inflight
                ),
            ));
        }
        nodes
            .iter()
            .map(|&n| self.table.slot_addr(n as u64))
            .collect()
    }

    /// Post one READ per row in `rows`, row `i` into slot `i`. Returns how
    /// many were accepted — each yields one completion to drain — and the
    /// provider's refusal, if it stopped short.
    fn post_rows(&mut self, remote: &[u64], rows: &[usize]) -> (usize, Option<io::Error>) {
        if rows.is_empty() {
            return (0, None);
        }
        let stride = self.table.geometry().stride();
        let base = self.dst.as_ptr() as u64;
        let reads: Vec<AetherSrdRead> = rows
            .iter()
            .map(|&i| AetherSrdRead {
                remote_addr: remote[i],
                local_addr: base + (i * stride) as u64,
                length: self.table.geometry().live_len(),
                _pad: 0,
            })
            .collect();
        self.generation = next_generation(self.generation);
        let peer = &self.session.advertisement.endpoint;
        let to = SrdTarget {
            ah: &self.ah,
            qpn: peer.qpn,
            qkey: peer.qkey,
            rkey: self.table.rkey(),
        };
        // Every local range is a slot inside the registered buffer, and every
        // remote one a slot the table vouched for.
        let base_wr_id = u64::from(self.generation) << 32;
        self.qp
            .post_reads(&to, base_wr_id, self.dst_mr.lkey(), &reads)
    }

    /// Reap exactly `posted` completions of the last post. Every READ is
    /// signaled, so the count is exact; completions tagged with another
    /// generation are strays and are not counted. Past the deadline the QP
    /// is forced into the error state, which flushes what is left; if even
    /// that leaves READs unaccounted for, the buffer is leaked.
    fn drain(&mut self, posted: usize) -> io::Result<()> {
        if posted == 0 {
            return Ok(());
        }
        let tag = u64::from(self.generation);
        let mut batch = vec![AetherCqeSnapshot::default(); posted.min(256)];
        let mut reaped = 0usize;
        let mut first_err: Option<io::Error> = None;
        let mut deadline = Instant::now() + DRAIN_DEADLINE;
        let mut forced = false;
        while reaped < posted {
            let got = match self.ctx.poll_many(&mut batch) {
                Ok(n) => n,
                Err(e) => {
                    self.dst.leaked = true;
                    self.failed = true;
                    return Err(io::Error::other(format!("SRD CQ poll failed: {e}")));
                }
            };
            for snap in &batch[..got] {
                if snap.wr_id >> 32 != tag {
                    tracing::debug!(wr_id = snap.wr_id, "stray SRD completion");
                    continue;
                }
                reaped += 1;
                if snap.status != IBV_WC_SUCCESS && first_err.is_none() {
                    first_err = Some(io::Error::other(format!(
                        "SRD WC failed at wr_id {:#x}: status={} vendor_err={}",
                        snap.wr_id, snap.status, snap.vendor_err
                    )));
                }
            }
            if got == 0 {
                if Instant::now() >= deadline {
                    if forced {
                        self.dst.leaked = true;
                        return Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            format!("SRD gather reaped {reaped}/{posted} even after flushing"),
                        ));
                    }
                    // Flush the rest; each flushed READ still completes.
                    let _ = self.qp.to_error();
                    self.failed = true;
                    forced = true;
                    first_err.get_or_insert_with(|| {
                        io::Error::new(
                            io::ErrorKind::TimedOut,
                            format!(
                                "SRD gather stalled at {reaped}/{posted} after {DRAIN_DEADLINE:?}"
                            ),
                        )
                    });
                    deadline = Instant::now() + DRAIN_DEADLINE;
                }
                std::hint::spin_loop();
            }
        }
        // Completions observed; order the payload reads after them.
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        first_err.map_or(Ok(()), Err)
    }

    /// Drop the rows of `work` that arrived whole, leaving those to read
    /// again. A row nothing has been written to fails the gather: its features
    /// do not exist, however often it is read.
    fn retain_contended(&self, work: &mut Work<'_>) -> io::Result<()> {
        let g = self.table.geometry();
        let slots = self.rows(work.nodes.len());
        let mut unwritten = None;
        work.rows
            .retain(|&i| match g.classify(&slots[i * g.stride()..]) {
                RowState::Stable => false,
                RowState::Contended => true,
                RowState::Unwritten => {
                    unwritten.get_or_insert(work.nodes[i]);
                    true
                }
            });
        match unwritten {
            Some(node) => Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("node {node} has no features: nothing has been written to its row"),
            )),
            None => Ok(()),
        }
    }

    /// Read the `nodes` slots from the server and return them back to back at
    /// the table's slot stride: row `i` at `i * slot_size`, version and stamp
    /// included.
    ///
    /// Every node id is checked before anything is posted. Rows a writer holds
    /// are re-read with backoff for up to a second; a row never written fails
    /// at once with [`io::ErrorKind::NotFound`], naming the node.
    pub fn gather(&mut self, nodes: &[usize]) -> io::Result<&[u8]> {
        gather_shards(std::slice::from_mut(self), &[nodes])?;
        Ok(self.rows(nodes.len()))
    }
}

/// One shard's share of a gather.
struct Work<'n> {
    nodes: &'n [usize],
    /// Remote slot address of each node.
    remote: Vec<u64>,
    /// Indices into `nodes` not yet validated.
    rows: Vec<usize>,
}

/// Read `slices[s]` through `shards[s]`, re-reading contended rows. Posting is non-blocking, so every shard's DMA
/// runs concurrently from the calling thread.
fn gather_shards(shards: &mut [SrdFeatureClient], slices: &[&[usize]]) -> io::Result<()> {
    if let Some(i) = shards.iter().position(|s| s.failed) {
        return Err(io::Error::new(
            io::ErrorKind::BrokenPipe,
            format!("SRD shard {i}'s QP failed on an earlier gather; reconnect"),
        ));
    }
    let mut work: Vec<Work<'_>> = shards
        .iter()
        .zip(slices)
        .map(|(shard, &nodes)| {
            Ok(Work {
                nodes,
                remote: shard.remote_addrs(nodes)?,
                rows: (0..nodes.len()).collect(),
            })
        })
        .collect::<io::Result<_>>()?;

    let mut backoff = Backoff::start();
    loop {
        read_pending(shards, &work)?;
        for (shard, work) in shards.iter().zip(&mut work) {
            shard.retain_contended(work)?;
        }
        let Some((first, contended)) = work
            .iter()
            .find_map(|w| w.rows.first().map(|&i| w.nodes[i]))
            .map(|node| (node, work.iter().map(|w| w.rows.len()).sum::<usize>()))
        else {
            return Ok(());
        };
        if !backoff.wait() {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!("{contended} rows still being written, node {first} among them"),
            ));
        }
    }
}

/// Post each shard's pending rows, then drain every shard that posted
/// anything — even after a post error, the READs other shards (and a
/// short-stopped shard) put on the wire must be reaped.
fn read_pending(shards: &mut [SrdFeatureClient], work: &[Work<'_>]) -> io::Result<()> {
    let mut first_err: Option<io::Error> = None;
    let mut posted = vec![0usize; shards.len()];
    for ((shard, work), posted) in shards.iter_mut().zip(work).zip(&mut posted) {
        let (n, err) = shard.post_rows(&work.remote, &work.rows);
        *posted = n;
        if let Some(e) = err {
            first_err.get_or_insert(e);
        }
    }
    for (shard, n) in shards.iter_mut().zip(posted) {
        if let Err(e) = shard.drain(n) {
            first_err.get_or_insert(e);
        }
    }
    first_err.map_or(Ok(()), Err)
}

// ---------------------------------------------------------------------------
// SrdShardedFeatureClient — N independent (context, QP, AH, MR) shards
// driven in parallel so N doorbells can be in flight simultaneously. Single
// QP hits ~4.3 GB/s on c6gn.16xlarge; 4-shard pool reaches ~7 GB/s (adapter's
// shared-resource ceiling; further shards plateau).
// ---------------------------------------------------------------------------

/// Multi-QP SRD pool. Each shard is an independent `SrdFeatureClient`
/// (its own context, QP, AH, MR) assembled via its own TCP + bidirectional
/// endpoint exchange with the server. Shards take the host's EFA devices in
/// turn, so a multi-NIC instance reads through all of them. `gather(nodes)`
/// splits `nodes` evenly across shards, posts everywhere, then drains
/// everywhere, on the calling thread — no per-gather
/// OS thread spawn/join, which costs tens of microseconds and is on the order
/// of the gather itself.
pub struct SrdShardedFeatureClient {
    shards: Vec<SrdFeatureClient>,
    max_inflight_per_shard: usize,
}

impl SrdShardedFeatureClient {
    /// Connect `num_shards` independent shards to `addr`. Each shard has
    /// `max_inflight_per_shard` destination slots.
    pub fn connect(
        addr: &str,
        gid_index: u8,
        num_shards: usize,
        max_inflight_per_shard: usize,
    ) -> io::Result<Self> {
        if num_shards == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "num_shards must be > 0",
            ));
        }
        let devices = SrdContext::devices()?;
        let shards = (0..num_shards)
            .map(|i| {
                SrdFeatureClient::connect_on_device(
                    addr,
                    gid_index,
                    max_inflight_per_shard,
                    devices[i % devices.len()],
                )
            })
            .collect::<io::Result<_>>()?;
        Ok(Self {
            shards,
            max_inflight_per_shard,
        })
    }

    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    pub fn schema(&self) -> &FeatureSchema {
        self.shards[0].schema()
    }

    /// Split `nodes` evenly across shards, read every slice, and return the
    /// rows as one block per shard, in node order: concatenated, they are what
    /// [`SrdFeatureClient::gather`] returns for `nodes`.
    pub fn gather(&mut self, nodes: &[usize]) -> io::Result<Vec<&[u8]>> {
        let n = self.shards.len();
        let chunk = nodes.len().div_ceil(n);
        if chunk > self.max_inflight_per_shard {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "shard slice {chunk} > max_inflight_per_shard {}",
                    self.max_inflight_per_shard
                ),
            ));
        }
        let slices: Vec<&[usize]> = (0..n)
            .map(|i| {
                let start = (i * chunk).min(nodes.len());
                &nodes[start..(start + chunk).min(nodes.len())]
            })
            .collect();
        gather_shards(&mut self.shards, &slices)?;
        Ok(self
            .shards
            .iter()
            .zip(&slices)
            .map(|(shard, slice)| shard.rows(slice.len()))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generations_never_reach_the_untagged_value() {
        assert_eq!(next_generation(0), 1);
        assert_eq!(next_generation(u32::MAX - 1), u32::MAX);
        assert_eq!(next_generation(u32::MAX), 1);
    }
}
