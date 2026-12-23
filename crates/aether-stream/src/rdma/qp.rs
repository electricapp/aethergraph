//! RDMA queue pair lifecycle and batch RDMA READ posting.
//!
//! Manages RC (Reliable Connected) QP transitions through
//! RESET → INIT → RTR → RTS, and provides batch RDMA READ
//! with chained work requests (single doorbell).
//!
//! [`RdmaQp::create`] yields an [`UnconnectedQp`], which can only be connected:
//! providers accept a post to a QP that has no peer and never complete it.

use super::context::{Device, LinkLayer, RdmaContext, RegisteredCq, verb_error};
use super::ffi::*;
use super::srq::Srq;
use serde::{Deserialize, Serialize};
use std::io;
use std::net::TcpStream;
use std::ptr;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Path MTU both ends can carry: the smaller of the two ports' active MTUs.
/// An out-of-range peer MTU falls back to the local one; an invalid local one
/// to 1024, which every RoCE and IB link carries.
fn negotiate_path_mtu(local: u32, remote: u32) -> u32 {
    let valid = |m: u32| (IBV_MTU_256..=IBV_MTU_4096).contains(&m);
    let local = if valid(local) { local } else { IBV_MTU_1024 };
    if valid(remote) {
        local.min(remote)
    } else {
        local
    }
}

/// Reject an endpoint the local fabric cannot address.
///
/// Each link layer routes on a different field, so the one it does not use
/// is routinely zero — a RoCE peer has no LID at all, and an InfiniBand one
/// has no use for its GID until packets leave the subnet. Checking the field
/// that *is* used turns an unreachable peer into an error naming the fabric,
/// instead of an `ibv_modify_qp` failure at RTR that says only that the
/// transition failed.
fn validate_endpoint(
    link_layer: LinkLayer,
    local_gid: &[u8; 16],
    remote: &QpEndpoint,
) -> io::Result<()> {
    let empty = |gid: &[u8; 16]| gid.iter().all(|&b| b == 0);
    match link_layer {
        LinkLayer::InfiniBand if remote.lid == 0 => Err(io::Error::other(
            "InfiniBand port needs a peer LID, but the endpoint reported 0 \
             (is a subnet manager running?)",
        )),
        LinkLayer::InfiniBand
            if link_layer.needs_grh(local_gid, &remote.gid)
                && (empty(local_gid) || empty(&remote.gid)) =>
        {
            Err(io::Error::other(
                "one end picked an empty GID, so whether the InfiniBand peers share a subnet is \
                 unknown; use GID index 0, the port's own, on both",
            ))
        }
        LinkLayer::Ethernet if empty(&remote.gid) => Err(io::Error::other(
            "RoCE port routes on GIDs, but the endpoint reported an all-zero GID",
        )),
        _ => Ok(()),
    }
}

/// Endpoint info exchanged over TCP for QP connection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QpEndpoint {
    /// Queue pair number.
    pub qpn: u32,
    /// Local ID (IB fabrics).
    pub lid: u16,
    /// Global ID (RoCE).
    pub gid: [u8; 16],
    /// Packet sequence number.
    pub psn: u32,
    /// The port's active path MTU (`IBV_MTU_*`). Both ends connect at the
    /// smaller of the two.
    pub mtu: u32,
    /// READs and atomics this end serves at once, which bounds how many the
    /// peer may have in flight.
    pub read_depth: u8,
}

/// A single RDMA READ descriptor for batch posting.
pub struct RdmaRead {
    /// Local VRAM/host address to read into.
    pub local_addr: u64,
    /// Local key from ibv_reg_mr.
    pub local_lkey: u32,
    /// Remote address on the server.
    pub remote_addr: u64,
    /// Remote key from the server's advertisement.
    pub remote_rkey: u32,
    /// Number of bytes to read.
    pub length: u32,
}

/// A single RDMA WRITE descriptor for batch posting.
pub struct RdmaWrite {
    /// Local address the payload is written from.
    pub local_addr: u64,
    /// Local key from ibv_reg_mr.
    pub local_lkey: u32,
    /// Remote address the payload lands at.
    pub remote_addr: u64,
    /// Remote key from the target's advertisement (its MR must grant
    /// `IBV_ACCESS_REMOTE_WRITE`, and its QP `connect_with_access` must
    /// include it).
    pub remote_rkey: u32,
    /// Number of bytes to write.
    pub length: u32,
    /// When set, the WR becomes WRITE_WITH_IMM: the 32 bits are delivered
    /// verbatim with the receiver's recv completion, consuming one posted
    /// recv WR (see [`RdmaQp::post_recv_sentinels`]). `None` writes
    /// silently — no receiver-side completion at all.
    pub imm: Option<u32>,
}

/// The default QP access mask [`UnconnectedQp::connect`] applies: remote peers
/// may READ, nothing else. Protocols that accept incoming WRITEs or
/// atomics opt in via [`UnconnectedQp::connect_with_access`].
pub const DEFAULT_QP_ACCESS: u32 = IBV_ACCESS_REMOTE_READ as u32 | IBV_ACCESS_LOCAL_WRITE as u32;

/// Reusable SGE/WR arrays for chained posts, so a steady stream of batches
/// allocates nothing.
#[derive(Default)]
struct SendChain {
    sges: Vec<IbvSge>,
    wrs: Vec<IbvSendWr>,
}

impl SendChain {
    /// One single-SGE WR per item, linked in order. `fill` sets the opcode and
    /// its operands and returns the local buffer. WR `i` carries
    /// `base_wr_id + i`; every `signal_every`-th and the last are signaled, so
    /// draining to the last completion always has something to wait for.
    fn build<T>(
        &mut self,
        items: &[T],
        signal_every: usize,
        base_wr_id: u64,
        fill: impl Fn(&T, &mut IbvSendWr) -> IbvSge,
    ) -> &mut [IbvSendWr] {
        self.sges.clear();
        self.wrs.clear();
        self.sges.reserve(items.len());
        self.wrs.reserve(items.len());
        for (i, item) in items.iter().enumerate() {
            // SAFETY: zeroed init of a POD ibverbs struct is sound.
            let mut wr: IbvSendWr = unsafe { std::mem::zeroed() };
            wr.wr_id = base_wr_id.wrapping_add(i as u64);
            wr.num_sge = 1;
            if (i + 1).is_multiple_of(signal_every) || i + 1 == items.len() {
                wr.send_flags = IBV_SEND_SIGNALED;
            }
            self.sges.push(fill(item, &mut wr));
            self.wrs.push(wr);
        }
        // Link once both arrays have stopped moving.
        let sge = self.sges.as_mut_ptr();
        let head = self.wrs.as_mut_ptr();
        for (i, wr) in self.wrs.iter_mut().enumerate() {
            wr.sg_list = sge.wrapping_add(i);
            if i + 1 < items.len() {
                wr.next = head.wrapping_add(i + 1);
            }
        }
        &mut self.wrs
    }
}

/// Post `count` zero-length receive WRs, WR `i` carrying `base_wr_id + i`,
/// through `post` — the QP's or an SRQ's receive verb.
pub(super) fn post_sentinels(
    base_wr_id: u64,
    count: u32,
    post: impl FnOnce(*mut IbvRecvWr, &mut *mut IbvRecvWr) -> i32,
) -> io::Result<()> {
    let mut wrs: Vec<IbvRecvWr> = (0..u64::from(count))
        .map(|i| IbvRecvWr {
            wr_id: base_wr_id.wrapping_add(i),
            next: ptr::null_mut(),
            sg_list: ptr::null_mut(),
            num_sge: 0,
        })
        .collect();
    if wrs.is_empty() {
        return Ok(());
    }
    let head = wrs.as_mut_ptr();
    let last = wrs.len() - 1;
    for (i, wr) in wrs[..last].iter_mut().enumerate() {
        wr.next = head.wrapping_add(i + 1);
    }
    let mut bad: *mut IbvRecvWr = ptr::null_mut();
    match post(head, &mut bad) {
        0 => Ok(()),
        ret => {
            let accepted = wrs.iter().position(|wr| ptr::eq(wr, bad)).unwrap_or(0);
            Err(post_error("receive", ret, accepted, wrs.len()))
        }
    }
}

/// A refused post: the provider's errno, and how much of the chain it took.
fn post_error(what: &str, ret: i32, accepted: usize, posted: usize) -> io::Error {
    let err = io::Error::from_raw_os_error(ret);
    io::Error::new(
        err.kind(),
        format!("{what} post failed: {err} ({accepted} of {posted} WRs accepted)"),
    )
}

/// An RC queue pair with no peer yet.
#[must_use]
pub struct UnconnectedQp(RdmaQp);

impl UnconnectedQp {
    /// Get local endpoint for exchange over TCP control plane.
    pub fn endpoint(&self, ctx: &RdmaContext) -> QpEndpoint {
        self.0.endpoint(ctx)
    }

    /// Transition RESET → INIT → RTR → RTS to connect to a remote QP, letting
    /// it READ local memory ([`DEFAULT_QP_ACCESS`]) and nothing else.
    ///
    /// Path MTU and READ depth are the most both ends support.
    pub fn connect(self, ctx: &RdmaContext, remote: &QpEndpoint) -> io::Result<RdmaQp> {
        self.connect_with_access(ctx, remote, DEFAULT_QP_ACCESS)
    }

    /// [`Self::connect`] with an explicit responder access mask.
    ///
    /// `qp_access_flags` bounds what the *remote* peer may do to local
    /// memory through this QP; each MR's own access mask still applies on
    /// top. Pass `DEFAULT_QP_ACCESS | IBV_ACCESS_REMOTE_WRITE as u32` for
    /// push-mode publication, `| IBV_ACCESS_REMOTE_ATOMIC as u32` for
    /// one-sided claim/reservation protocols.
    pub fn connect_with_access(
        self,
        ctx: &RdmaContext,
        remote: &QpEndpoint,
        qp_access_flags: u32,
    ) -> io::Result<RdmaQp> {
        self.0.to_init(qp_access_flags)?;
        self.0.to_rtr(ctx, remote)?;
        self.0.to_rts(ctx, remote)?;
        Ok(self.0)
    }
}

/// Owns a connected RC queue pair. Created via [`RdmaQp::create`] and
/// [`UnconnectedQp::connect`], then used for RDMA READ operations.
///
/// Holds its CQs, SRQ, and device, so none of them can be destroyed while
/// the QP still references them.
pub struct RdmaQp {
    qp: *mut IbvQp,
    /// Send-queue depth callers may use. Posts are bounded against it so an
    /// over-long chain fails fast in Rust instead of overflowing the queue
    /// inside `ibv_post_send`. The QP is created one deeper, reserving the
    /// slot [`Self::stop`] posts its marker into.
    max_send_wr: u32,
    /// Behind a Mutex only for interior mutability: each QP is posted from
    /// one worker at a time, so the lock is uncontended.
    chain: std::sync::Mutex<SendChain>,
    // Released after `Drop::drop` destroys the QP.
    send_cq: RegisteredCq,
    recv_cq: RegisteredCq,
    _srq: Option<Srq>,
    /// The control connection that set this QP up. The peer releases its side
    /// when it closes.
    _session: Option<TcpStream>,
    /// Set by [`Self::stop`]; nothing posted since would run.
    stopped: bool,
    _dev: Arc<Device>,
}

// SAFETY: ibverbs QPs are thread-safe after creation (providers serialize
// posting internally); the scratch arrays sit behind a Mutex.
unsafe impl Send for RdmaQp {}
// SAFETY: see Send impl above.
unsafe impl Sync for RdmaQp {}

/// `wr_id` of the marker [`RdmaQp::stop`] posts behind a stopped QP.
pub const STOP_WR_ID: u64 = u64::MAX;

/// READs per doorbell in [`RdmaQp::read_all`]: few enough that the NIC starts
/// on a batch while the rest of it is still being built, enough that doorbells
/// stay rare.
const READ_CHUNK: usize = 256;

/// Longest [`RdmaQp::read_all`] goes without a completion. RC retries give up
/// well inside it (timeout 14 × retry_cnt 7 ≈ 0.5 s) and flush the QP, so only
/// a hung device reaches it.
const READ_STALL: Duration = Duration::from_secs(10);

/// Bound on draining a stopped QP; see [`RdmaQp::stop`].
const STOP_DEADLINE: Duration = Duration::from_secs(30);

/// Completion-queue depth a QP with `cap` needs when one CQ takes both its
/// send and receive completions.
pub const fn required_cq_depth(cap: &IbvQpCap) -> i32 {
    let depth = send_cq_depth(cap) + cap.max_recv_wr as u64;
    if depth > i32::MAX as u64 {
        i32::MAX
    } else {
        depth as i32
    }
}

/// Send completions a QP can have outstanding: one per send WR — a QP that
/// enters the error state flushes every one, signaled or not — plus the stop
/// marker. A shallower CQ overruns on the first transport error and loses the
/// very completion the drain is waiting for.
const fn send_cq_depth(cap: &IbvQpCap) -> u64 {
    cap.max_send_wr as u64 + 1
}

/// Refuse CQs too shallow for one QP's worst case.
fn check_cq_depths(
    cap: &IbvQpCap,
    send_cq: &RegisteredCq,
    recv_cq: &RegisteredCq,
    srq: Option<&Srq>,
) -> io::Result<()> {
    let sends = send_cq_depth(cap);
    // Receives on an SRQ are bounded by the SRQ, not by this QP's own queue.
    let recvs = u64::from(srq.map_or(cap.max_recv_wr, Srq::max_wr));
    let demands: &[(&RegisteredCq, u64)] = if send_cq.as_ptr() == recv_cq.as_ptr() {
        &[(send_cq, sends + recvs)]
    } else {
        &[(send_cq, sends), (recv_cq, recvs)]
    };
    for (cq, need) in demands {
        if u64::from(cq.capacity()) < *need {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("a CQ of {} cannot hold {need} completions", cq.capacity()),
            ));
        }
    }
    Ok(())
}

/// Caps for a QP that only answers peers' one-sided READs: it posts nothing,
/// so its CQ sees no traffic, and sharing one CQ across many of them (one per
/// connected client) is safe.
pub const RESPONDER_QP_CAP: IbvQpCap = IbvQpCap {
    max_send_wr: 1,
    max_recv_wr: 1,
    max_send_sge: 1,
    max_recv_sge: 1,
    max_inline_data: 0,
};

/// Default starting packet sequence number for new QPs.
///
/// Held at 0 rather than randomized per QP: this crate pulls in no randomness
/// source, and the QP endpoints are exchanged over an out-of-band TCP control
/// plane on a trusted fabric, so the off-path packet-injection guard a random
/// PSN provides is not relied on here. Both ends use this same value so the
/// RTR `rq_psn` and RTS `sq_psn` agree.
const DEFAULT_PSN: u32 = 0;

/// Default QP capabilities — sized for batched RDMA READ workloads typical of
/// the GNN feature gather use case. Callers with different needs (deeper
/// pipelining, larger SGL fanout, inline data) should construct their own
/// `IbvQpCap` and pass it to `RdmaQp::create`. The values here are NOT
/// auto-tuned against device caps — that's deliberate, peak performance code
/// must know its hardware.
pub const DEFAULT_QP_CAP: IbvQpCap = IbvQpCap {
    max_send_wr: 4096,
    max_recv_wr: 1, // RDMA READ doesn't need recv WRs
    max_send_sge: 1,
    max_recv_sge: 1,
    max_inline_data: 0,
};

impl RdmaQp {
    /// Create an RC queue pair with a CQ of its own, sized for `cap`.
    ///
    /// Use `DEFAULT_QP_CAP` for the sane GNN-gather defaults.
    pub fn create(ctx: &RdmaContext, cap: &IbvQpCap) -> io::Result<UnconnectedQp> {
        let cq = RegisteredCq::create(ctx.device(), required_cq_depth(cap), None)?;
        Self::create_with_cqs(ctx, cap, &cq, &cq)
    }

    /// Create an RC queue pair completing on the given CQs, for a CQ that
    /// raises events on a channel or is shared by QPs that stay quiet. Fails if
    /// a CQ could not hold this QP's worst case on its own.
    pub fn create_with_cqs(
        ctx: &RdmaContext,
        cap: &IbvQpCap,
        send_cq: &RegisteredCq,
        recv_cq: &RegisteredCq,
    ) -> io::Result<UnconnectedQp> {
        Self::create_inner(ctx, cap, send_cq, recv_cq, None)
    }

    fn create_inner(
        ctx: &RdmaContext,
        cap: &IbvQpCap,
        send_cq: &RegisteredCq,
        recv_cq: &RegisteredCq,
        srq: Option<&Srq>,
    ) -> io::Result<UnconnectedQp> {
        if cap.max_send_wr == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "max_send_wr must be > 0",
            ));
        }
        check_cq_depths(cap, send_cq, recv_cq, srq)?;
        // SAFETY: zeroed init of a POD ibverbs struct is sound.
        let mut init_attr: IbvQpInitAttr = unsafe { std::mem::zeroed() };
        init_attr.send_cq = send_cq.as_ptr();
        init_attr.recv_cq = recv_cq.as_ptr();
        if let Some(srq) = srq {
            init_attr.srq = srq.as_ptr() as *mut libc::c_void;
        }
        init_attr.qp_type = IBV_QPT_RC;
        init_attr.cap = *cap;
        // One slot past what callers may post, held for the stop marker.
        init_attr.cap.max_send_wr = cap
            .max_send_wr
            .checked_add(1)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "max_send_wr overflows"))?;

        // SAFETY: the PD and both CQs are alive (held below for the QP's
        // lifetime); `init_attr` is a valid in/out param.
        let qp = unsafe { ibv_create_qp(ctx.pd_ptr(), &mut init_attr) };
        if qp.is_null() {
            return Err(verb_error("ibv_create_qp"));
        }

        Ok(UnconnectedQp(Self {
            qp,
            max_send_wr: cap.max_send_wr,
            chain: std::sync::Mutex::default(),
            send_cq: send_cq.clone(),
            recv_cq: recv_cq.clone(),
            _srq: srq.cloned(),
            _session: None,
            stopped: false,
            _dev: ctx.device().clone(),
        }))
    }

    /// [`Self::create_with_cqs`] with receives drawn from a shared
    /// receive queue instead of a private one.
    ///
    /// The QP's own receive queue goes unused — sentinels are posted on
    /// the SRQ (`Srq::post_recv_sentinels`) and consumed by
    /// WRITE_WITH_IMM arrivals on *any* QP attached to it. Completions
    /// still land on this QP's `recv_cq`, which must hold as many as the SRQ
    /// has WRs. The QP holds the SRQ, so the SRQ outlives it.
    ///
    /// TODO(deferred): no product caller yet — `ShardedQpPool` uses the
    /// private-RQ [`Self::create_with_cqs`]. SRQ pays off on the *server*
    /// side, where one receive queue is shared across many client QPs so
    /// buffers scale with concurrent arrivals rather than with connection
    /// count; the in-tree server is examples-only. Revisit when the
    /// feature server becomes a product component.
    pub fn create_with_cqs_srq(
        ctx: &RdmaContext,
        cap: &IbvQpCap,
        send_cq: &RegisteredCq,
        recv_cq: &RegisteredCq,
        srq: &Srq,
    ) -> io::Result<UnconnectedQp> {
        Self::create_inner(ctx, cap, send_cq, recv_cq, Some(srq))
    }

    /// Send-queue depth this QP was created with (`IbvQpCap::max_send_wr`).
    /// Callers size posting windows against it so pipelining follows the
    /// QP's actual capability.
    pub fn max_send_wr(&self) -> u32 {
        self.max_send_wr
    }

    /// The CQ this QP's posts complete on.
    pub fn send_cq(&self) -> &RegisteredCq {
        &self.send_cq
    }

    /// The CQ incoming WRITE_WITH_IMM notifications complete on.
    pub fn recv_cq(&self) -> &RegisteredCq {
        &self.recv_cq
    }

    /// Keep the control connection open for as long as this QP lives.
    pub(crate) fn with_session(mut self, conn: TcpStream) -> Self {
        self._session = Some(conn);
        self
    }

    /// Get local endpoint for exchange over TCP control plane.
    pub fn endpoint(&self, ctx: &RdmaContext) -> QpEndpoint {
        // SAFETY: `self.qp` is alive for this RdmaQp's lifetime.
        let qpn = unsafe { (*self.qp).qp_num };
        QpEndpoint {
            qpn,
            lid: ctx.port_lid,
            gid: ctx.port_gid.raw,
            psn: DEFAULT_PSN,
            mtu: ctx.active_mtu(),
            read_depth: ctx.read_depth().responder,
        }
    }

    /// Post a batch of RDMA READs as a chained WR linked list (single doorbell).
    ///
    /// The last WR is signaled; caller should poll CQ for exactly one completion.
    /// Equivalent to `post_reads_with_signaling(reads, reads.len())` — the
    /// "drain once at end" pattern that's right for a request/response gather.
    pub fn post_reads(&self, reads: &[RdmaRead]) -> io::Result<()> {
        let stride = reads.len().max(1);
        self.post_reads_with_signaling(reads, stride)
    }

    /// Post a batch with caller-controlled signaling cadence.
    ///
    /// Every `signal_every_n`-th WR is signaled (0-indexed: WRs at positions
    /// `n-1, 2n-1, 3n-1, ...` and the final WR get `IBV_SEND_SIGNALED`). This
    /// lets a sustained-pipeline caller throttle posts: keep N inflight, drain
    /// every Nth completion to reclaim slots in the QP send queue. For one-shot
    /// "post then drain" use the simpler `post_reads`.
    ///
    /// `signal_every_n` must be ≥ 1; pass `reads.len()` to signal only the last.
    pub fn post_reads_with_signaling(
        &self,
        reads: &[RdmaRead],
        signal_every_n: usize,
    ) -> io::Result<()> {
        self.post_reads_tagged(reads, signal_every_n, 0)
    }

    /// [`Self::post_reads_with_signaling`] with WR `i` carrying
    /// `wr_id = base_wr_id + i`, so a caller can tell this batch's
    /// completions from any other's.
    ///
    /// On `Err` the chain may have been partly accepted, and accepted WRs
    /// that complete unsignaled leave no completion to wait for; call
    /// [`Self::stop`] before releasing any buffer the batch targets.
    pub fn post_reads_tagged(
        &self,
        reads: &[RdmaRead],
        signal_every_n: usize,
        base_wr_id: u64,
    ) -> io::Result<()> {
        self.post_chain(reads, signal_every_n, base_wr_id, |read, wr| {
            wr.opcode = IBV_WR_RDMA_READ;
            wr.wr = IbvSendWrUnion {
                rdma: IbvSendWrRdma {
                    remote_addr: read.remote_addr,
                    rkey: read.remote_rkey,
                },
            };
            IbvSge {
                addr: read.local_addr,
                length: read.length,
                lkey: read.local_lkey,
            }
        })
    }

    /// Carry out every READ in `reads`, any number of them, returning once all
    /// have completed.
    ///
    /// They stream through the send queue in chunks, a new one posted as an
    /// old one completes, so the NIC stays busy across the whole batch. While
    /// nothing completes, `idle` is called over and over with how long that has
    /// lasted: it spins or blocks as the caller likes, and an error from it
    /// ends the batch.
    ///
    /// On any error the QP is [stopped](Self::stop) first, so nothing in
    /// `reads` is still being written to, and every later call fails. The send
    /// CQ must serve this QP alone, with nothing else outstanding on it.
    pub fn read_all(
        &mut self,
        reads: &[RdmaRead],
        idle: impl FnMut(Duration) -> io::Result<()>,
    ) -> io::Result<()> {
        if self.stopped {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "the QP was stopped by an earlier failure; reconnect",
            ));
        }
        let result = self.stream_reads(reads, idle);
        if result.is_err() {
            self.stop(STOP_DEADLINE);
        }
        result
    }

    fn stream_reads(
        &self,
        reads: &[RdmaRead],
        mut idle: impl FnMut(Duration) -> io::Result<()>,
    ) -> io::Result<()> {
        let depth = self.max_send_wr as usize;
        let chunk = READ_CHUNK.min(depth);
        let mut unposted = reads.chunks(chunk);
        // Chunks in flight, each ending in its one signaled READ. RC completes
        // in order, so a completion covers the unsignaled ones before it.
        let mut in_flight = 0;
        let mut wcs = [IbvWc::default(); 16];
        let mut progress = Instant::now();
        loop {
            while in_flight < depth / chunk
                && let Some(next) = unposted.next()
            {
                self.post_reads(next)?;
                in_flight += 1;
            }
            if in_flight == 0 {
                return Ok(());
            }
            let n = self.send_cq.poll(&mut wcs)?;
            if let Some(wc) = wcs[..n].iter().find(|wc| wc.status != IBV_WC_SUCCESS) {
                return Err(io::Error::other(format!(
                    "RDMA READ failed: status={}, vendor_err={}",
                    wc.status, wc.vendor_err
                )));
            }
            if n > 0 {
                in_flight -= n;
                progress = Instant::now();
                continue;
            }
            let quiet = progress.elapsed();
            if quiet >= READ_STALL {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    format!("no RDMA READ completed for {READ_STALL:?}"),
                ));
            }
            idle(quiet)?;
        }
    }

    /// Whether [`Self::stop`] has run, by hand or after a failed
    /// [`Self::read_all`].
    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Build one chain from `items` and hand it to the provider. See
    /// [`SendChain::build`] for what `fill` owes it.
    fn post_chain<T>(
        &self,
        items: &[T],
        signal_every: usize,
        base_wr_id: u64,
        fill: impl Fn(&T, &mut IbvSendWr) -> IbvSge,
    ) -> io::Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        if signal_every == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a signaling stride must be >= 1",
            ));
        }
        // A chain longer than the QP's send-queue depth would overflow inside
        // `ibv_post_send` (ENOMEM) or, worse, be partially accepted. Reject up
        // front so the failure is observable here.
        if items.len() > self.max_send_wr as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "{} work requests exceed QP max_send_wr {}",
                    items.len(),
                    self.max_send_wr
                ),
            ));
        }

        let mut chain = self.chain.lock().unwrap_or_else(|e| e.into_inner());
        let wrs = chain.build(items, signal_every, base_wr_id, fill);
        let mut bad: *mut IbvSendWr = ptr::null_mut();
        // SAFETY: `self.qp` is alive; `wrs` is a non-empty linked chain whose
        // SGEs live in `chain`, locked across the call.
        let ret = unsafe { ibv_post_send(self.qp, wrs.as_mut_ptr(), &mut bad) };
        if ret != 0 {
            // `bad` is the first WR the provider did not take; every one
            // before it is in flight.
            let accepted = wrs.iter().position(|wr| ptr::eq(wr, bad)).unwrap_or(0);
            return Err(post_error("send", ret, accepted, wrs.len()));
        }
        Ok(())
    }

    /// Post a batch of RDMA WRITEs as a chained WR linked list (single
    /// doorbell). The last WR is signaled; caller drains one completion.
    ///
    /// Writes with `imm: Some(_)` additionally deliver the 32-bit
    /// immediate to the receiver, consuming one of its posted recv WRs
    /// and generating a `IBV_WC_RECV_RDMA_WITH_IMM` completion there —
    /// push-mode publication where the consumer learns of the payload
    /// from its CQ instead of polling memory.
    ///
    /// `Err` leaves the same obligation as [`Self::post_reads_tagged`].
    ///
    /// TODO(deferred): no product caller yet — exercised only by
    /// `tests/softroce_e2e.rs`. The gather path is pull-mode (RDMA READ);
    /// this is the push-mode half, which needs a server that publishes
    /// updates to subscribed trainers. Wire it with that design.
    pub fn post_writes(&self, writes: &[RdmaWrite]) -> io::Result<()> {
        self.post_chain(writes, writes.len(), 0, |write, wr| {
            match write.imm {
                Some(imm) => {
                    wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
                    wr.imm_data = imm;
                }
                None => wr.opcode = IBV_WR_RDMA_WRITE,
            }
            wr.wr = IbvSendWrUnion {
                rdma: IbvSendWrRdma {
                    remote_addr: write.remote_addr,
                    rkey: write.remote_rkey,
                },
            };
            IbvSge {
                addr: write.local_addr,
                length: write.length,
                lkey: write.local_lkey,
            }
        })
    }

    /// One-sided FETCH_AND_ADD: atomically add `add` to the 8 bytes at
    /// `remote.0` and deposit the *original* value into the 8 bytes at
    /// `local.0`. Signaled; caller drains one `IBV_WC_FETCH_ADD`
    /// completion.
    ///
    /// The canonical use is remote cursor reservation — FETCH_ADD on a
    /// ring tail hands this side an exclusive slot index with zero
    /// responder CPU. Both addresses must be 8-byte aligned; the target
    /// MR must grant `IBV_ACCESS_REMOTE_ATOMIC` and the responder QP must
    /// be connected with it. Check the device's
    /// [`super::context::RdmaContext::device_atomic_caps`] before relying
    /// on this path.
    ///
    /// TODO(deferred): no product caller yet — exercised only by
    /// `tests/softroce_e2e.rs`. The consumer this is for is a
    /// feature-server *write* path (remote ring-tail reservation), which
    /// does not exist in this tree; the gather path is read-only. Wire it
    /// when that path is designed rather than inventing a caller for it.
    pub fn post_fetch_add(
        &self,
        wr_id: u64,
        local: (u64, u32),
        remote: (u64, u32),
        add: u64,
    ) -> io::Result<()> {
        self.post_atomic(wr_id, local, remote, IBV_WR_ATOMIC_FETCH_AND_ADD, add, 0)
    }

    /// One-sided CMP_AND_SWP: if the 8 bytes at `remote.0` equal
    /// `expect`, replace them with `swap`; either way deposit the
    /// original value into `local.0` — equality with `expect` is the
    /// success test. Signaled; caller drains one `IBV_WC_COMP_SWAP`
    /// completion.
    ///
    /// The canonical use is a one-sided seqlock write claim: CAS the
    /// slot's `head_version` from even `v` to odd `v + 1`; the original
    /// value shows whether the claim won. On an `IBV_ATOMIC_HCA` device that
    /// excludes other claimants through the same HCA but not a CPU writer.
    /// Alignment and access requirements match [`Self::post_fetch_add`].
    ///
    /// TODO(deferred): no product caller yet — see the note on
    /// [`Self::post_fetch_add`]; both wait on the same feature-server
    /// write path.
    pub fn post_compare_swap(
        &self,
        wr_id: u64,
        local: (u64, u32),
        remote: (u64, u32),
        expect: u64,
        swap: u64,
    ) -> io::Result<()> {
        self.post_atomic(
            wr_id,
            local,
            remote,
            IBV_WR_ATOMIC_CMP_AND_SWP,
            expect,
            swap,
        )
    }

    fn post_atomic(
        &self,
        wr_id: u64,
        (local_addr, local_lkey): (u64, u32),
        (remote_addr, remote_rkey): (u64, u32),
        opcode: u32,
        compare_add: u64,
        swap: u64,
    ) -> io::Result<()> {
        if local_addr % 8 != 0 || remote_addr % 8 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "atomic addresses must be 8-byte aligned",
            ));
        }
        self.post_chain(&[()], 1, wr_id, |(), wr| {
            wr.opcode = opcode;
            wr.wr = IbvSendWrUnion {
                atomic: IbvSendWrAtomic {
                    remote_addr,
                    compare_add,
                    swap,
                    rkey: remote_rkey,
                },
            };
            IbvSge {
                addr: local_addr,
                length: 8,
                lkey: local_lkey,
            }
        })
    }

    /// Post `count` zero-length recv WRs whose only job is to absorb
    /// incoming WRITE_WITH_IMM notifications; WR `i` gets
    /// `wr_id = base_wr_id + i`.
    ///
    /// Each arriving immediate consumes one sentinel and surfaces as an
    /// `IBV_WC_RECV_RDMA_WITH_IMM` completion carrying the sender's 32
    /// bits in `imm_data`. The receive queue must be sized for the
    /// outstanding window — `DEFAULT_QP_CAP.max_recv_wr` is 1, so
    /// imm-notified consumers create their QP with a deeper receive
    /// queue.
    ///
    /// TODO(deferred): no product caller yet — the receive half of the
    /// push-mode path gated on [`Self::post_writes`]. Wire both together.
    pub fn post_recv_sentinels(&self, base_wr_id: u64, count: u32) -> io::Result<()> {
        post_sentinels(base_wr_id, count, |head, bad| {
            // SAFETY: `self.qp` is alive; `head` is a linked chain of zero-SGE
            // WRs, which reference no memory the HCA could write.
            unsafe { ibv_post_recv(self.qp, head, bad) }
        })
    }

    /// Stop the QP and wait until no work request posted on it can still
    /// touch memory.
    ///
    /// Moves the QP to the error state, which flushes every outstanding WR
    /// — signaled or not — with a completion, then posts one signaled
    /// zero-length marker (`wr_id` [`STOP_WR_ID`]) behind them into the
    /// slot reserved at creation. An RC send queue completes in order, so
    /// the marker's completion proves every earlier WR has finished or been
    /// flushed. Everything else on the send CQ is consumed on the way,
    /// including the completions of any other QP sharing it. The QP is
    /// unusable afterwards.
    ///
    /// Aborts the process if the marker never completes within `timeout`:
    /// returning would let the caller release buffers the NIC may still
    /// write into.
    pub fn stop(&mut self, timeout: Duration) {
        self.stopped = true;
        // SAFETY: zeroed init of a POD ibverbs struct is sound.
        let mut attr: IbvQpAttr = unsafe { std::mem::zeroed() };
        attr.qp_state = IBV_QPS_ERR;
        // SAFETY: `self.qp` is alive; `attr` is valid for the STATE mask.
        let ret = unsafe { ibv_modify_qp(self.qp, &mut attr, IBV_QP_STATE) };
        if ret != 0 {
            tracing::warn!(ret, "QP → ERR failed; waiting on the marker anyway");
        }

        let deadline = Instant::now() + timeout;
        let mut posted = false;
        let mut wcs = [IbvWc::default(); 32];
        loop {
            if !posted {
                posted = self.post_marker().is_ok();
            }
            if posted {
                match self.send_cq.poll(&mut wcs) {
                    Ok(n) if wcs[..n].iter().any(|wc| wc.wr_id == STOP_WR_ID) => return,
                    Ok(_) => {}
                    Err(e) => tracing::warn!(error = %e, "poll while stopping a QP"),
                }
            } else {
                // The marker slot is taken only while flushes are still
                // being reaped; drain and retry.
                let _ = self.send_cq.poll(&mut wcs);
            }
            if Instant::now() >= deadline {
                tracing::error!(
                    ?timeout,
                    posted,
                    "RDMA QP did not stop; aborting so the NIC cannot write into \
                     memory the caller is about to release"
                );
                std::process::abort();
            }
            std::hint::spin_loop();
        }
    }

    fn post_marker(&self) -> io::Result<()> {
        // SAFETY: zeroed init of a POD ibverbs struct is sound.
        let mut wr: IbvSendWr = unsafe { std::mem::zeroed() };
        wr.wr_id = STOP_WR_ID;
        wr.opcode = IBV_WR_RDMA_READ;
        wr.send_flags = IBV_SEND_SIGNALED;
        let mut bad_wr: *mut IbvSendWr = ptr::null_mut();
        // SAFETY: `self.qp` is alive; the zero-SGE WR references no memory.
        let ret = unsafe { ibv_post_send(self.qp, &mut wr, &mut bad_wr) };
        if ret != 0 {
            return Err(io::Error::other(format!("marker post failed: {ret}")));
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // QP state transitions
    // -----------------------------------------------------------------------

    /// RESET → INIT
    fn to_init(&self, qp_access_flags: u32) -> io::Result<()> {
        // SAFETY: zeroed init of a POD ibverbs struct is sound.
        let mut attr: IbvQpAttr = unsafe { std::mem::zeroed() };
        attr.qp_state = IBV_QPS_INIT;
        attr.pkey_index = 0;
        attr.port_num = 1;
        attr.qp_access_flags = qp_access_flags;

        let mask = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
        // SAFETY: `self.qp` is alive; `attr` is a valid in-param.
        let ret = unsafe { ibv_modify_qp(self.qp, &mut attr, mask) };
        if ret != 0 {
            return Err(io::Error::other(format!("QP RESET→INIT failed: {ret}")));
        }
        Ok(())
    }

    /// INIT → RTR (Ready to Receive)
    fn to_rtr(&self, ctx: &RdmaContext, remote: &QpEndpoint) -> io::Result<()> {
        // SAFETY: zeroed init of a POD ibverbs struct is sound.
        let mut attr: IbvQpAttr = unsafe { std::mem::zeroed() };
        attr.qp_state = IBV_QPS_RTR;
        // A path MTU above either port's makes packets the link drops.
        attr.path_mtu = negotiate_path_mtu(ctx.active_mtu(), remote.mtu);
        attr.dest_qp_num = remote.qpn;
        attr.rq_psn = remote.psn;
        attr.max_dest_rd_atomic = ctx.read_depth().responder;
        attr.min_rnr_timer = 12;

        // Address handle. The port's link layer decides how a peer is
        // reached, so the endpoint is checked against it before use —
        // a LID of 0 on InfiniBand, or an all-zero GID on RoCE, is an
        // unreachable address that would otherwise fail as an opaque
        // ibv_modify_qp error at RTR.
        validate_endpoint(ctx.link_layer, &ctx.port_gid.raw, remote)?;
        attr.ah_attr.port_num = 1;
        attr.ah_attr.dlid = remote.lid;
        attr.ah_attr.sl = 0;

        // GRH always on RoCE; on InfiniBand only to leave the subnet.
        if ctx.link_layer.needs_grh(&ctx.port_gid.raw, &remote.gid) {
            attr.ah_attr.is_global = 1;
            attr.ah_attr.grh.dgid = IbvGid { raw: remote.gid };
            // sgid_index must point at the local GID we advertise — using
            // index 0 unconditionally would mismatch when the routable GID
            // lives at a different index (e.g. RoCEv2 IPv4-mapped at 1).
            attr.ah_attr.grh.sgid_index = ctx.gid_index;
            attr.ah_attr.grh.hop_limit = 64;
            attr.ah_attr.grh.traffic_class = 0;
        }

        let mask = IBV_QP_STATE
            | IBV_QP_AV
            | IBV_QP_PATH_MTU
            | IBV_QP_DEST_QPN
            | IBV_QP_RQ_PSN
            | IBV_QP_MAX_DEST_RD_ATOMIC
            | IBV_QP_MIN_RNR_TIMER;
        // SAFETY: `self.qp` is alive; `attr` is a valid in-param.
        let ret = unsafe { ibv_modify_qp(self.qp, &mut attr, mask) };
        if ret != 0 {
            return Err(io::Error::other(format!("QP INIT→RTR failed: {ret}")));
        }
        Ok(())
    }

    /// RTR → RTS (Ready to Send)
    fn to_rts(&self, ctx: &RdmaContext, remote: &QpEndpoint) -> io::Result<()> {
        // SAFETY: zeroed init of a POD ibverbs struct is sound.
        let mut attr: IbvQpAttr = unsafe { std::mem::zeroed() };
        attr.qp_state = IBV_QPS_RTS;
        attr.sq_psn = DEFAULT_PSN;
        attr.timeout = 14;
        attr.retry_cnt = 7;
        attr.rnr_retry = 7;
        // More in flight than the peer serves fails the QP on the first burst.
        attr.max_rd_atomic = ctx.read_depth().initiator.min(remote.read_depth);

        let mask = IBV_QP_STATE
            | IBV_QP_SQ_PSN
            | IBV_QP_TIMEOUT
            | IBV_QP_RETRY_CNT
            | IBV_QP_RNR_RETRY
            | IBV_QP_MAX_QP_RD_ATOMIC;
        // SAFETY: `self.qp` is alive; `attr` is a valid in-param.
        let ret = unsafe { ibv_modify_qp(self.qp, &mut attr, mask) };
        if ret != 0 {
            return Err(io::Error::other(format!("QP RTR→RTS failed: {ret}")));
        }
        Ok(())
    }
}

impl Drop for RdmaQp {
    fn drop(&mut self) {
        // SAFETY: `self.qp` was returned by `ibv_create_qp` and is live until now.
        unsafe { ibv_destroy_qp(self.qp) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn endpoint(lid: u16, gid: [u8; 16]) -> QpEndpoint {
        QpEndpoint {
            qpn: 7,
            lid,
            gid,
            psn: 0,
            mtu: IBV_MTU_4096,
            read_depth: 16,
        }
    }

    /// A 1500-byte RoCE port reports 1024; connecting at 4096 would make
    /// every READ response above ~1 KB undeliverable.
    #[test]
    fn path_mtu_is_the_smaller_port_mtu() {
        assert_eq!(negotiate_path_mtu(IBV_MTU_4096, IBV_MTU_1024), IBV_MTU_1024);
        assert_eq!(negotiate_path_mtu(IBV_MTU_1024, IBV_MTU_4096), IBV_MTU_1024);
        assert_eq!(negotiate_path_mtu(IBV_MTU_4096, IBV_MTU_4096), IBV_MTU_4096);
        // A peer that sent garbage defers to the local port.
        assert_eq!(negotiate_path_mtu(IBV_MTU_1024, 0), IBV_MTU_1024);
        assert_eq!(negotiate_path_mtu(IBV_MTU_4096, 99), IBV_MTU_4096);
        // A local port reporting nothing usable falls back to 1024.
        assert_eq!(negotiate_path_mtu(0, 0), IBV_MTU_1024);
    }

    /// A QP in error flushes every outstanding WR, so its CQ must hold one
    /// completion per WR plus the stop marker.
    #[test]
    fn cq_depth_covers_every_flushable_wr_and_the_marker() {
        assert_eq!(required_cq_depth(&DEFAULT_QP_CAP), 4096 + 1 + 1);
        assert_eq!(required_cq_depth(&RESPONDER_QP_CAP), 3);
        let huge = IbvQpCap {
            max_send_wr: u32::MAX,
            max_recv_wr: u32::MAX,
            ..DEFAULT_QP_CAP
        };
        assert_eq!(required_cq_depth(&huge), i32::MAX);
    }

    /// A GID whose top 8 bytes are the subnet prefix, as InfiniBand
    /// assigns them.
    fn ib_gid(subnet: u8, guid: u8) -> [u8; 16] {
        let mut g = [0u8; 16];
        g[0] = 0xfe;
        g[1] = 0x80;
        g[7] = subnet;
        g[15] = guid;
        g
    }

    /// The case the old `gid != 0` inference got wrong: an InfiniBand port
    /// has a real GID, so inferring the fabric from it forces a GRH onto
    /// every packet of a link that should route on its LID.
    #[test]
    fn infiniband_peers_on_one_subnet_route_without_a_grh() {
        let local = ib_gid(1, 0xAA);
        let remote = ib_gid(1, 0xBB);
        assert!(remote.iter().any(|&b| b != 0), "an IB GID is not zero");
        assert!(
            !LinkLayer::InfiniBand.needs_grh(&local, &remote),
            "same-subnet IB must route on the LID alone"
        );
    }

    /// Crossing subnets is the one time InfiniBand does need the header.
    #[test]
    fn infiniband_across_subnets_needs_a_grh() {
        assert!(LinkLayer::InfiniBand.needs_grh(&ib_gid(1, 0xAA), &ib_gid(2, 0xBB)));
        // Two unknown prefixes are not a shared one.
        assert!(LinkLayer::InfiniBand.needs_grh(&[0; 16], &[0; 16]));
    }

    /// RoCE has no LIDs, so the header is not optional.
    #[test]
    fn roce_always_needs_a_grh() {
        let g = ib_gid(1, 0xAA);
        assert!(LinkLayer::Ethernet.needs_grh(&g, &g));
        assert!(LinkLayer::Ethernet.needs_grh(&[0u8; 16], &[0u8; 16]));
    }

    /// Only value 1 is InfiniBand; UNSPECIFIED (0), reported by some
    /// drivers and by EFA, is GID-routed and must land on Ethernet.
    #[test]
    fn unspecified_link_layer_is_treated_as_ethernet() {
        assert_eq!(LinkLayer::from_port_attr(1), LinkLayer::InfiniBand);
        assert_eq!(LinkLayer::from_port_attr(2), LinkLayer::Ethernet);
        assert_eq!(LinkLayer::from_port_attr(0), LinkLayer::Ethernet);
        assert_eq!(LinkLayer::from_port_attr(99), LinkLayer::Ethernet);
    }

    /// Each fabric leaves the field it does not route on at zero, so the
    /// check has to look at the one in use — and say which fabric it is,
    /// rather than surfacing an opaque RTR transition failure.
    #[test]
    fn endpoints_are_rejected_against_the_local_fabric() {
        let (local, gid) = (ib_gid(1, 0xAA), ib_gid(1, 0xBB));
        let check = |link, local: [u8; 16], peer| validate_endpoint(link, &local, &peer);
        let (ib, eth) = (LinkLayer::InfiniBand, LinkLayer::Ethernet);

        // IB routes on the LID.
        assert!(check(ib, local, endpoint(0, gid)).is_err());
        assert!(check(ib, local, endpoint(5, gid)).is_ok());
        // A RoCE peer has no LID, and that is not an error there.
        assert!(check(eth, local, endpoint(0, gid)).is_ok());

        // RoCE routes on the GID.
        assert!(check(eth, local, endpoint(0, [0u8; 16])).is_err());
        // Without a GID there is no telling whether the peers share a subnet.
        for (local, remote) in [(local, [0; 16]), ([0; 16], gid), ([0; 16], [0; 16])] {
            let err = check(ib, local, endpoint(5, remote)).unwrap_err();
            assert!(err.to_string().contains("GID index 0"), "{err}");
        }
    }

    /// The chain `ibv_post_send` walks: links, SGE pointers, ids, signaling.
    #[test]
    fn send_chain_links_every_wr_to_its_own_sge() {
        let mut chain = SendChain::default();
        let items: Vec<u64> = (0..10).collect();
        let mut check = |signal_every: usize, signaled: &[usize]| {
            let wrs = chain.build(&items, signal_every, 0x700, |&i, wr| {
                wr.opcode = IBV_WR_RDMA_READ;
                IbvSge {
                    addr: 0x1000 + i * 4096,
                    length: 3088,
                    lkey: 42,
                }
            });
            let mut at: *const IbvSendWr = wrs.as_ptr();
            for (i, wr) in wrs.iter().enumerate() {
                assert!(ptr::eq(at, wr), "WR {i} is not where the chain leads");
                assert_eq!(wr.wr_id, 0x700 + i as u64);
                assert_eq!(wr.num_sge, 1);
                // SAFETY: `build` pointed it at a live SGE owned by `chain`.
                let sge = unsafe { *wr.sg_list };
                assert_eq!(sge.addr, 0x1000 + i as u64 * 4096);
                let want = if signaled.contains(&i) {
                    IBV_SEND_SIGNALED
                } else {
                    0
                };
                assert_eq!(wr.send_flags, want, "stride {signal_every}, WR {i}");
                at = wr.next;
            }
            assert!(at.is_null(), "the last WR must end the chain");
        };
        check(items.len(), &[9]);
        check(4, &[3, 7, 9]);
        check(5, &[4, 9]);
        check(1, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    }

    #[test]
    fn refused_receives_report_what_was_accepted() {
        let refuse_at = |k: usize| {
            post_sentinels(7, 5, |head, bad| {
                let mut wr = head;
                for i in 0..k {
                    // SAFETY: the chain has 5 live WRs and `k < 5`.
                    let live = unsafe { &*wr };
                    assert_eq!(live.wr_id, 7 + i as u64);
                    wr = live.next;
                }
                *bad = wr;
                libc::ENOMEM
            })
            .unwrap_err()
            .to_string()
        };
        assert!(refuse_at(3).contains("3 of 5"), "{}", refuse_at(3));
        assert!(refuse_at(0).contains("0 of 5"));
        // Nothing to post never reaches the provider.
        post_sentinels(0, 0, |_, _| unreachable!()).unwrap();
    }
}
