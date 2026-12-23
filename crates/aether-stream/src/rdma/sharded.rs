//! Sharded multi-threaded RDMA gather pool.
//!
//! One `RdmaQp` and the thread draining it are sequential.
//! At >1 GB/s sustained — or for clients that issue many independent gather
//! batches concurrently — the single-thread post + CQ-poll loop is the
//! bottleneck. This module provides a fixed pool of N (QP, CQ, worker thread)
//! shards. Each worker spins on its OWN CQ, so:
//!
//! - No two threads contend on a single CQ ring.
//! - One slow `gather()` call never head-of-line-blocks others.
//! - Pin worker threads to distinct cores via the `core_id` argument so the
//!   poll loops live in their own L1.
//!
//! GPU integration lives in `gpu/buffer.rs` + `client.rs`; this module is the
//! pure-RDMA half so it's testable on SoftRoCE without CUDA. It moves bytes and
//! judges nothing: a caller reading a live feature table must put each row
//! through [`super::layout::SlotGeometry::classify`].
//!
//! A shard whose QP fails (an error completion, a post failure, or a stall;
//! see [`RdmaQp::read_all`]) is stopped — every WR it was given has finished
//! or been flushed before its caller sees the error — and marked dead; the
//! pool stops routing to it. An RC QP in the error state cannot rejoin
//! without a fresh endpoint exchange with the peer.
//!
//! ## MR cross-thread usage
//!
//! `RegisteredMr` is `Send` — allocate + `reg_mr` on any thread, ship to any
//! other thread, post from any thread. Correctness depends on the FFI
//! layouts in `ffi.rs` matching the kernel ABI exactly (an undersized
//! `IbvSendWr` makes `ibv_post_send` read trailing stack/heap bytes and
//! manifests as `IBV_WC_LOC_PROT_ERR` on completions). The regression guards
//! are `tests/mr_xthread_repro.rs` (four alloc/post thread-layout variants)
//! and `tests/mr_xthread_sharded_repro.rs` (16 caller threads × 4 shards ×
//! 1k iters × 8 reads with MRs pre-registered on the main thread).

use super::context::RdmaContext;
use super::event::CompletionChannel;
use super::ffi::IbvQpCap;
use super::qp::{QpEndpoint, RdmaQp, RdmaRead, UnconnectedQp, required_cq_depth};
use crossbeam_channel::{Sender, bounded};
use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

/// Configuration for a `ShardedQpPool`.
///
/// Each shard's CQ is sized from `qp_cap` ([`required_cq_depth`]) — a CQ
/// too shallow for the QP's worst-case flush would drop the completion a
/// drain waits on.
pub struct ShardedConfig {
    /// Number of shards (= QPs = worker threads).
    pub num_shards: usize,
    /// QP capabilities. Use `super::qp::DEFAULT_QP_CAP` for the typical
    /// gather workload; for sustained pipelining bump `max_send_wr` higher.
    /// A gather larger than `max_send_wr` streams through it.
    pub qp_cap: IbvQpCap,
    /// Optional core IDs to pin each worker to. Length must equal
    /// `num_shards`, or be empty (no pinning). Cross-NUMA pinning hurts.
    pub worker_cores: Vec<usize>,

    /// Spin for this long waiting for a completion before blocking on the
    /// shard's completion channel. `None` spins indefinitely.
    ///
    /// Busy-polling wins on latency and is right when batches arrive
    /// back-to-back, but N shards spinning through an idle period burn N
    /// cores for nothing — which matters when the sampler and the trainer
    /// want those cores. A budget gets both: the common case still
    /// completes inside the spin, and a genuinely idle shard sleeps until
    /// the NIC wakes it.
    pub spin_before_block: Option<Duration>,
}

impl Default for ShardedConfig {
    /// One shard, default QP caps, no pinning, and a 200µs spin before
    /// blocking — long enough to absorb a local-fabric round trip inline,
    /// short enough that an idle shard yields its core promptly.
    fn default() -> Self {
        Self {
            num_shards: 1,
            qp_cap: super::qp::DEFAULT_QP_CAP,
            worker_cores: Vec::new(),
            spin_before_block: Some(Duration::from_micros(200)),
        }
    }
}

/// One unit of gather work — a batch of RDMA READs + a one-shot reply
/// channel for the result.
struct GatherJob {
    reads: Vec<RdmaRead>,
    reply: Sender<io::Result<()>>,
}

/// Sentinel: tells the worker thread to exit cleanly when the pool drops.
enum WorkerMsg {
    Job(GatherJob),
    Shutdown,
}

/// Handle to one shard's worker.
struct ShardHandle {
    work_tx: Sender<WorkerMsg>,
    join: Option<thread::JoinHandle<()>>,
    dead: Arc<AtomicBool>,
}

/// N QPs with no peers yet. [`Self::endpoints`] goes to the peer through the
/// control plane; [`Self::connect_all`] takes the matching remote endpoints
/// and starts the workers.
#[must_use]
pub struct UnconnectedPool {
    shards: Vec<(UnconnectedQp, CompletionChannel)>,
    worker_cores: Vec<usize>,
    spin_before_block: Option<Duration>,
    nic_node: Option<u32>,
}

impl UnconnectedPool {
    /// Local endpoints for the control-plane exchange. Pass each one to the
    /// peer; the peer creates its own QPs and sends back their endpoints.
    pub fn endpoints(&self, ctx: &RdmaContext) -> Vec<QpEndpoint> {
        self.shards.iter().map(|(qp, _)| qp.endpoint(ctx)).collect()
    }

    /// Connect each local QP to its corresponding remote endpoint by index and
    /// start its worker, pinned if `worker_cores` was given.
    /// Slice length must equal `num_shards`.
    pub fn connect_all(
        self,
        ctx: &RdmaContext,
        remote_endpoints: &[QpEndpoint],
    ) -> io::Result<ShardedQpPool> {
        if remote_endpoints.len() != self.shards.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "remote_endpoints len {} != num_shards {}",
                    remote_endpoints.len(),
                    self.shards.len()
                ),
            ));
        }
        // Built in place so a failure part-way drops through `Drop`, which
        // shuts down and joins every worker already spawned.
        let mut pool = ShardedQpPool {
            handles: Vec::with_capacity(self.shards.len()),
            next_shard: AtomicUsize::new(0),
        };
        let nic_node = self.nic_node;
        for (shard_idx, ((qp, channel), remote)) in
            self.shards.into_iter().zip(remote_endpoints).enumerate()
        {
            // Bounded channel keeps backpressure visible to the caller —
            // an overloaded shard slows submitters before queue grows.
            let (work_tx, work_rx) = bounded::<WorkerMsg>(64);
            let dead = Arc::new(AtomicBool::new(false));
            let shard = Shard {
                qp: qp.connect(ctx, remote)?,
                channel,
                spin_budget: self.spin_before_block,
                dead: Arc::clone(&dead),
            };
            let core_id = self.worker_cores.get(shard_idx).copied();

            let join = thread::Builder::new()
                .name(format!("aether-shard-{shard_idx}"))
                .spawn(move || {
                    if let Some(id) = core_id {
                        let _ = core_affinity::set_for_current(core_affinity::CoreId { id });
                    }
                    if let Some(node) = nic_node {
                        let _ = aether_mem::numa::prefer_current_thread(node);
                    }
                    shard.run(work_rx);
                })
                .map_err(|e| io::Error::other(format!("spawn shard: {e}")))?;

            pool.handles.push(ShardHandle {
                work_tx,
                join: Some(join),
                dead,
            });
        }
        Ok(pool)
    }
}

/// Pool of N connected (QP, CQ, worker thread) shards; `gather(reads)`
/// round-robins across the live ones.
///
/// Each worker owns its QP, which holds its CQ, channel, and device, so they
/// are torn down as the worker exits.
pub struct ShardedQpPool {
    /// Worker handles. `Option` join handles so `Drop` can take and join.
    handles: Vec<ShardHandle>,
    /// Round-robin selector for `gather()`.
    next_shard: AtomicUsize,
}

impl ShardedQpPool {
    /// Create N QPs, each on its own CQ and completion channel.
    pub fn create(ctx: &RdmaContext, cfg: ShardedConfig) -> io::Result<UnconnectedPool> {
        if cfg.num_shards == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "num_shards must be > 0",
            ));
        }
        if !cfg.worker_cores.is_empty() && cfg.worker_cores.len() != cfg.num_shards {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "worker_cores must be empty or have length == num_shards",
            ));
        }
        let cq_depth = required_cq_depth(&cfg.qp_cap);
        let shards = (0..cfg.num_shards)
            .map(|_| {
                // Every shard gets its own completion channel, so a blocking
                // wait wakes only the shard whose completion arrived.
                let channel = CompletionChannel::create(ctx)?;
                let cq = channel.create_cq(ctx, cq_depth)?;
                let qp = RdmaQp::create_with_cqs(ctx, &cfg.qp_cap, &cq, &cq)?;
                Ok((qp, channel))
            })
            .collect::<io::Result<_>>()?;
        Ok(UnconnectedPool {
            shards,
            worker_cores: cfg.worker_cores,
            spin_before_block: cfg.spin_before_block,
            // Workers prefer the NIC's NUMA node for their allocations so
            // per-shard scratch lands where the device DMAs. Preference, not
            // bind: an overfull node spills instead of failing.
            nic_node: ctx.device_numa_node().and_then(|n| u32::try_from(n).ok()),
        })
    }

    /// Submit a gather batch to the next live shard, round-robin, and block
    /// on the reply. Errors when every shard is dead.
    pub fn gather(&self, reads: Vec<RdmaRead>) -> io::Result<()> {
        let n = self.handles.len();
        let start = self.next_shard.fetch_add(1, Ordering::Relaxed);
        let live = (0..n)
            .map(|k| (start + k) % n)
            .find(|&i| !self.handles[i].dead.load(Ordering::Acquire))
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::BrokenPipe, "every shard's QP has failed")
            })?;
        self.gather_on_shard(live, reads)
    }

    /// Submit to a specific shard — useful when the caller already knows
    /// which shard's MR / staging buffer this batch should land in.
    pub fn gather_on_shard(&self, shard: usize, reads: Vec<RdmaRead>) -> io::Result<()> {
        let handle = self.handles.get(shard).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("shard {shard} out of range ({})", self.handles.len()),
            )
        })?;
        let (tx, rx) = bounded::<io::Result<()>>(1);
        handle
            .work_tx
            .send(WorkerMsg::Job(GatherJob { reads, reply: tx }))
            .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "shard worker died"))?;
        rx.recv()
            .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "shard worker dropped reply"))?
    }

    /// Number of shards in this pool.
    pub fn num_shards(&self) -> usize {
        self.handles.len()
    }

    /// Shards still accepting work.
    pub fn live_shards(&self) -> usize {
        self.handles
            .iter()
            .filter(|h| !h.dead.load(Ordering::Acquire))
            .count()
    }
}

impl Drop for ShardedQpPool {
    fn drop(&mut self) {
        // Tell every worker to exit its loop, then join: each releases its QP,
        // CQ, and channel on the way out.
        for handle in &self.handles {
            let _ = handle.work_tx.send(WorkerMsg::Shutdown);
        }
        for handle in &mut self.handles {
            if let Some(join) = handle.join.take() {
                let _ = join.join();
            }
        }
    }
}

/// One shard's worker state.
struct Shard {
    qp: RdmaQp,
    channel: CompletionChannel,
    spin_budget: Option<Duration>,
    dead: Arc<AtomicBool>,
}

impl Shard {
    fn run(mut self, rx: crossbeam_channel::Receiver<WorkerMsg>) {
        while let Ok(msg) = rx.recv() {
            let job = match msg {
                WorkerMsg::Shutdown => return,
                WorkerMsg::Job(j) => j,
            };
            let result = self.gather(&job.reads);
            // Before the reply, so a caller that sees the error routes its
            // next gather elsewhere.
            if self.qp.is_stopped() {
                self.dead.store(true, Ordering::Release);
            }
            let _ = job.reply.send(result);
        }
    }

    /// Carry out `reads`, spinning between completions until `spin_budget` is
    /// spent and then blocking on the completion channel, so an idle shard
    /// stops consuming its core. `spin_budget: None` keeps a pure busy-poll.
    /// On an error the QP has been stopped: the caller's buffers are no longer
    /// targeted.
    fn gather(&mut self, reads: &[RdmaRead]) -> io::Result<()> {
        let Self {
            qp,
            channel,
            spin_budget,
            ..
        } = self;
        let cq = qp.send_cq().clone();
        let mut armed = false;
        qp.read_all(reads, |quiet| {
            match spin_budget {
                None => std::hint::spin_loop(),
                Some(budget) if quiet < *budget && !armed => std::hint::spin_loop(),
                Some(_) if !armed => {
                    // Arming covers only completions that arrive from here on;
                    // the poll between this and the wait finds any that landed
                    // before it.
                    channel.arm(&cq, false)?;
                    armed = true;
                }
                Some(_) => {
                    // A timeout is not an error: poll again either way. The NIC
                    // may have raced the block, and a spurious wakeup or a quiet
                    // period both just mean "look again".
                    channel.wait(Some(Duration::from_millis(100)))?;
                    armed = false;
                }
            }
            Ok(())
        })
    }
}
