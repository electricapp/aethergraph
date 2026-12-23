//! Generic edge ingestion for DynamicGraph.
//!
//! Drivers that read `(src, dst)` pairs from any source and insert them into
//! a [`DynamicGraph`]. No Kafka dependency, no protobuf: the caller provides
//! the deserialization logic, this module the batching, metrics, commits and
//! writer loop.
//!
//! ```
//! use aether_graph::{DynamicGraph, ingest};
//!
//! let graph = DynamicGraph::new(1_000, 1 << 20);
//! let mut source = vec![(0, 1), (0, 2)].into_iter();
//! let stats = ingest::run(&graph, || source.next()).unwrap();
//! assert_eq!(stats.inserted(), 2);
//! ```
//!
//! # Commits
//!
//! Every driver commits (WAL sync when attached, epoch advance) each
//! [`COMMIT_INTERVAL_EDGES`] edges, once an edge has waited
//! [`COMMIT_MAX_LATENCY`], and at the end. Those that can tell their source
//! has gone idle also commit then.
//!
//! # Errors
//!
//! An out-of-range edge is counted in [`IngestStats::errors`] and dropped.
//! Anything that stops ingest — the graph's arena full even after a commit,
//! a WAL failure, the writer slot lost — ends the driver with an
//! [`IngestError`].

use crate::graph::DynamicGraph;
use crate::writer::{CommitError, InsertError, Writer, WriterError};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, channel, sync_channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Number of edges a single writer guard absorbs before every ingest
/// loop commits it. Bounds both the window of inserts a crash can lose and
/// how stale epoch-pinned readers can get during a long ingest session.
pub const COMMIT_INTERVAL_EDGES: usize = 65_536;

/// Longest an ingested edge waits for its commit while the source keeps
/// delivering. Past it, the next edge (or batch boundary) commits; a
/// source that goes idle commits at once. Bounds staleness and the crash
/// window for slow sources that never reach [`COMMIT_INTERVAL_EDGES`].
pub const COMMIT_MAX_LATENCY: Duration = Duration::from_millis(100);

/// Ingestion statistics. Lock-free, read from any thread.
#[derive(Debug, Default)]
pub struct IngestStats {
    /// Total edges received (including duplicates).
    pub received: AtomicU64,
    /// New edges inserted (excluding duplicates).
    pub inserted: AtomicU64,
    /// Duplicate edges skipped.
    pub duplicates: AtomicU64,
    /// Out-of-range edges dropped, plus one if the driver stopped on an
    /// [`IngestError`].
    pub errors: AtomicU64,
}

impl IngestStats {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn received(&self) -> u64 {
        self.received.load(Ordering::Relaxed)
    }
    pub fn inserted(&self) -> u64 {
        self.inserted.load(Ordering::Relaxed)
    }
    pub fn duplicates(&self) -> u64 {
        self.duplicates.load(Ordering::Relaxed)
    }
    pub fn errors(&self) -> u64 {
        self.errors.load(Ordering::Relaxed)
    }
}

/// Why an ingest driver could not start, or stopped early. Edges committed
/// before that stay in the graph.
#[derive(Debug)]
pub enum IngestError {
    /// No writer on the underlying [`DynamicGraph`], at the start or after
    /// a commit released it.
    Writer(WriterError),
    /// An edge could not be inserted, even after a commit.
    Insert(InsertError),
    /// The edges since the last commit are not durable.
    Commit(CommitError),
    /// OS rejected the thread spawn.
    Thread(std::io::Error),
}

impl From<WriterError> for IngestError {
    fn from(e: WriterError) -> Self {
        Self::Writer(e)
    }
}

impl From<CommitError> for IngestError {
    fn from(e: CommitError) -> Self {
        Self::Commit(e)
    }
}

impl std::fmt::Display for IngestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Writer(e) => write!(f, "{e}"),
            Self::Insert(e) => write!(f, "{e}"),
            Self::Commit(e) => write!(f, "{e}"),
            Self::Thread(e) => write!(f, "failed to spawn ingestor thread: {e}"),
        }
    }
}

impl std::error::Error for IngestError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Writer(e) => Some(e),
            Self::Insert(e) => Some(e),
            Self::Commit(e) => Some(e),
            Self::Thread(e) => Some(e),
        }
    }
}

/// One writer loop: the open guard, the counters that decide when to commit
/// it, and the counts not yet folded into the shared [`IngestStats`].
///
/// Counting locally keeps two atomics per commit instead of two per edge: a
/// polled stats line costs more than the tree insert itself.
struct Committer<'g> {
    graph: &'g DynamicGraph,
    stats: &'g IngestStats,
    /// `None` only while committing, or once that failed.
    writer: Option<Writer<'g>>,
    /// Edges in the open guard.
    edges: usize,
    opened: Instant,
    received: u64,
    inserted: u64,
    duplicates: u64,
    errors: u64,
}

impl<'g> Committer<'g> {
    fn open(graph: &'g DynamicGraph, stats: &'g IngestStats) -> Result<Self, IngestError> {
        Ok(Self {
            graph,
            stats,
            writer: Some(graph.writer()?),
            edges: 0,
            opened: Instant::now(),
            received: 0,
            inserted: 0,
            duplicates: 0,
            errors: 0,
        })
    }

    /// Insert one edge. Every driver funnels through here, so the
    /// insert/count/retry logic exists exactly once.
    #[inline]
    fn insert(&mut self, (src, dst): (u32, u32)) -> Result<(), IngestError> {
        self.received += 1;
        let mut result = self.guard().insert_edge(src, dst);
        if result == Err(InsertError::ArenaFull) {
            // Slots this guard freed become reusable once it commits.
            self.commit()?;
            result = self.guard().insert_edge(src, dst);
        }
        match result {
            Ok(true) => self.inserted += 1,
            Ok(false) => self.duplicates += 1,
            Err(InsertError::VertexOutOfRange { .. }) => self.errors += 1,
            Err(e) => return Err(IngestError::Insert(e)),
        }
        self.edges += 1;
        Ok(())
    }

    fn guard(&mut self) -> &mut Writer<'g> {
        self.writer.as_mut().expect("a live guard between commits")
    }

    /// Has the guard absorbed a full interval? A counter compare, cheap
    /// enough for every edge.
    #[inline]
    fn full(&self) -> bool {
        self.edges >= COMMIT_INTERVAL_EDGES
    }

    /// Full, or holding an edge longer than [`COMMIT_MAX_LATENCY`]?
    #[inline]
    fn due(&self) -> bool {
        self.full() || (self.edges > 0 && self.opened.elapsed() >= COMMIT_MAX_LATENCY)
    }

    /// Commit if the guard holds any edge — for a source gone idle.
    fn commit_pending(&mut self) -> Result<(), IngestError> {
        if self.edges > 0 {
            self.commit()?;
        }
        Ok(())
    }

    /// Commit the guard and open the next one.
    fn commit(&mut self) -> Result<(), IngestError> {
        self.fold_counts();
        if let Some(writer) = self.writer.take() {
            writer.commit()?;
        }
        self.writer = Some(self.graph.writer()?);
        self.edges = 0;
        self.opened = Instant::now();
        Ok(())
    }

    fn fold_counts(&mut self) {
        for (shared, local) in [
            (&self.stats.received, &mut self.received),
            (&self.stats.inserted, &mut self.inserted),
            (&self.stats.duplicates, &mut self.duplicates),
            (&self.stats.errors, &mut self.errors),
        ] {
            if *local > 0 {
                shared.fetch_add(std::mem::take(local), Ordering::Relaxed);
            }
        }
    }

    /// Run `drive` to its end, then commit what it left in the last guard —
    /// also when it failed, since those edges are published.
    fn run(
        graph: &'g DynamicGraph,
        stats: &'g IngestStats,
        drive: impl FnOnce(&mut Self) -> Result<(), IngestError>,
    ) -> Result<(), IngestError> {
        let mut this = Self::open(graph, stats)?;
        this.drive(drive)
    }

    fn drive(
        &mut self,
        drive: impl FnOnce(&mut Self) -> Result<(), IngestError>,
    ) -> Result<(), IngestError> {
        let driven = drive(self);
        self.fold_counts();
        let committed = match self.writer.take() {
            Some(writer) => writer.commit().map(drop).map_err(IngestError::from),
            None => Ok(()),
        };
        // A failed commit outranks the insert error that led to it.
        let result = committed.and(driven);
        if result.is_err() {
            self.stats.errors.fetch_add(1, Ordering::Relaxed);
        }
        result
    }
}

/// Ingest edges from a closure into a DynamicGraph.
///
/// Calls `next_edge()` repeatedly until it returns `None`. Single-threaded
/// on the write side. Readers may sample concurrently. The latency bound is
/// checked as edges arrive, so a closure that blocks holds its latest edges
/// until it returns.
pub fn run(
    graph: &DynamicGraph,
    mut next_edge: impl FnMut() -> Option<(u32, u32)>,
) -> Result<IngestStats, IngestError> {
    let stats = IngestStats::new();
    Committer::run(graph, &stats, |c| {
        while let Some(edge) = next_edge() {
            c.insert(edge)?;
            if c.due() {
                c.commit()?;
            }
        }
        Ok(())
    })?;
    Ok(stats)
}

/// Ingest edges in batches from an iterator of `(src, dst)` vectors.
///
/// Batch boundaries only check the latency bound; alone they deliberately
/// do NOT force a commit. A caller feeding 100-edge batches would otherwise
/// pay an fsync every 100 edges (a 650x amplification over the interval),
/// capping ingest at the storage's fsync rate.
pub fn run_batches(
    graph: &DynamicGraph,
    batches: impl Iterator<Item = Vec<(u32, u32)>>,
) -> Result<IngestStats, IngestError> {
    let stats = IngestStats::new();
    Committer::run(graph, &stats, |c| {
        for batch in batches {
            for edge in batch {
                c.insert(edge)?;
                if c.full() {
                    c.commit()?;
                }
            }
            if c.due() {
                c.commit()?;
            }
        }
        Ok(())
    })?;
    Ok(stats)
}

/// A running ingest thread. Joining yields what stopped it.
pub type IngestThread = JoinHandle<Result<(), IngestError>>;

/// Start a thread that acquires the writer slot and runs `drive`. Returns
/// once the slot is held, so `Err` means no idle ingestor was left behind.
fn spawn_driver(
    name: &str,
    graph: Arc<DynamicGraph>,
    drive: impl FnOnce(&mut Committer<'_>) -> Result<(), IngestError> + Send + 'static,
) -> Result<(IngestThread, Arc<IngestStats>), IngestError> {
    let stats = Arc::new(IngestStats::new());
    let shared = Arc::clone(&stats);
    let (ready_tx, ready_rx) = channel::<()>();
    let handle = std::thread::Builder::new()
        .name(name.into())
        .spawn(move || {
            let mut committer = Committer::open(&graph, &shared)?;
            let _ = ready_tx.send(());
            let result = committer.drive(drive);
            if let Err(e) = &result {
                tracing::error!(error = %e, "ingest stopped");
            }
            result
        })
        .map_err(IngestError::Thread)?;
    if ready_rx.recv().is_ok() {
        return Ok((handle, stats));
    }
    match handle.join() {
        Ok(Err(e)) => Err(e),
        _ => Err(IngestError::Thread(std::io::Error::other(
            "ingestor thread exited before acquiring the writer",
        ))),
    }
}

/// Spawn an ingestion thread that reads edges from `next_edge` and inserts
/// them into the graph until `stop` is set. `None` means the source is
/// momentarily dry, not finished.
pub fn spawn(
    graph: Arc<DynamicGraph>,
    stop: Arc<AtomicBool>,
    mut next_edge: impl FnMut() -> Option<(u32, u32)> + Send + 'static,
) -> Result<(IngestThread, Arc<IngestStats>), IngestError> {
    spawn_driver("edge-ingestor", graph, move |c| {
        let mut idle_spins = 0u32;
        while !stop.load(Ordering::Acquire) {
            if let Some(edge) = next_edge() {
                idle_spins = 0;
                c.insert(edge)?;
                if c.due() {
                    c.commit()?;
                }
                continue;
            }
            // Make buffered stats visible, spin briefly for a bursty source,
            // then commit what the guard holds and park — jumping straight
            // to a 1 ms sleep adds up to 1 ms latency per gap.
            c.fold_counts();
            idle_spins += 1;
            if idle_spins < 64 {
                std::hint::spin_loop();
            } else {
                c.commit_pending()?;
                std::thread::park_timeout(Duration::from_millis(1));
            }
        }
        Ok(())
    })
}

/// Edges pulled from a channel between looks at `stop`.
const STOP_CHECK_EDGES: usize = 1024;

/// Drain a channel until the sender disconnects or `stop` is set: block
/// once per burst, then pull everything already queued with non-blocking
/// `try_recv` — a timeout-armed recv per edge (deadline construction +
/// park/unpark) would cap throughput far below the writer itself.
fn drain_into(
    c: &mut Committer<'_>,
    rx: &Receiver<(u32, u32)>,
    stop: &AtomicBool,
) -> Result<(), IngestError> {
    while !stop.load(Ordering::Acquire) {
        let first = match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(edge) => edge,
            Err(RecvTimeoutError::Timeout) => {
                c.fold_counts();
                c.commit_pending()?;
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => break,
        };
        // Bounded, so busy producers cannot hold off `stop`.
        for edge in std::iter::once(first).chain(rx.try_iter().take(STOP_CHECK_EDGES)) {
            c.insert(edge)?;
        }
        c.fold_counts();
        if c.due() {
            c.commit()?;
        }
    }
    Ok(())
}

/// Drain a [`Receiver<(u32, u32)>`] of edges into the graph.
///
/// The thread blocks on the channel and wakes on each batch. Returns when
/// the sender is dropped, with every sent edge ingested, or soon after
/// `stop` is set, abandoning edges still queued.
pub fn drain_channel(
    graph: &DynamicGraph,
    rx: Receiver<(u32, u32)>,
    stop: &AtomicBool,
) -> Result<IngestStats, IngestError> {
    let stats = IngestStats::new();
    Committer::run(graph, &stats, |c| drain_into(c, &rx, stop))?;
    Ok(stats)
}

/// Default backpressure depth for [`spawn_channel`] / [`ChannelIngestorConfig`].
///
/// 64K edges ≈ 0.5 MiB at 8 bytes per `(u32, u32)`. Tuned so a brief
/// producer burst doesn't block but a sustained producer-faster-than-graph
/// scenario applies backpressure within milliseconds.
pub const DEFAULT_INGEST_CAPACITY: usize = 65_536;

/// Configuration for [`spawn_channel`].
///
/// Carries the backpressure policy because an unbounded channel is the
/// default footgun for streaming ingest — producers that outrun the writer
/// thread silently grow the queue until OOM. Always pick a capacity.
#[derive(Debug, Clone, Copy)]
pub struct ChannelIngestorConfig {
    /// Maximum buffered edges. The producer's `send` blocks once the queue
    /// hits this depth, applying backpressure. Use `try_send` from the
    /// producer side if you want to drop rather than block.
    pub capacity: usize,
}

impl Default for ChannelIngestorConfig {
    fn default() -> Self {
        Self {
            capacity: DEFAULT_INGEST_CAPACITY,
        }
    }
}

/// Bundle returned by [`spawn_channel`]: the producer-side sender, the
/// drainer thread join handle, and a snapshotable `IngestStats`.
///
/// `sender` is a [`SyncSender`] — `send` blocks when the channel is full
/// (capacity from [`ChannelIngestorConfig`]). Use `sender.try_send` to
/// drop-instead-of-block.
pub struct ChannelIngestor {
    pub sender: SyncSender<(u32, u32)>,
    pub handle: IngestThread,
    pub stats: Arc<IngestStats>,
}

/// Convenience: a paired `Sender` + spawned drainer thread.
///
/// Drop the returned [`ChannelIngestor::sender`] to finish: the drainer
/// takes in what is queued and exits. `stop` ends it sooner, as in
/// [`drain_channel`]. If the drainer stops on an error, `send` fails.
///
/// The channel is bounded by `cfg.capacity`. Producers block on full —
/// see [`SyncSender::try_send`] for non-blocking variants.
pub fn spawn_channel(
    graph: Arc<DynamicGraph>,
    stop: Arc<AtomicBool>,
    cfg: ChannelIngestorConfig,
) -> Result<ChannelIngestor, IngestError> {
    let (sender, rx) = sync_channel::<(u32, u32)>(cfg.capacity);
    let (handle, stats) = spawn_driver("edge-ingestor-chan", graph, move |c| {
        drain_into(c, &rx, &stop)
    })?;
    Ok(ChannelIngestor {
        sender,
        handle,
        stats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_basic() {
        let graph = DynamicGraph::new(100, 1 << 20);
        let edges = vec![(0, 1), (0, 2), (1, 2), (0, 1)];
        let mut iter = edges.into_iter();

        let stats = run(&graph, || iter.next()).unwrap();
        assert_eq!(stats.received(), 4);
        assert_eq!(stats.inserted(), 3);
        assert_eq!(stats.duplicates(), 1);
        assert_eq!(stats.errors(), 0);
        assert_eq!(graph.num_edges(), 3);
    }

    #[test]
    fn run_batches_basic() {
        let graph = DynamicGraph::new(100, 1 << 20);
        let batches = vec![vec![(0, 1), (0, 2)], vec![(1, 2), (2, 0)]];

        let stats = run_batches(&graph, batches.into_iter()).unwrap();
        assert_eq!(stats.received(), 4);
        assert_eq!(stats.inserted(), 4);
    }

    #[test]
    fn run_rejects_when_writer_busy() {
        let graph = DynamicGraph::new(10, 1 << 20);
        let _w = graph.writer_or_panic();
        let r = run(&graph, || None);
        assert!(matches!(r, Err(IngestError::Writer(WriterError::Busy))));
    }

    #[test]
    fn spawn_and_stop() {
        let graph = Arc::new(DynamicGraph::new(1000, 1 << 20));
        let stop = Arc::new(AtomicBool::new(false));
        let mut counter = 0u32;

        let (handle, stats) = spawn(Arc::clone(&graph), Arc::clone(&stop), move || {
            if counter < 100 {
                let edge = (counter % 10, counter);
                counter += 1;
                Some(edge)
            } else {
                None
            }
        })
        .unwrap();

        std::thread::sleep(Duration::from_millis(50));
        stop.store(true, Ordering::Release);
        handle.thread().unpark();
        handle.join().unwrap().unwrap();

        assert!(stats.inserted() > 0);
        assert!(graph.num_edges() > 0);
    }

    #[test]
    fn spawn_reports_busy_writer() {
        let graph = Arc::new(DynamicGraph::new(10, 1 << 20));
        let _hold = graph.writer_or_panic();
        let stop = Arc::new(AtomicBool::new(false));
        let r = spawn(Arc::clone(&graph), stop, || None);
        assert!(matches!(r, Err(IngestError::Writer(WriterError::Busy))));
    }

    #[test]
    fn spawn_channel_reports_busy_writer() {
        let graph = Arc::new(DynamicGraph::new(10, 1 << 20));
        let _hold = graph.writer_or_panic();
        let stop = Arc::new(AtomicBool::new(false));
        let r = spawn_channel(Arc::clone(&graph), stop, ChannelIngestorConfig::default());
        assert!(matches!(r, Err(IngestError::Writer(WriterError::Busy))));
    }

    #[test]
    fn channel_drain_works() {
        let graph = Arc::new(DynamicGraph::new(100, 1 << 20));
        let stop = Arc::new(AtomicBool::new(false));
        let bundle = spawn_channel(
            Arc::clone(&graph),
            Arc::clone(&stop),
            ChannelIngestorConfig::default(),
        )
        .unwrap();

        for i in 0..50u32 {
            bundle.sender.send((i % 10, i)).unwrap();
        }
        drop(bundle.sender);
        bundle.handle.join().unwrap().unwrap();

        assert_eq!(bundle.stats.received(), 50);
    }

    /// Poll `f` until it holds or `limit` passes.
    fn eventually(limit: Duration, mut f: impl FnMut() -> bool) -> bool {
        let deadline = std::time::Instant::now() + limit;
        while std::time::Instant::now() < deadline {
            if f() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        f()
    }

    #[test]
    fn channel_trickle_commits_when_the_channel_goes_quiet() {
        let graph = Arc::new(DynamicGraph::new(100, 1 << 20));
        let stop = Arc::new(AtomicBool::new(false));
        let bundle = spawn_channel(
            Arc::clone(&graph),
            Arc::clone(&stop),
            ChannelIngestorConfig::default(),
        )
        .unwrap();
        let before = graph.current_epoch();
        bundle.sender.send((1, 2)).unwrap();
        // Far below the edge interval: only the quiet-channel commit
        // publishes it.
        assert!(
            eventually(Duration::from_secs(5), || graph.acquire().degree(1) == 1),
            "a trickled edge never reached a committed snapshot"
        );
        assert!(graph.current_epoch() > before);
        assert_eq!(graph.num_edges(), 1);
        stop.store(true, Ordering::Release);
        drop(bundle.sender);
        bundle.handle.join().unwrap().unwrap();
    }

    #[test]
    fn spawn_commits_when_the_source_runs_dry() {
        let graph = Arc::new(DynamicGraph::new(100, 1 << 20));
        let stop = Arc::new(AtomicBool::new(false));
        let mut sent = false;
        let (handle, _stats) = spawn(Arc::clone(&graph), Arc::clone(&stop), move || {
            (!std::mem::replace(&mut sent, true)).then_some((3, 4))
        })
        .unwrap();
        assert!(
            eventually(Duration::from_secs(5), || graph.acquire().degree(3) == 1),
            "the dry source's edge was never committed"
        );
        stop.store(true, Ordering::Release);
        handle.thread().unpark();
        handle.join().unwrap().unwrap();
    }

    #[test]
    fn slow_source_commits_within_the_latency_bound() {
        let graph = DynamicGraph::new(100, 1 << 20);
        let mut n = 0u32;
        let mut epochs_seen = Vec::new();
        // One edge per 30 ms: the guard must commit about every
        // COMMIT_MAX_LATENCY, not wait for the edge interval.
        let stats = run(&graph, || {
            if n == 12 {
                return None;
            }
            epochs_seen.push(graph.current_epoch());
            std::thread::sleep(Duration::from_millis(30));
            n += 1;
            Some((0, n))
        })
        .unwrap();
        assert_eq!(stats.inserted(), 12);
        assert!(
            epochs_seen.first() < epochs_seen.last(),
            "no commit happened while the source trickled"
        );
    }

    #[test]
    fn channel_applies_backpressure_when_full() {
        // Stuff edges faster than the drainer can absorb them: items
        // accumulate in the channel up to `capacity`, then `try_send`
        // returns `Full` (not `Disconnected`).
        use std::sync::mpsc::TrySendError;
        let graph = Arc::new(DynamicGraph::new(100, 1 << 20));
        let stop = Arc::new(AtomicBool::new(false));

        let bundle = spawn_channel(
            Arc::clone(&graph),
            Arc::clone(&stop),
            ChannelIngestorConfig { capacity: 4 },
        )
        .unwrap();

        // Saturate the channel. The drainer pulls ~one item per 50ms tick
        // (the recv_timeout), so a fast loop of 1000 try_sends WILL hit Full.
        let mut full_seen = false;
        let mut sent = 0usize;
        for i in 0..1_000u32 {
            match bundle.sender.try_send((i % 10, i)) {
                Ok(()) => sent += 1,
                Err(TrySendError::Full(_)) => {
                    full_seen = true;
                    break;
                }
                Err(TrySendError::Disconnected(_)) => panic!("drainer disconnected"),
            }
        }
        assert!(
            full_seen,
            "expected `Full` backpressure within 1000 try_sends (sent {sent})"
        );

        // Cleanly shut down.
        stop.store(true, Ordering::Release);
        drop(bundle.sender);
        bundle.handle.join().unwrap().unwrap();
    }

    #[test]
    fn stop_ends_the_drainer_under_busy_producers() {
        let graph = Arc::new(DynamicGraph::new(1 << 12, 64 << 20));
        let stop = Arc::new(AtomicBool::new(false));
        let ingestor = spawn_channel(
            Arc::clone(&graph),
            Arc::clone(&stop),
            ChannelIngestorConfig::default(),
        )
        .unwrap();
        // Producers that never pause: they run until the drainer hangs up.
        let producers: Vec<_> = (0..3u32)
            .map(|p| {
                let tx = ingestor.sender.clone();
                std::thread::spawn(move || {
                    let mut i = p;
                    while tx.send((i % 4096, (i >> 12) % 4096)).is_ok() {
                        i = i.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    }
                })
            })
            .collect();
        assert!(eventually(Duration::from_secs(10), || {
            ingestor.stats.received() > 0
        }));
        stop.store(true, Ordering::Release);
        assert!(
            eventually(Duration::from_secs(10), || ingestor.handle.is_finished()),
            "the drainer ignored `stop`"
        );
        ingestor.handle.join().unwrap().unwrap();
        for p in producers {
            p.join().unwrap();
        }
    }

    /// A graph whose arena is one free list: the bump region is used up,
    /// and almost everything in it is reclaimed garbage.
    fn churned_graph() -> DynamicGraph {
        let graph = DynamicGraph::new(4096, 256 << 10);
        let pin = graph.acquire();
        'fill: for r in 0.. {
            let mut w = graph.writer_or_panic();
            for v in 0..64 {
                if w.insert_edge(v, (r * 7 + v) % 4096).is_err() {
                    break 'fill;
                }
            }
        }
        drop(pin);
        graph.writer_or_panic().commit().unwrap();
        graph
    }

    #[test]
    fn a_full_arena_is_retried_after_a_commit() {
        let graph = churned_graph();
        let free = graph.writer_or_panic().recycle_stats().free_chunks as u32;
        // More path copies than there are free slots, over little live data.
        let total = free * 4;
        let mut i = 0;
        let stats = run(&graph, || {
            i += 1;
            (i <= total).then(|| (100 + i % 200, i / 200))
        })
        .unwrap();
        assert_eq!(stats.received(), u64::from(total));
        assert_eq!(stats.errors(), 0);
    }

    #[test]
    fn an_arena_that_stays_full_is_an_error() {
        let graph = DynamicGraph::new(4096, 8 << 10);
        let mut i = 0;
        let result = run(&graph, || {
            i += 1;
            Some((i % 4096, 0))
        });
        assert!(matches!(
            result,
            Err(IngestError::Insert(InsertError::ArenaFull))
        ));
        // What went in before that is committed.
        assert_eq!(graph.num_edges(), graph.acquire().num_edges());
        assert_eq!(graph.num_edges(), u64::from(i - 1));
        assert!(!graph.is_poisoned());
    }
}
