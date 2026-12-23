//! Prefetching loaders for pipelined GNN training.
//!
//! ```text
//!              submit            ┌──────── worker threads ────────┐   next
//! producer ─────────► queue ───► │ sample ─► gather features ─► convert │ ─────► consumer
//!            (bounded)           └────────────────────────────────┘ (in submission order)
//! ```
//!
//! Each worker carries one batch from seeds to finished result, so sampling,
//! feature reads and conversion all overlap the consumer's compute. A loader
//! with features runs one worker more than `sampler_threads`: while one
//! worker reads, another samples.
//!
//! Every batch draws from its own RNG stream, derived from the loader's seed
//! and the batch's submission number, and results leave in submission order:
//! a pool of any size yields exactly what one worker would. A worker that
//! panics or fails stops the pipeline at once, and every blocked call
//! reports why.

use super::handoff::{Handoff, Offered, StopCause, Taken};
use super::hetero_sampler::{
    HeteroNeighborSampler, HeteroSampledSubgraph, HeteroSamplingConfig,
    check_config as check_hetero_config,
};
use super::sampler::{
    NeighborSampler, SampleError, SampledSubgraph, SamplerConfigError, SamplingConfig, batch_seed,
};
use super::seeds::Seeds;
use super::sync_features::SyncFeatureStore;
use crate::graph::hetero::{HeteroGraph, NodeTypeId};
use crate::graph::{Graph, NodeId};
use parking_lot::Mutex;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::Poll;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use tracing::{debug, trace, warn};

/// Seeds queue this many times deeper than finished batches: they are tiny,
/// and a deep queue lets a producer run ahead.
const QUEUE_PER_DEPTH: NonZeroUsize = NonZeroUsize::new(8).unwrap();

/// How much a loader prepares ahead, and on how many threads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoaderOptions {
    /// Finished batches to keep ready.
    pub prefetch_depth: NonZeroUsize,
    /// Sampler threads.
    pub sampler_threads: NonZeroUsize,
}

impl Default for LoaderOptions {
    /// Two batches ahead, on one sampler thread.
    fn default() -> Self {
        Self {
            prefetch_depth: NonZeroUsize::MIN.saturating_add(1),
            sampler_threads: NonZeroUsize::MIN,
        }
    }
}

/// Why a loader could not be built.
#[derive(Debug)]
pub enum BuildError {
    /// The graph cannot provide what the config asks for.
    Config(SamplerConfigError),
    /// The on-disk sampler does not implement this option.
    Unsupported(&'static str),
    /// `seed_type` is not a node type of the graph.
    UnknownSeedType {
        seed_type: NodeTypeId,
        node_types: usize,
    },
    /// The feature file does not hold one row per graph node.
    FeatureRows { rows: usize, num_nodes: usize },
    /// The feature file could not be opened.
    Features(anyhow::Error),
    /// The graph file could not be opened.
    Graph(anyhow::Error),
    /// A worker thread could not be started.
    Spawn(std::io::Error),
}

impl std::fmt::Display for BuildError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Config(e) => e.fmt(f),
            Self::Unsupported(option) => write!(
                f,
                "{option} not supported by the NVMe io_uring sampler; use an in-memory graph"
            ),
            Self::UnknownSeedType {
                seed_type,
                node_types,
            } => write!(
                f,
                "seed_type {seed_type} out of range ({node_types} node types)"
            ),
            Self::FeatureRows { rows, num_nodes } => write!(
                f,
                "feature file has {rows} rows, but the graph has {num_nodes} nodes"
            ),
            Self::Features(e) => write!(f, "failed to load features: {e:#}"),
            Self::Graph(e) => write!(f, "{e:#}"),
            Self::Spawn(e) => write!(f, "failed to start a loader thread: {e}"),
        }
    }
}

impl std::error::Error for BuildError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Config(e) => Some(e),
            Self::Features(e) | Self::Graph(e) => Some(e.as_ref()),
            Self::Spawn(e) => Some(e),
            Self::Unsupported(_) | Self::UnknownSeedType { .. } | Self::FeatureRows { .. } => None,
        }
    }
}

impl From<SamplerConfigError> for BuildError {
    fn from(e: SamplerConfigError) -> Self {
        Self::Config(e)
    }
}

/// Why a batch did not arrive.
#[derive(Debug)]
pub enum PrefetchError {
    /// A worker panicked or failed. Its batch is lost, so the stream cannot
    /// complete; reported even while other workers keep running.
    WorkerExited { message: String },
    /// Loading this batch's features failed. Later batches still arrive.
    FeatureLoad {
        batch_idx: usize,
        source: anyhow::Error,
    },
    /// The loader's threads live in the process that built it, and this is
    /// a fork of that process.
    Forked,
}

impl std::fmt::Display for PrefetchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::WorkerExited { message } => write!(f, "prefetch worker exited: {message}"),
            Self::FeatureLoad { batch_idx, source } => {
                write!(f, "feature load failed for batch {batch_idx}: {source:#}")
            }
            Self::Forked => f.write_str(FORKED),
        }
    }
}

impl std::error::Error for PrefetchError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::FeatureLoad { source, .. } => Some(source.as_ref()),
            Self::WorkerExited { .. } | Self::Forked => None,
        }
    }
}

const FORKED: &str = "this loader was built before the process forked, and its worker threads \
                      stayed behind; build the loader in the child";

/// Why a batch was not accepted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubmitError {
    /// `shutdown()` was requested.
    Shutdown,
    /// A worker panicked or failed; the loader accepts no more work.
    WorkerExited { message: String },
    /// The seeds do not fit the graph or the configured draw. The loader
    /// stays usable.
    Seeds(SampleError),
    /// See [`PrefetchError::Forked`].
    Forked,
}

impl std::fmt::Display for SubmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Shutdown => f.write_str("loader shut down"),
            Self::WorkerExited { message } => write!(f, "prefetch worker exited: {message}"),
            Self::Seeds(e) => e.fmt(f),
            Self::Forked => f.write_str(FORKED),
        }
    }
}

impl std::error::Error for SubmitError {}

impl From<StopCause> for SubmitError {
    fn from(cause: StopCause) -> Self {
        match cause {
            StopCause::Shutdown => Self::Shutdown,
            StopCause::Fault(message) => Self::WorkerExited { message },
        }
    }
}

/// One submission.
#[derive(Debug)]
pub struct PrefetchWork {
    /// Caller bookkeeping, echoed back on the result.
    pub batch_idx: usize,
    pub seeds: Seeds,
}

/// One finished batch: the subgraph as the loader's output type, and its
/// features when the loader gathers any.
#[derive(Debug)]
pub struct LoadedBatch<S = SampledSubgraph, F = Vec<f32>> {
    /// The `batch_idx` the submission carried.
    pub batch_idx: usize,
    pub subgraph: S,
    pub features: Option<F>,
}

/// Lock-free statistics.
#[derive(Debug, Default)]
pub struct PrefetchStats {
    /// Batches delivered without waiting
    pub hits: AtomicU64,
    /// Batches the consumer had to wait for
    pub misses: AtomicU64,
    /// Cumulative nanoseconds spent sampling
    pub sample_time_ns: AtomicU64,
    /// Cumulative nanoseconds spent loading features
    pub feature_load_time_ns: AtomicU64,
}

impl PrefetchStats {
    fn record_since(counter: &AtomicU64, started: Instant) {
        counter.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

type Delivery<S, F> = Result<LoadedBatch<S, F>, PrefetchError>;

/// A prefetching loader delivering subgraphs as `S` and features as `F`.
///
/// Every method takes `&self` and is safe from any thread: one may call
/// `shutdown` while others are blocked in `submit` or `next_batch`, and all
/// of them return promptly.
pub struct Loader<S, F = Vec<f32>> {
    pipe: Arc<Handoff<PrefetchWork, Delivery<S, F>>>,
    workers: Mutex<Vec<JoinHandle<()>>>,
    stats: Arc<PrefetchStats>,
    prefetch_depth: NonZeroUsize,
    /// Node count seeds must lie below.
    num_nodes: usize,
    /// Whether seeds may carry times.
    temporal: bool,
    /// Width of the rows read from a feature file, if there is one.
    feature_dim: Option<usize>,
    /// Process the workers live in.
    pid: u32,
}

/// Loader over one [`Graph`].
pub type NeighborLoader = Loader<SampledSubgraph>;

/// Loader over one [`HeteroGraph`]. Every batch is rooted at the seed type
/// fixed at construction.
pub type HeteroNeighborLoader = Loader<HeteroSampledSubgraph>;

/// Reads one batch's features, given its node IDs. A worker has its own.
type Gather<F> = Box<dyn FnMut(&[NodeId]) -> anyhow::Result<F>>;

/// Makes a worker's [`Gather`], on that worker's thread.
type MakeGather<F> = Arc<dyn Fn() -> Gather<F> + Send + Sync>;

/// What a worker does with one batch: reseed, sample, gather, convert.
/// `Err` ends the pipeline; `Ok(Err(_))` fails only that batch.
type Step<S, F> = Box<dyn FnMut(u64, PrefetchWork) -> anyhow::Result<Delivery<S, F>>>;

impl<S, F> Loader<S, F>
where
    S: From<SampledSubgraph> + Send + 'static,
    F: Send + 'static,
{
    /// Load batches from an in-memory graph.
    ///
    /// # Errors
    /// [`BuildError::Config`] when the graph lacks the edge data the draw
    /// needs, [`BuildError::Spawn`] when a thread cannot be started.
    pub fn new(
        graph: Arc<Graph>,
        config: SamplingConfig,
        options: LoaderOptions,
    ) -> Result<Self, BuildError> {
        Self::from_graph(graph, config, options, None)
    }

    /// Load batches from an in-memory graph, with features read by `gather`
    /// on the worker threads.
    ///
    /// # Errors
    /// See [`Self::new`].
    pub fn with_gather(
        graph: Arc<Graph>,
        config: SamplingConfig,
        options: LoaderOptions,
        gather: impl Fn(&[NodeId]) -> anyhow::Result<F> + Send + Sync + 'static,
    ) -> Result<Self, BuildError> {
        let gather = Arc::new(gather);
        let make: MakeGather<F> = Arc::new(move || {
            let gather = Arc::clone(&gather);
            Box::new(move |nodes| gather(nodes))
        });
        Self::from_graph(graph, config, options, Some(make))
    }

    fn from_graph(
        graph: Arc<Graph>,
        config: SamplingConfig,
        options: LoaderOptions,
        gather: Option<MakeGather<F>>,
    ) -> Result<Self, BuildError> {
        config.check(&graph)?;
        let (num_nodes, temporal) = (graph.num_nodes(), config.is_temporal());
        let seed = config.seed;
        Self::start(
            options,
            seed,
            num_nodes,
            temporal,
            gather.is_some(),
            move |stats| {
                let mut sampler = NeighborSampler::new(Arc::clone(&graph), config.clone())?;
                let gather = gather.as_ref().map(|make| make());
                Ok(step(stats, gather, move |seed, seeds| {
                    sampler.reseed(seed);
                    Ok(sampler.sample(seeds)?)
                }))
            },
        )
    }

    /// Load batches from a graph file whose edges stay on disk, read through
    /// io_uring.
    ///
    /// The header and offsets are read and validated here; each batch then
    /// reads only the edges it samples. A given seed draws the same
    /// subgraphs as an in-memory loader. One thread, owning one ring, does
    /// all the work, whatever `options.sampler_threads` says.
    ///
    /// # Errors
    /// [`BuildError::Unsupported`] for a config that needs more than
    /// topology, [`BuildError::Graph`] when the file is invalid.
    #[cfg(target_os = "linux")]
    pub fn new_nvme(
        graph_path: &Path,
        config: SamplingConfig,
        options: LoaderOptions,
    ) -> Result<Self, BuildError> {
        let graph = Self::open_nvme(graph_path, &config)?;
        Self::from_nvme(graph, config, options, None)
    }

    #[cfg(target_os = "linux")]
    fn open_nvme(
        path: &Path,
        config: &SamplingConfig,
    ) -> Result<Arc<crate::internal::mmap::CsrFile>, BuildError> {
        super::nvme::plan(config)?;
        crate::internal::mmap::CsrFile::open(path)
            .map(Arc::new)
            .map_err(BuildError::Graph)
    }

    #[cfg(target_os = "linux")]
    fn from_nvme(
        graph: Arc<crate::internal::mmap::CsrFile>,
        config: SamplingConfig,
        options: LoaderOptions,
        gather: Option<MakeGather<F>>,
    ) -> Result<Self, BuildError> {
        let options = LoaderOptions {
            sampler_threads: NonZeroUsize::MIN,
            ..options
        };
        Self::start(
            options,
            config.seed,
            graph.num_nodes(),
            false,
            false,
            move |stats| {
                let mut sampler =
                    super::nvme::NvmeSampler::new(Arc::clone(&graph), config.clone())?;
                let gather = gather.as_ref().map(|make| make());
                Ok(step(stats, gather, move |seed, seeds| {
                    sampler.reseed(seed);
                    sampler.sample(seeds)
                }))
            },
        )
    }
}

impl<S: From<SampledSubgraph> + Send + 'static> Loader<S> {
    /// Load batches with features from an AETHFEAT file.
    ///
    /// # Errors
    /// As [`Self::new`], plus [`BuildError::Features`] when the file cannot
    /// be loaded and [`BuildError::FeatureRows`] when it is not one row per
    /// node.
    pub fn with_features(
        graph: Arc<Graph>,
        config: SamplingConfig,
        feature_path: impl AsRef<Path>,
        options: LoaderOptions,
    ) -> Result<Self, BuildError> {
        let (gather, feature_dim) = open_features(feature_path.as_ref(), graph.num_nodes())?;
        let mut loader = Self::from_graph(graph, config, options, Some(gather))?;
        loader.feature_dim = Some(feature_dim);
        Ok(loader)
    }

    /// [`Self::new_nvme`] with features from an AETHFEAT file.
    ///
    /// # Errors
    /// See [`Self::new_nvme`] and [`Self::with_features`].
    #[cfg(target_os = "linux")]
    pub fn with_features_nvme(
        graph_path: &Path,
        config: SamplingConfig,
        feature_path: impl AsRef<Path>,
        options: LoaderOptions,
    ) -> Result<Self, BuildError> {
        let graph = Self::open_nvme(graph_path, &config)?;
        let (gather, feature_dim) = open_features(feature_path.as_ref(), graph.num_nodes())?;
        let mut loader = Self::from_nvme(graph, config, options, Some(gather))?;
        loader.feature_dim = Some(feature_dim);
        Ok(loader)
    }
}

impl HeteroNeighborLoader {
    /// Load batches rooted at `seed_type` from an in-memory [`HeteroGraph`].
    /// The first loader on a graph builds its incoming adjacency here.
    ///
    /// # Errors
    /// [`BuildError::UnknownSeedType`], [`BuildError::Config`] when the
    /// fanout does not cover the graph's edge types, or
    /// [`BuildError::Spawn`].
    pub fn hetero(
        graph: Arc<HeteroGraph>,
        config: HeteroSamplingConfig,
        seed_type: NodeTypeId,
        options: LoaderOptions,
    ) -> Result<Self, BuildError> {
        if seed_type as usize >= graph.node_type_count() {
            return Err(BuildError::UnknownSeedType {
                seed_type,
                node_types: graph.node_type_count(),
            });
        }
        check_hetero_config(&graph, &config)?;
        graph.in_adjacency();
        let (seed, num_nodes) = (config.seed, graph.num_nodes(seed_type));
        Self::start(options, seed, num_nodes, false, false, move |stats| {
            let mut sampler = HeteroNeighborSampler::new(Arc::clone(&graph), config.clone())?;
            Ok(Box::new(move |seed, work: PrefetchWork| {
                sampler.reseed(seed);
                let started = Instant::now();
                let subgraph = sampler.sample(seed_type, &work.seeds)?;
                PrefetchStats::record_since(&stats.sample_time_ns, started);
                Ok(Ok(LoadedBatch {
                    batch_idx: work.batch_idx,
                    subgraph,
                    features: None,
                }))
            }))
        })
    }
}

/// Open a feature file over a graph of `num_nodes` nodes: how each worker
/// reads it, and its row width.
fn open_features(
    path: &Path,
    num_nodes: usize,
) -> Result<(MakeGather<Vec<f32>>, usize), BuildError> {
    let store = Arc::new(SyncFeatureStore::load(path).map_err(BuildError::Features)?);
    if store.num_nodes() != num_nodes {
        return Err(BuildError::FeatureRows {
            rows: store.num_nodes(),
            num_nodes,
        });
    }
    let feature_dim = store.feature_dim();
    let make: MakeGather<Vec<f32>> = Arc::new(move || {
        let mut reader = store.reader();
        Box::new(move |nodes| reader.get_batch(nodes))
    });
    Ok((make, feature_dim))
}

/// A worker's step over one homogeneous sampler.
fn step<S, F>(
    stats: Arc<PrefetchStats>,
    mut gather: Option<Gather<F>>,
    mut sample: impl FnMut(u64, &Seeds) -> anyhow::Result<SampledSubgraph> + 'static,
) -> Step<S, F>
where
    S: From<SampledSubgraph>,
    F: 'static,
{
    Box::new(move |seed, PrefetchWork { batch_idx, seeds }| {
        trace!(batch_idx, seeds = seeds.len(), "sampling");
        let started = Instant::now();
        let subgraph = sample(seed, &seeds)?;
        PrefetchStats::record_since(&stats.sample_time_ns, started);

        let features = match &mut gather {
            None => None,
            Some(gather) => {
                let started = Instant::now();
                let gathered = gather(&subgraph.nodes);
                PrefetchStats::record_since(&stats.feature_load_time_ns, started);
                match gathered {
                    Ok(features) => Some(features),
                    Err(source) => {
                        warn!(batch_idx, error = %source, "feature load failed");
                        return Ok(Err(PrefetchError::FeatureLoad { batch_idx, source }));
                    }
                }
            }
        };
        Ok(Ok(LoadedBatch {
            batch_idx,
            subgraph: S::from(subgraph),
            features,
        }))
    })
}

impl<S: Send + 'static, F: Send + 'static> Loader<S, F> {
    /// Start the pool. `make_step` runs on each worker thread, so whatever a
    /// worker owns — dedup tables, rings — is first touched where it is used.
    fn start(
        options: LoaderOptions,
        seed: Option<u64>,
        num_nodes: usize,
        temporal: bool,
        gathers: bool,
        make_step: impl Fn(Arc<PrefetchStats>) -> anyhow::Result<Step<S, F>> + Send + Sync + 'static,
    ) -> Result<Self, BuildError> {
        let LoaderOptions {
            prefetch_depth,
            sampler_threads,
        } = options;
        // While one worker waits on features, another can sample.
        let threads = sampler_threads.saturating_add(usize::from(gathers));
        let loader = Self {
            // The finished batches asked for, plus the one each worker holds.
            pipe: Arc::new(Handoff::new(
                prefetch_depth.saturating_mul(QUEUE_PER_DEPTH),
                prefetch_depth.saturating_add(threads.get()),
            )),
            workers: Mutex::new(Vec::with_capacity(threads.get())),
            stats: Arc::new(PrefetchStats::default()),
            prefetch_depth,
            num_nodes,
            temporal,
            feature_dim: None,
            pid: std::process::id(),
        };

        let base_seed = seed.unwrap_or_else(rand::random);
        let make_step = Arc::new(make_step);
        let home = crate::internal::numa::current_node();
        for t in 0..threads.get() {
            let (pipe, stats) = (Arc::clone(&loader.pipe), Arc::clone(&loader.stats));
            let make_step = Arc::clone(&make_step);
            let worker = move || {
                crate::internal::numa::pin_worker(t, home);
                let mut step = make_step(stats)?;
                while let Some((seq, work)) = pipe.claim() {
                    pipe.complete(seq, step(batch_seed(base_seed, seq), work)?);
                }
                Ok(())
            };
            let pipe = Arc::clone(&loader.pipe);
            let handle = thread::Builder::new()
                .name(format!("aethergraph-loader-{t}"))
                .spawn(move || run_worker(&pipe, worker))
                .map_err(BuildError::Spawn)?;
            loader.workers.lock().push(handle);
        }
        debug!(?options, threads, "loader started");
        Ok(loader)
    }
}

/// Runs a worker body, making a panic or error the pipeline's stop cause.
fn run_worker<W, R>(pipe: &Handoff<W, R>, body: impl FnOnce() -> anyhow::Result<()>) {
    let fault = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)) {
        Ok(Ok(())) => return,
        Ok(Err(e)) => format!("{e:#}"),
        Err(payload) => panic_message(payload.as_ref()),
    };
    warn!("prefetch worker fault: {}", fault);
    pipe.stop(StopCause::Fault(fault));
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    let text = payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str));
    format!("panic: {}", text.unwrap_or("non-string payload"))
}

impl<S, F> Loader<S, F> {
    /// Submit a batch, waiting while the queue is full.
    ///
    /// Build `seeds` with `Seeds::new(ids, loader.num_nodes())`. `batch_idx`
    /// is echoed back on the result; any value is accepted, repeats and gaps
    /// included. Results arrive in submission order.
    ///
    /// The queue drains only as batches are taken, so a thread that both
    /// submits and consumes must interleave the two.
    ///
    /// # Errors
    /// See [`SubmitError`].
    pub fn submit(&self, batch_idx: usize, seeds: Seeds) -> Result<(), SubmitError> {
        self.offer(PrefetchWork { batch_idx, seeds }, None)
            .map(|_accepted| ())
    }

    /// Submit a batch, waiting at most `wait`. Returns the work if the queue
    /// stayed full.
    ///
    /// # Errors
    /// See [`SubmitError`].
    pub fn submit_within(
        &self,
        work: PrefetchWork,
        wait: Duration,
    ) -> Result<Option<PrefetchWork>, SubmitError> {
        Ok(match self.offer(work, Some(wait))? {
            Offered::Accepted => None,
            Offered::Full(work) => Some(work),
        })
    }

    fn offer(
        &self,
        work: PrefetchWork,
        wait: Option<Duration>,
    ) -> Result<Offered<PrefetchWork>, SubmitError> {
        if self.is_forked() {
            return Err(SubmitError::Forked);
        }
        work.seeds
            .fit(self.num_nodes, self.temporal)
            .map_err(SubmitError::Seeds)?;
        Ok(self.pipe.submit(work, wait)?)
    }

    /// Submit all batches for an epoch, indexed from 0. See [`Self::submit`]
    /// on interleaving with a consumer.
    ///
    /// # Errors
    /// See [`SubmitError`].
    pub fn submit_epoch(&self, batches: Vec<Seeds>) -> Result<(), SubmitError> {
        batches
            .into_iter()
            .enumerate()
            .try_for_each(|(idx, seeds)| self.submit(idx, seeds))
    }

    /// Take the next batch, waiting for it as long as the workers live.
    ///
    /// Returns `Ok(None)` after `shutdown()`: the clean end of the stream.
    ///
    /// # Errors
    /// See [`PrefetchError`].
    pub fn next_batch(&self) -> Result<Option<LoadedBatch<S, F>>, PrefetchError> {
        loop {
            if let Poll::Ready(batch) = self.take(None)? {
                return Ok(batch);
            }
        }
    }

    /// Take the next batch, waiting at most `wait`. `Ready(None)` is the end
    /// of the stream after `shutdown()`.
    ///
    /// # Errors
    /// See [`PrefetchError`].
    pub fn next_within(
        &self,
        wait: Duration,
    ) -> Result<Poll<Option<LoadedBatch<S, F>>>, PrefetchError> {
        self.take(Some(wait))
    }

    /// Take the next batch if it is ready.
    ///
    /// # Errors
    /// See [`PrefetchError`].
    pub fn try_next_batch(&self) -> Result<Option<LoadedBatch<S, F>>, PrefetchError> {
        Ok(match self.take(Some(Duration::ZERO))? {
            Poll::Ready(batch) => batch,
            Poll::Pending => None,
        })
    }

    /// [`Self::next_batch`], keeping only the subgraph.
    ///
    /// # Errors
    /// See [`PrefetchError`].
    pub fn next(&self) -> Result<Option<S>, PrefetchError> {
        Ok(self.next_batch()?.map(|b| b.subgraph))
    }

    fn take(
        &self,
        wait: Option<Duration>,
    ) -> Result<Poll<Option<LoadedBatch<S, F>>>, PrefetchError> {
        if self.is_forked() {
            return Err(PrefetchError::Forked);
        }
        match self.pipe.take(wait) {
            Ok(Taken::Ready { result, waited }) => {
                let counter = if waited {
                    &self.stats.misses
                } else {
                    &self.stats.hits
                };
                counter.fetch_add(1, Ordering::Relaxed);
                result.map(|batch| Poll::Ready(Some(batch)))
            }
            Ok(Taken::Pending) => Ok(Poll::Pending),
            Err(StopCause::Shutdown) => Ok(Poll::Ready(None)),
            Err(StopCause::Fault(message)) => Err(PrefetchError::WorkerExited { message }),
        }
    }

    /// Get statistics.
    pub fn stats(&self) -> &PrefetchStats {
        &self.stats
    }

    /// Finished batches this loader keeps ready.
    pub fn prefetch_depth(&self) -> usize {
        self.prefetch_depth.get()
    }

    /// Node count seeds must lie below: the graph's, or the seed type's.
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Width of the feature rows this loader reads from a file, if it does.
    pub fn feature_dim(&self) -> Option<usize> {
        self.feature_dim
    }

    /// Whether seeds may carry times.
    pub fn is_temporal(&self) -> bool {
        self.temporal
    }

    /// Stop the pipeline and join its threads.
    ///
    /// Wakes every thread blocked in `submit` or `next_batch`; undelivered
    /// batches are discarded. A no-op in a fork of the process that built
    /// the loader.
    pub fn shutdown(&self) {
        // In a fork the lock may be held, and the threads joined, by nobody.
        if self.is_forked() {
            return;
        }
        self.pipe.stop(StopCause::Shutdown);
        let workers = std::mem::take(&mut *self.workers.lock());
        for worker in workers {
            // The worker body catches its panics.
            let _ = worker.join();
        }
    }

    fn is_forked(&self) -> bool {
        std::process::id() != self.pid
    }
}

impl<S, F> Drop for Loader<S, F> {
    fn drop(&mut self) {
        if self.is_forked() {
            // These threads do not exist here; not even detaching is sound.
            std::mem::forget(std::mem::take(self.workers.get_mut()));
        } else {
            self.shutdown();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::GraphValidationMode;
    use crate::loader::hetero_sampler::HeteroFanout;
    use crate::loader::{Draw, SubgraphType, TemporalStrategy};
    use std::sync::atomic::AtomicUsize;
    use tempfile::NamedTempFile;

    fn options(prefetch_depth: usize, sampler_threads: usize) -> LoaderOptions {
        LoaderOptions {
            prefetch_depth: NonZeroUsize::new(prefetch_depth).unwrap(),
            sampler_threads: NonZeroUsize::new(sampler_threads).unwrap(),
        }
    }

    fn submit<S, F>(
        loader: &Loader<S, F>,
        batch_idx: usize,
        ids: &[NodeId],
    ) -> Result<(), SubmitError> {
        let seeds = Seeds::new(ids.to_vec(), loader.num_nodes()).expect("test seeds in range");
        loader.submit(batch_idx, seeds)
    }

    /// Node 0 points at every other node, so repeated draws differ.
    fn star(leaves: u32) -> Arc<Graph> {
        let edges: Vec<(NodeId, NodeId)> = (1..=leaves).map(|leaf| (0, leaf)).collect();
        Arc::new(Graph::from_edges(leaves as usize + 1, &edges, None).unwrap())
    }

    fn config(fanout: &[usize], seed: Option<u64>) -> SamplingConfig {
        SamplingConfig {
            fanout: fanout.to_vec(),
            seed,
            ..Default::default()
        }
    }

    /// A pool runs exactly like one worker: same batches, same order, same
    /// draws — and without a seed, still in submission order.
    #[test]
    fn any_pool_size_yields_the_same_ordered_stream() {
        let graph = star(500);
        let run = |threads: usize, seed: Option<u64>| -> Vec<(usize, Vec<NodeId>)> {
            let loader = NeighborLoader::new(
                Arc::clone(&graph),
                config(&[4, 2], seed),
                options(4, threads),
            )
            .unwrap();
            // Any batch_idx is accepted: repeats, gaps, going backwards.
            let ids = |i: u32| (i as usize * 7) % 5;
            for i in 0..24u32 {
                submit(&loader, ids(i), &[i % 7]).unwrap();
            }
            (0..24)
                .map(|i| {
                    let batch = loader.next_batch().unwrap().unwrap();
                    assert_eq!(batch.batch_idx, ids(i));
                    assert!(batch.subgraph.seeds().eq([i % 7]));
                    (batch.batch_idx, batch.subgraph.nodes)
                })
                .collect()
        };
        assert_eq!(run(1, Some(99)), run(6, Some(99)));
        assert_ne!(run(1, Some(99)), run(1, Some(98)));
        run(6, None);
    }

    /// One loader serves many epochs, and a resubmitted batch draws anew.
    #[test]
    fn resubmitted_seeds_draw_fresh_samples() {
        let loader = NeighborLoader::new(star(1000), config(&[5], Some(1)), options(4, 2)).unwrap();
        let mut epochs = Vec::new();
        for _ in 0..3 {
            let batches = (0..5).map(|_| Seeds::new(vec![0], 1001).unwrap());
            loader.submit_epoch(batches.collect()).unwrap();
            for idx in 0..5 {
                let batch = loader.next_batch().unwrap().unwrap();
                assert_eq!(batch.batch_idx, idx);
                epochs.push(batch.subgraph.nodes);
            }
        }
        epochs.sort_unstable();
        epochs.dedup();
        assert_eq!(epochs.len(), 15);
    }

    /// Every sampling mode, and per-seed times, reach the workers.
    #[test]
    fn modes_and_times_reach_the_workers() {
        let mut graph = Graph::from_edges(4, &[(0, 1), (0, 2), (0, 3)], None).unwrap();
        graph.set_timestamps(vec![1.0, 2.0, 3.0]).unwrap();
        let graph = Arc::new(graph);
        let temporal = SamplingConfig {
            draw: Draw::Temporal(TemporalStrategy::Last),
            ..config(&[10], Some(1))
        };
        let loader = NeighborLoader::new(Arc::clone(&graph), temporal, options(2, 2)).unwrap();
        let seeds = || Seeds::new(vec![0, 0], 4).unwrap();
        loader
            .submit(0, seeds().with_times(vec![1.5, 2.5]).unwrap())
            .unwrap();
        loader.submit(1, seeds()).unwrap();
        for expected in [1 + 2, 3 + 3] {
            let sub = loader.next().unwrap().unwrap();
            assert_eq!(sub.num_edges(), expected);
            assert!(sub.batch.is_some());
        }

        let both_ways = SamplingConfig {
            subgraph_type: SubgraphType::Bidirectional,
            ..config(&[10], Some(1))
        };
        let loader = NeighborLoader::new(graph, both_ways, options(2, 1)).unwrap();
        let timed = seeds().with_times(vec![1.0, 2.0]).unwrap();
        assert_eq!(
            loader.submit(0, timed),
            Err(SubmitError::Seeds(SampleError::TimesWithoutTemporalDraw))
        );
        submit(&loader, 0, &[0]).unwrap();
        assert_eq!(loader.next().unwrap().unwrap().num_edges(), 6);
    }

    #[test]
    fn hetero_pool_yields_in_submission_order() {
        let edges: Vec<(NodeId, NodeId)> =
            (0..50).flat_map(|u| (0..4).map(move |p| (u, p))).collect();
        let csr = Graph::from_edges(100, &edges, None).unwrap();
        let graph = Arc::new(HeteroGraph::from_parts(
            vec![("user".into(), 100), ("post".into(), 100)],
            vec![("user".into(), "votes".into(), "post".into(), csr)],
        ));
        let config = HeteroSamplingConfig {
            fanout: HeteroFanout::new(&[vec![2]]).unwrap(),
            replace: false,
            seed: Some(7),
        };
        let build = |seed_type| {
            HeteroNeighborLoader::hetero(
                Arc::clone(&graph),
                config.clone(),
                seed_type,
                options(4, 4),
            )
        };
        let loader = build(1).unwrap();
        for i in 0..24usize {
            submit(&loader, i, &[(i % 4) as u32]).unwrap();
        }
        for i in 0..24usize {
            let batch = loader.next_batch().unwrap().unwrap();
            assert_eq!(batch.batch_idx, i);
            assert!(batch.subgraph.seeds().eq([(i % 4) as u32]));
            assert_eq!(batch.subgraph.edge_src_local[0].len(), 2);
        }
        assert!(matches!(
            build(2),
            Err(BuildError::UnknownSeedType { seed_type: 2, .. })
        ));
    }

    #[test]
    fn hits_count_batches_that_were_ready() {
        let loader =
            NeighborLoader::new(star(4), SamplingConfig::default(), options(3, 1)).unwrap();
        let waiting = thread::scope(|s| {
            let consumer = s.spawn(|| loader.next_batch().unwrap().unwrap());
            thread::sleep(Duration::from_millis(50));
            submit(&loader, 0, &[0]).unwrap();
            consumer.join().unwrap()
        });
        assert_eq!(waiting.batch_idx, 0);
        submit(&loader, 1, &[0]).unwrap();
        thread::sleep(Duration::from_millis(100));
        loader.next_batch().unwrap().unwrap();
        let stats = loader.stats();
        assert_eq!(stats.misses.load(Ordering::Relaxed), 1);
        assert_eq!(stats.hits.load(Ordering::Relaxed), 1);
        assert!(stats.sample_time_ns.load(Ordering::Relaxed) > 0);
    }

    /// A batch that takes long is waited for; a bounded wait reports that
    /// nothing is ready and loses nothing.
    #[test]
    fn waits_end_only_in_a_batch_or_a_stop() {
        let loader = Loader::<SampledSubgraph, ()>::with_gather(
            star(4),
            config(&[2], Some(1)),
            options(1, 1),
            |_| {
                thread::sleep(Duration::from_millis(200));
                Ok(())
            },
        )
        .unwrap();
        submit(&loader, 0, &[0]).unwrap();
        assert!(loader.try_next_batch().unwrap().is_none());
        assert!(matches!(
            loader.next_within(Duration::from_millis(10)),
            Ok(Poll::Pending)
        ));
        assert_eq!(loader.next_batch().unwrap().unwrap().batch_idx, 0);
    }

    /// A slow head batch holds later ones back, and with them the workers.
    #[test]
    fn a_slow_head_batch_bounds_the_pipeline() {
        let started = Arc::new(AtomicUsize::new(0));
        let (release, gate) = std::sync::mpsc::channel::<()>();
        let gate = std::sync::Mutex::new(gate);
        let counter = Arc::clone(&started);
        let loader = Loader::<SampledSubgraph, ()>::with_gather(
            star(4),
            config(&[2], Some(1)),
            options(2, 2),
            move |nodes| {
                counter.fetch_add(1, Ordering::Relaxed);
                if nodes[0] == 0 {
                    gate.lock().unwrap().recv()?;
                }
                Ok(())
            },
        )
        .unwrap();
        for i in 0..16usize {
            submit(&loader, i, &[u32::from(i > 0)]).unwrap();
        }
        thread::sleep(Duration::from_millis(200));
        // depth 2 plus three workers.
        assert_eq!(started.load(Ordering::Relaxed), 5);
        release.send(()).unwrap();
        for i in 0..16 {
            assert_eq!(loader.next_batch().unwrap().unwrap().batch_idx, i);
        }
    }

    /// Shutting down or dropping a loader returns promptly whatever its
    /// threads and callers are blocked on.
    #[test]
    fn shutdown_and_drop_wake_everyone() {
        for round in 0..40 {
            let loader = Arc::new(
                NeighborLoader::new(star(100), config(&[5], Some(2)), options(1, 2)).unwrap(),
            );
            if round % 2 == 0 {
                // Submitters fill every bound; nobody consumes.
                let submitters = [(); 2].map(|()| {
                    let loader = Arc::clone(&loader);
                    thread::spawn(move || (0..).find_map(|i| submit(&loader, i, &[0]).err()))
                });
                thread::sleep(Duration::from_millis(2));
                loader.shutdown();
                for submitter in submitters {
                    assert_eq!(submitter.join().unwrap(), Some(SubmitError::Shutdown));
                }
            } else {
                let consumers = [(); 2].map(|()| {
                    let loader = Arc::clone(&loader);
                    thread::spawn(move || matches!(loader.next(), Ok(None)))
                });
                thread::sleep(Duration::from_millis(2));
                loader.shutdown();
                for consumer in consumers {
                    assert!(consumer.join().unwrap());
                }
            }
            assert!(matches!(loader.next_batch(), Ok(None)));
            assert!(matches!(loader.try_next_batch(), Ok(None)));
            assert_eq!(submit(&loader, 9, &[0]), Err(SubmitError::Shutdown));
        }

        // Dropped with workers holding finished batches and a full queue.
        for _ in 0..40 {
            let loader =
                NeighborLoader::new(star(100), config(&[5], Some(2)), options(1, 3)).unwrap();
            for i in 0..8 {
                submit(&loader, i, &[0]).unwrap();
            }
            drop(loader);
        }
    }

    /// A worker's own panic message reaches every caller, at once, while
    /// its peers live on — and outlives a later shutdown.
    #[test]
    fn a_worker_panic_reaches_every_caller() {
        for _ in 0..50 {
            let loader = Loader::<SampledSubgraph, ()>::with_gather(
                star(4),
                config(&[2], Some(1)),
                options(1, 3),
                |nodes| {
                    assert_ne!(nodes[0], 1, "bad node");
                    Ok(())
                },
            )
            .unwrap();
            thread::scope(|s| {
                let consumers = [(); 3].map(|()| {
                    s.spawn(|| {
                        loop {
                            match loader.next_batch() {
                                Ok(Some(_)) => {}
                                Ok(None) => panic!("a fault is not a clean end"),
                                Err(e) => return e.to_string(),
                            }
                        }
                    })
                });
                submit(&loader, 0, &[0]).unwrap();
                submit(&loader, 1, &[1]).unwrap();
                for consumer in consumers {
                    let message = consumer.join().unwrap();
                    assert!(message.contains("bad node"), "got: {message}");
                }
            });
            loader.shutdown();
            assert!(loader.next_batch().is_err());
            assert!(matches!(
                submit(&loader, 2, &[0]),
                Err(SubmitError::WorkerExited { message }) if message.contains("bad node")
            ));
        }
    }

    /// A sampling error stops the stream with its reason.
    #[test]
    fn a_sampling_error_reaches_the_consumer() {
        // As a file loaded without full validation can hold.
        let graph = Graph::from_owned_parts(
            vec![0, 2, 2, 2],
            vec![1, 2],
            Some(vec![1.0, f32::NAN]),
            None,
            GraphValidationMode::OffsetsOnly,
        )
        .unwrap();
        let weighted = SamplingConfig {
            draw: Draw::Weighted {
                replace: true,
                max_degree: None,
            },
            ..config(&[2], Some(1))
        };
        let loader = NeighborLoader::new(Arc::new(graph), weighted, options(1, 1)).unwrap();
        submit(&loader, 0, &[0]).unwrap();
        let error = loader.next_batch().unwrap_err().to_string();
        assert!(error.contains("edge weights of node 0"), "got: {error}");
    }

    fn feature_file(rows: usize, dim: usize) -> (NamedTempFile, Vec<f32>) {
        let file = NamedTempFile::new().unwrap();
        let features: Vec<f32> = (0..rows * dim).map(|v| v as f32).collect();
        crate::features::save_features(file.path(), features.clone(), rows, dim).unwrap();
        (file, features)
    }

    #[test]
    fn features_match_their_nodes() {
        let (file, features) = feature_file(301, 2);
        for threads in [1, 4] {
            let loader = NeighborLoader::with_features(
                star(300),
                config(&[30], Some(4)),
                file.path(),
                options(2, threads),
            )
            .unwrap();
            for i in 0..12 {
                submit(&loader, i, &[(i % 5) as u32]).unwrap();
            }
            for i in 0..12 {
                let batch = loader.next_batch().unwrap().unwrap();
                assert_eq!(batch.batch_idx, i);
                let nodes = &batch.subgraph.nodes;
                let want: Vec<f32> = nodes
                    .iter()
                    .flat_map(|&n| [features[n as usize * 2], features[n as usize * 2 + 1]])
                    .collect();
                assert_eq!(batch.features.unwrap(), want);
            }
        }
    }

    /// A feature file for another graph is refused up front, whether it is
    /// short or long.
    #[test]
    fn feature_rows_must_match_the_graph() {
        for rows in [4, 6] {
            let (file, _) = feature_file(rows, 3);
            let built = NeighborLoader::with_features(
                star(4),
                config(&[2], None),
                file.path(),
                LoaderOptions::default(),
            );
            assert!(matches!(
                built.err(),
                Some(BuildError::FeatureRows { num_nodes: 5, .. })
            ));
        }
    }

    /// One batch's failed gather is reported in its place; the rest arrive.
    #[test]
    fn a_failed_gather_loses_only_its_batch() {
        let loader = Loader::<SampledSubgraph, usize>::with_gather(
            star(4),
            config(&[2], Some(1)),
            options(2, 2),
            |nodes| {
                anyhow::ensure!(nodes[0] != 1, "unreadable row");
                Ok(nodes.len())
            },
        )
        .unwrap();
        for i in 0..3 {
            submit(&loader, i, &[i as u32]).unwrap();
        }
        assert_eq!(loader.next_batch().unwrap().unwrap().features, Some(3));
        assert!(matches!(
            loader.next_batch(),
            Err(PrefetchError::FeatureLoad { batch_idx: 1, source })
                if source.to_string().contains("unreadable row")
        ));
        assert_eq!(loader.next_batch().unwrap().unwrap().batch_idx, 2);
    }

    #[test]
    fn seeds_and_configs_that_do_not_fit_are_refused() {
        let loader =
            NeighborLoader::new(star(4), config(&[2], None), LoaderOptions::default()).unwrap();
        let foreign = Seeds::new(vec![7], 10).unwrap();
        assert_eq!(
            loader.submit(0, foreign),
            Err(SubmitError::Seeds(SampleError::SeedsExceedGraph {
                checked_against: 10,
                num_nodes: 5
            }))
        );
        // The loader stays usable after refusing a batch.
        submit(&loader, 1, &[4]).unwrap();
        assert_eq!(loader.next_batch().unwrap().unwrap().batch_idx, 1);

        let weighted = SamplingConfig {
            draw: Draw::Weighted {
                replace: false,
                max_degree: None,
            },
            ..Default::default()
        };
        assert!(matches!(
            NeighborLoader::new(star(4), weighted, LoaderOptions::default()).err(),
            Some(BuildError::Config(SamplerConfigError::WeightsMissing))
        ));
    }

    /// A forked child gets an error instead of waiting on threads that only
    /// exist in its parent, and dropping the loader there returns.
    #[test]
    fn a_forked_child_is_told_so() {
        let loader =
            NeighborLoader::new(star(4), config(&[2], None), LoaderOptions::default()).unwrap();
        submit(&loader, 0, &[0]).unwrap();
        // SAFETY: the child only runs the calls under test and leaves with
        // `_exit`, never returning into the harness.
        let child = unsafe { libc::fork() };
        if child == 0 {
            let told = matches!(loader.next_batch(), Err(PrefetchError::Forked))
                && submit(&loader, 1, &[0]) == Err(SubmitError::Forked);
            drop(loader);
            // SAFETY: ends the child without running the parent's atexit
            // handlers.
            unsafe { libc::_exit(i32::from(!told)) };
        }
        assert!(child > 0);
        let mut status = 0;
        // SAFETY: `child` is this process's own child and `status` a valid
        // out-pointer.
        unsafe { libc::waitpid(child, &mut status, 0) };
        assert!(libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0);
        assert_eq!(loader.next_batch().unwrap().unwrap().batch_idx, 0);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn nvme_loader_matches_the_in_memory_loader() {
        let mut edges: Vec<(NodeId, NodeId)> = (1..=300u32).map(|leaf| (0, leaf)).collect();
        edges.extend((1..300u32).map(|n| (n, n + 1)));
        let graph = Graph::from_edges(301, &edges, None).unwrap();
        let graph_file = NamedTempFile::new().unwrap();
        crate::internal::mmap::save_graph(&graph, graph_file.path()).unwrap();
        let (feature_file, _) = feature_file(301, 2);

        let config = config(&[5, 2], Some(1));
        let options = options(2, 1);
        let disk = NeighborLoader::with_features_nvme(
            graph_file.path(),
            config.clone(),
            feature_file.path(),
            options,
        )
        .unwrap();
        let memory =
            NeighborLoader::with_features(Arc::new(graph), config, feature_file.path(), options)
                .unwrap();
        assert_eq!(disk.num_nodes(), 301);
        for i in 0..4 {
            submit(&disk, i, &[0, 7]).unwrap();
            submit(&memory, i, &[0, 7]).unwrap();
        }
        for _ in 0..4 {
            let from_disk = match disk.next_batch() {
                Ok(batch) => batch.unwrap(),
                Err(e) => {
                    eprintln!("io_uring unavailable ({e}); skipping");
                    return;
                }
            };
            let from_memory = memory.next_batch().unwrap().unwrap();
            assert_eq!(from_disk.subgraph.nodes, from_memory.subgraph.nodes);
            assert_eq!(from_disk.subgraph.edge_ids, from_memory.subgraph.edge_ids);
            assert_eq!(from_disk.features, from_memory.features);
        }
    }
}
