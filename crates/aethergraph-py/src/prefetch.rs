//! PyO3 bindings for the prefetching loaders.

use aethergraph_core::metrics::PrefetchSummary;
use aethergraph_core::{
    BuildError, LoadedBatch, Loader, LoaderOptions, PrefetchError, PrefetchWork, SubmitError,
};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::task::Poll;
use std::time::Duration;

use crate::compute;
use crate::error::sampling_error;
use crate::graph::PyCsrGraph;
use crate::sampler::{
    PreparedSubgraph, PySampledSubgraph, PySamplingConfig, config_error, extract_timed_seeds,
};

/// Return type of [`PyNeighborLoader::next_with_features`].
///
/// `Some((subgraph, Some(features)))` — both subgraph and features available.
/// `Some((subgraph, None))` — loader has no feature column attached.
/// `None` — the loader was shut down.
pub type NextWithFeaturesResult<'py> =
    Option<(PySampledSubgraph, Option<Bound<'py, PyArray2<f32>>>)>;

/// Return type of [`PyNeighborLoader::next_batch`]: the batch's `batch_idx`
/// ahead of the [`NextWithFeaturesResult`] pair.
pub type NextBatchResult<'py> =
    Option<(usize, PySampledSubgraph, Option<Bound<'py, PyArray2<f32>>>)>;

/// How often a blocked call looks for a pending Python signal.
const SIGNAL_POLL: Duration = Duration::from_millis(100);

/// Parse Python's pool sizing, where 0 sampler threads means 1.
pub fn loader_options(prefetch_depth: usize, sampler_threads: usize) -> PyResult<LoaderOptions> {
    Ok(LoaderOptions {
        prefetch_depth: NonZeroUsize::new(prefetch_depth)
            .ok_or_else(|| PyValueError::new_err("prefetch_depth must be >= 1, got 0"))?,
        sampler_threads: NonZeroUsize::new(sampler_threads).unwrap_or(NonZeroUsize::MIN),
    })
}

/// A config the graph or file cannot satisfy is a `ValueError`; anything else
/// is `other`.
pub fn build_error(e: BuildError, other: impl FnOnce(String) -> PyErr) -> PyErr {
    match e {
        BuildError::Config(e) => config_error(e),
        BuildError::Unsupported(_)
        | BuildError::UnknownSeedType { .. }
        | BuildError::FeatureRows { .. } => PyValueError::new_err(e.to_string()),
        BuildError::Features(_) | BuildError::Graph(_) | BuildError::Spawn(_) => {
            other(e.to_string())
        }
    }
}

fn prefetch_error(e: PrefetchError) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn submit_error(e: SubmitError) -> PyErr {
    sampling_error(format!("Submit failed: {e}"))
}

/// Queue a batch, waiting for room with the GIL released and handling
/// signals meanwhile.
pub fn submit<S: Send, F: Send>(
    py: Python<'_>,
    loader: &Loader<S, F>,
    work: PrefetchWork,
) -> PyResult<()> {
    let mut pending = Some(work);
    while let Some(work) = pending {
        pending = py
            .detach(|| loader.submit_within(work, SIGNAL_POLL))
            .map_err(submit_error)?;
        if pending.is_some() {
            py.check_signals()?;
        }
    }
    Ok(())
}

/// Take the next batch, waiting with the GIL released and handling signals
/// meanwhile. `None` once the loader is shut down.
pub fn next<S: Send, F: Send>(
    py: Python<'_>,
    loader: &Loader<S, F>,
) -> PyResult<Option<LoadedBatch<S, F>>> {
    loop {
        match py.detach(|| loader.next_within(SIGNAL_POLL)) {
            Ok(Poll::Ready(batch)) => return Ok(batch),
            Ok(Poll::Pending) => py.check_signals()?,
            Err(e) => return Err(prefetch_error(e)),
        }
    }
}

/// Snapshot of a loader's counters at the moment `.stats()` was called.
#[pyclass(name = "PrefetchStats", frozen)]
pub struct PyPrefetchStats {
    pub(crate) inner: PrefetchSummary,
}

impl PyPrefetchStats {
    pub(crate) fn snapshot(stats: &aethergraph_core::PrefetchStats) -> Self {
        Self {
            inner: stats.into(),
        }
    }
}

#[pymethods]
impl PyPrefetchStats {
    /// Number of batches delivered without waiting.
    #[getter]
    fn hits(&self) -> u64 {
        self.inner.hits
    }

    /// Number of batches the consumer had to wait for.
    #[getter]
    fn misses(&self) -> u64 {
        self.inner.misses
    }

    /// Total batches delivered.
    #[getter]
    fn total(&self) -> u64 {
        self.inner.total()
    }

    /// Hit rate (0.0 to 1.0).
    #[getter]
    fn hit_rate(&self) -> f64 {
        self.inner.hit_rate()
    }

    /// Cumulative nanoseconds the prefetch workers spent sampling.
    #[getter]
    fn sample_time_ns(&self) -> u64 {
        self.inner.sample_time_ns
    }

    /// Cumulative nanoseconds the prefetch workers spent loading features.
    #[getter]
    fn feature_load_time_ns(&self) -> u64 {
        self.inner.feature_load_time_ns
    }

    fn __repr__(&self) -> String {
        format!(
            "PrefetchStats(hits={}, misses={}, hit_rate={:.1}%)",
            self.inner.hits,
            self.inner.misses,
            self.hit_rate() * 100.0
        )
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let dict = PyDict::new(py);
        dict.set_item("hits", self.hits())?;
        dict.set_item("misses", self.misses())?;
        dict.set_item("total", self.total())?;
        dict.set_item("hit_rate", self.hit_rate())?;
        dict.set_item("sample_time_ns", self.sample_time_ns())?;
        dict.set_item("feature_load_time_ns", self.feature_load_time_ns())?;
        Ok(dict.into())
    }
}

/// The loader behind a [`PyNeighborLoader`], by where features land.
enum Backend {
    Host(Loader<PreparedSubgraph>),
    /// Features land in VRAM over RDMA.
    #[cfg(all(target_os = "linux", feature = "gpudirect"))]
    Gpu(Loader<PreparedSubgraph, aether_stream::rdma::gather::OwnedGpuFeatures>),
}

/// Evaluate `$body` with `$loader` bound to whichever loader `$backend` holds.
macro_rules! with_loader {
    ($backend:expr, $loader:ident => $body:expr) => {
        match &$backend {
            Backend::Host($loader) => $body,
            #[cfg(all(target_os = "linux", feature = "gpudirect"))]
            Backend::Gpu($loader) => $body,
        }
    };
}

/// Prefetching neighbor sampler for pipelined GNN training.
///
/// A pool of Rust threads samples batches ahead of time — and reads their
/// features, when the loader has any — so the training loop finds them
/// ready. Batches come back in submission order, whatever the pool size.
///
/// Every method is safe to call from any thread at any time: `shutdown()`
/// (or leaving a `with` block) from one thread wakes others blocked in
/// `submit()` or `next()`. Blocked calls respond to Ctrl-C.
///
/// Args:
///     graph: Graph to sample from
///     config: SamplingConfig with num_neighbors, replace, seed parameters
///     prefetch_depth: Number of batches to keep ready (default: 2)
///
/// Example (sampling only):
///     >>> prefetcher = NeighborLoader(graph, config, prefetch_depth=3)
///     >>> for i, batch in enumerate(batches):
///     ...     prefetcher.submit(i, batch)
///     >>> for _ in range(len(batches)):
///     ...     subgraph = prefetcher.next()  # Already ready!
///     ...     train(subgraph)
///
/// Example (sampling + features):
///     >>> prefetcher = NeighborLoader.with_features(graph, config, "features.bin", prefetch_depth=3)
///     >>> for i, batch in enumerate(batches):
///     ...     prefetcher.submit(i, batch)
///     >>> for _ in range(len(batches)):
///     ...     subgraph, features = prefetcher.next_with_features()  # Both ready!
///     ...     train(subgraph, features)
#[pyclass(name = "NeighborLoader", frozen)]
pub struct PyNeighborLoader {
    backend: Backend,
    /// Width of the feature rows this loader reads, if it reads any.
    feature_dim: Option<usize>,
}

impl From<Loader<PreparedSubgraph>> for PyNeighborLoader {
    fn from(loader: Loader<PreparedSubgraph>) -> Self {
        Self {
            feature_dim: loader.feature_dim(),
            backend: Backend::Host(loader),
        }
    }
}

#[pymethods]
impl PyNeighborLoader {
    /// Create a new prefetching sampler (sampling only, no features).
    ///
    /// Args:
    ///     graph: Graph to sample from
    ///     config: SamplingConfig for sampling parameters
    ///     prefetch_depth: Number of batches to prefetch ahead (default: 2)
    ///     sampler_threads: Sampler worker threads pulling from the shared
    ///         work queue (default: 1)
    ///
    /// Raises:
    ///     ValueError: `prefetch_depth` is 0, or the graph lacks the weights
    ///         or timestamps the config needs.
    #[new]
    #[pyo3(signature = (graph, config, prefetch_depth=2, sampler_threads=1))]
    fn new(
        py: Python<'_>,
        graph: &PyCsrGraph,
        config: &PySamplingConfig,
        prefetch_depth: usize,
        sampler_threads: usize,
    ) -> PyResult<Self> {
        let (graph, config) = (graph.inner_arc(), config.inner().clone());
        let options = loader_options(prefetch_depth, sampler_threads)?;
        let loader = compute(py, || Loader::new(graph, config, options)).map_err(|e| {
            build_error(e, |e| {
                PyRuntimeError::new_err(format!("Failed to create NeighborLoader: {e}"))
            })
        })?;
        Ok(loader.into())
    }

    /// Create a prefetching sampler that also loads features.
    ///
    /// The workers read each batch's feature rows after sampling it: through
    /// io_uring for a file larger than half of memory (Linux), from the mapped
    /// file otherwise.
    ///
    /// Args:
    ///     graph: Graph to sample from
    ///     config: SamplingConfig for sampling parameters
    ///     feature_path: Path to feature file (AETHFEAT format), one row per
    ///         graph node
    ///     prefetch_depth: Number of batches to prefetch ahead (default: 2)
    ///     sampler_threads: Sampler worker threads (default: 1); one more
    ///         runs so that sampling overlaps feature reads
    ///
    /// Returns:
    ///     NeighborLoader configured to load features
    ///
    /// Raises:
    ///     ValueError: As for `NeighborLoader()`, or the file's row count is
    ///         not the graph's node count.
    ///     SamplingError: The feature file cannot be loaded.
    #[staticmethod]
    #[pyo3(signature = (graph, config, feature_path, prefetch_depth=2, sampler_threads=1))]
    fn with_features(
        py: Python<'_>,
        graph: &PyCsrGraph,
        config: &PySamplingConfig,
        feature_path: PathBuf,
        prefetch_depth: usize,
        sampler_threads: usize,
    ) -> PyResult<Self> {
        let (graph, config) = (graph.inner_arc(), config.inner().clone());
        let options = loader_options(prefetch_depth, sampler_threads)?;
        let loader = compute(py, || {
            Loader::with_features(graph, config, &feature_path, options)
        })
        .map_err(|e| {
            build_error(e, |e| {
                sampling_error(format!("Failed to create prefetcher with features: {e}"))
            })
        })?;
        Ok(loader.into())
    }

    /// Create a prefetching sampler for NVMe-backed graphs (Linux only).
    ///
    /// Uses io_uring for graph topology reads: the header and offsets are
    /// read and validated here, and each batch reads only the neighbor
    /// entries it samples. Ideal for graphs that don't fit in RAM.
    ///
    /// The file holds only topology, so configs that set weighted,
    /// temporal_strategy, disjoint, or subgraph_type="induced" are rejected.
    /// A given seed draws the same subgraphs as an in-memory loader.
    ///
    /// Args:
    ///     graph_path: Path to binary graph file (AETHGRAPH format)
    ///     config: SamplingConfig for sampling parameters
    ///     prefetch_depth: Number of batches to prefetch ahead (default: 2)
    ///
    /// Returns:
    ///     NeighborLoader that reads graph topology via io_uring
    ///
    /// Raises:
    ///     OSError: Not on Linux, or the graph file is invalid
    ///     ValueError: The config sets an option this path does not support
    ///
    /// Example:
    ///     >>> # Linux only - for TB-scale graphs
    ///     >>> prefetcher = NeighborLoader.new_nvme("large_graph.bin", config, prefetch_depth=3)
    ///     >>> for i, batch in enumerate(batches):
    ///     ...     prefetcher.submit(i, batch)
    ///     >>> for _ in range(len(batches)):
    ///     ...     subgraph = prefetcher.next()  # Graph edges read via io_uring!
    #[staticmethod]
    #[pyo3(signature = (graph_path, config, prefetch_depth=2))]
    fn new_nvme(
        py: Python<'_>,
        graph_path: PathBuf,
        config: &PySamplingConfig,
        prefetch_depth: usize,
    ) -> PyResult<Self> {
        nvme::open(py, graph_path, config, None, prefetch_depth)
    }

    /// `new_nvme()`, with features from an AETHFEAT file (Linux only).
    ///
    /// Args:
    ///     graph_path: Path to binary graph file (AETHGRAPH format)
    ///     config: SamplingConfig for sampling parameters
    ///     feature_path: Path to feature file, one row per graph node
    ///     prefetch_depth: Number of batches to prefetch ahead (default: 2)
    ///
    /// Raises:
    ///     OSError: Not on Linux, or a file is invalid
    ///     ValueError: As for `new_nvme()`, or the feature file's row count
    ///         is not the graph's node count
    #[staticmethod]
    #[pyo3(signature = (graph_path, config, feature_path, prefetch_depth=2))]
    fn with_features_nvme(
        py: Python<'_>,
        graph_path: PathBuf,
        config: &PySamplingConfig,
        feature_path: PathBuf,
        prefetch_depth: usize,
    ) -> PyResult<Self> {
        nvme::open(py, graph_path, config, Some(feature_path), prefetch_depth)
    }

    /// Submit a batch to be sampled.
    ///
    /// `batch_idx` is caller bookkeeping: it comes back with the result from
    /// `next_batch()`, and any value is accepted, repeats and gaps included.
    /// Results come back in submission order, so one loader serves any
    /// number of epochs.
    ///
    /// Blocks (with the GIL released) when the pipeline is full, until the
    /// consumer drains a result — so interleave `submit()` with `next()`, or
    /// submit from a separate thread. A `shutdown()` from another thread
    /// unblocks it, as does Ctrl-C.
    ///
    /// Args:
    ///     batch_idx: Caller-chosen index for this batch, echoed back on the
    ///         result for bookkeeping.
    ///     seeds: Seed node IDs (numpy uint32, numpy int64, or `list[int]`),
    ///         each below `num_nodes`.
    ///     input_times: Per-seed time bounds (float64, one per seed) under
    ///         temporal sampling; None leaves every seed unbounded.
    ///
    /// Raises:
    ///     SamplingError: A seed is out of range, `input_times` does not fit
    ///         the seeds or the config, or the loader was shut down or a
    ///         worker failed.
    #[pyo3(signature = (batch_idx, seeds, input_times=None))]
    fn submit(
        &self,
        py: Python<'_>,
        batch_idx: usize,
        seeds: &Bound<'_, PyAny>,
        input_times: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<()> {
        with_loader!(self.backend, loader => {
            let seeds = extract_timed_seeds(seeds, input_times, loader.num_nodes())?;
            submit(py, loader, PrefetchWork { batch_idx, seeds })
        })
    }

    /// Submit all batches for an epoch, indexed from 0.
    ///
    /// Each submission can block when the pipeline is full (see `submit()`),
    /// so call this from a separate thread unless a consumer is draining
    /// results concurrently.
    ///
    /// Args:
    ///     batches: List of seed arrays, one per batch
    fn submit_epoch(&self, py: Python<'_>, batches: Vec<Bound<'_, PyAny>>) -> PyResult<()> {
        for (idx, seeds) in batches.iter().enumerate() {
            self.submit(py, idx, seeds, None)?;
        }
        Ok(())
    }

    /// Get the next sampled subgraph, waiting for it as long as the workers
    /// live.
    ///
    /// Returns:
    ///     SampledSubgraph: The next prefetched subgraph
    ///     None: Only after `shutdown()`
    ///
    /// Raises:
    ///     RuntimeError: A prefetch worker failed.
    fn next(&self, py: Python<'_>) -> PyResult<Option<PySampledSubgraph>> {
        with_loader!(self.backend, loader => next(py, loader)?.map(|b| b.subgraph))
            .map(|prepared| PySampledSubgraph::from_prepared(py, prepared))
            .transpose()
    }

    /// Try to get the next subgraph without blocking.
    ///
    /// Returns:
    ///     SampledSubgraph: If a batch is immediately available
    ///     None: If no batch is ready yet, or after `shutdown()`
    ///
    /// Raises:
    ///     RuntimeError: A prefetch worker failed.
    fn try_next(&self, py: Python<'_>) -> PyResult<Option<PySampledSubgraph>> {
        with_loader!(self.backend, loader => py
            .detach(|| loader.try_next_batch())
            .map_err(prefetch_error)?
            .map(|b| b.subgraph))
        .map(|prepared| PySampledSubgraph::from_prepared(py, prepared))
        .transpose()
    }

    /// Get next subgraph with features (blocking).
    ///
    /// Use this when the prefetcher was created with `with_features()`.
    /// Returns both the subgraph and features as numpy arrays.
    ///
    /// Returns:
    ///     tuple: (SampledSubgraph, features) where features is a 2D numpy array
    ///            of shape (num_nodes, feature_dim), or None if no features loaded
    ///     None: Only after `shutdown()`
    ///
    /// Raises:
    ///     RuntimeError: A prefetch worker failed, or loading this batch's
    ///         features failed.
    fn next_with_features<'py>(&self, py: Python<'py>) -> PyResult<NextWithFeaturesResult<'py>> {
        Ok(self
            .next_batch(py)?
            .map(|(_, subgraph, features)| (subgraph, features)))
    }

    /// Get the next batch with its `batch_idx` and features (blocking).
    ///
    /// Returns:
    ///     tuple: (batch_idx, SampledSubgraph, features) — `batch_idx` as
    ///         passed to `submit()`, features as in `next_with_features()`
    ///     None: Only after `shutdown()`
    ///
    /// Raises:
    ///     RuntimeError: A prefetch worker failed, loading this batch's
    ///         features failed, or features go to a GPU (`next_batch_gpu()`).
    fn next_batch<'py>(&self, py: Python<'py>) -> PyResult<NextBatchResult<'py>> {
        // Irrefutable in builds without the RDMA backend.
        #[allow(irrefutable_let_patterns)]
        let Backend::Host(loader) = &self.backend else {
            return Err(PyRuntimeError::new_err(
                "this loader's features are in VRAM; use next_batch_gpu()",
            ));
        };
        let Some(batch) = next(py, loader)? else {
            return Ok(None);
        };
        let num_nodes = batch.subgraph.num_nodes();
        let features = batch
            .features
            .zip(self.feature_dim)
            .map(|(rows, dim)| {
                PyArray1::from_vec(py, rows)
                    .reshape([num_nodes, dim])
                    .map_err(|e| sampling_error(format!("Failed to reshape features: {e}")))
            })
            .transpose()?;
        let subgraph = PySampledSubgraph::from_prepared(py, batch.subgraph)?;
        Ok(Some((batch.batch_idx, subgraph, features)))
    }

    /// Create a prefetcher that gathers features via GPUDirect RDMA.
    ///
    /// The workers land each batch's features directly in VRAM — never
    /// touching the CPU — ahead of the consumer, so up to `prefetch_depth`
    /// batches of features plus one per worker occupy VRAM at a time.
    /// Use `next_batch_gpu()` to get DLPack capsules that
    /// `torch.from_dlpack()` converts to CUDA tensors (zero-copy).
    ///
    /// Args:
    ///     graph: Graph to sample from
    ///     config: SamplingConfig for sampling parameters
    ///     server_addr: RDMA control plane address ("host:port")
    ///     gpu_id: CUDA device ordinal (default: 0)
    ///     max_batch_nodes: Expected nodes per subgraph (default: 65536); a
    ///         larger batch grows the buffers once
    ///     prefetch_depth: Number of batches to prefetch ahead (default: 2)
    ///     gid_index: Local GID-table index for RoCEv2 (default: 1, the
    ///         typical IPv4-mapped GID on Linux; verify with `show_gids`)
    ///     sampler_threads: Sampler threads feeding the pipeline (default: 1)
    #[staticmethod]
    #[pyo3(signature = (graph, config, server_addr, gpu_id=0, max_batch_nodes=65536, prefetch_depth=2, gid_index=1, sampler_threads=1))]
    #[cfg(all(target_os = "linux", feature = "gpudirect"))]
    #[allow(clippy::too_many_arguments)]
    fn with_rdma_features(
        py: Python<'_>,
        graph: &PyCsrGraph,
        config: &PySamplingConfig,
        server_addr: &str,
        gpu_id: usize,
        max_batch_nodes: usize,
        prefetch_depth: usize,
        gid_index: u8,
        sampler_threads: usize,
    ) -> PyResult<Self> {
        let features = crate::rdma::PyRdmaFeatures::connect(
            py,
            server_addr,
            gpu_id,
            max_batch_nodes,
            gid_index,
        )?;
        Self::with_rdma(
            py,
            graph,
            config,
            &features,
            prefetch_depth,
            sampler_threads,
        )
    }

    /// Create a prefetcher that gathers features over an open
    /// `RdmaFeatures` connection.
    ///
    /// One connection serves any number of loaders, one after another or at
    /// once, over any graph its table covers.
    ///
    /// Args:
    ///     graph: Graph to sample from
    ///     config: SamplingConfig for sampling parameters
    ///     features: The connection to gather over
    ///     prefetch_depth: Number of batches to prefetch ahead (default: 2)
    ///     sampler_threads: Sampler threads feeding the pipeline (default: 1)
    ///
    /// Raises:
    ///     ValueError: As for `NeighborLoader()`, or the feature table lacks
    ///         rows for some of the graph's nodes.
    #[staticmethod]
    #[pyo3(signature = (graph, config, features, prefetch_depth=2, sampler_threads=1))]
    #[cfg(all(target_os = "linux", feature = "gpudirect"))]
    fn with_rdma(
        py: Python<'_>,
        graph: &PyCsrGraph,
        config: &PySamplingConfig,
        features: &crate::rdma::PyRdmaFeatures,
        prefetch_depth: usize,
        sampler_threads: usize,
    ) -> PyResult<Self> {
        let (graph, config) = (graph.inner_arc(), config.inner().clone());
        let options = loader_options(prefetch_depth, sampler_threads)?;
        let gather = features.gather_for(py, graph.num_nodes())?;
        let loader =
            compute(py, || Loader::with_gather(graph, config, options, gather)).map_err(|e| {
                build_error(e, |e| {
                    PyRuntimeError::new_err(format!("Failed to create NeighborLoader: {e}"))
                })
            })?;
        Ok(Self {
            backend: Backend::Gpu(loader),
            feature_dim: Some(features.feature_dim()),
        })
    }

    /// Get the next batch with GPU features (RDMA path, blocking).
    ///
    /// Returns (batch_idx, SampledSubgraph, PyCapsule) where the capsule is a
    /// DLPack managed tensor owning its VRAM — the buffer stays valid for the
    /// consuming tensor's whole lifetime, independent of later gathers or the
    /// loader itself. Use `torch.from_dlpack(capsule)` in Python.
    ///
    /// Returns None only after `shutdown()`.
    ///
    /// Raises:
    ///     RuntimeError: A prefetch worker failed, or the RDMA gather failed.
    #[cfg(all(target_os = "linux", feature = "gpudirect"))]
    fn next_batch_gpu(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<(usize, PySampledSubgraph, Py<PyAny>)>> {
        let Backend::Gpu(loader) = &self.backend else {
            return Err(sampling_error(
                "Not an RDMA-enabled loader. Use with_rdma_features().",
            ));
        };
        let Some(batch) = next(py, loader)? else {
            return Ok(None);
        };
        let features = batch
            .features
            .ok_or_else(|| sampling_error("the RDMA gather returned no features"))?;
        let subgraph = PySampledSubgraph::from_prepared(py, batch.subgraph)?;
        // The capsule takes ownership of the gathered buffer, so the
        // tensor's VRAM lives until its consumer drops it.
        let capsule = crate::dlpack::create_dlpack_capsule(py, features)?;
        Ok(Some((batch.batch_idx, subgraph, capsule)))
    }

    /// Get feature dimension (if loading features).
    #[getter]
    fn feature_dim(&self) -> Option<usize> {
        self.feature_dim
    }

    /// Check if this prefetcher loads features.
    #[getter]
    fn has_features(&self) -> bool {
        self.feature_dim.is_some()
    }

    /// Node count of the sampled graph; seeds must lie below it.
    #[getter]
    fn num_nodes(&self) -> usize {
        with_loader!(self.backend, loader => loader.num_nodes())
    }

    /// Get current prefetch statistics.
    ///
    /// Returns:
    ///     PrefetchStats: Statistics about hit rate, misses, etc.
    fn stats(&self) -> PyPrefetchStats {
        with_loader!(self.backend, loader => PyPrefetchStats::snapshot(loader.stats()))
    }

    /// Get the prefetch depth.
    #[getter]
    fn prefetch_depth(&self) -> usize {
        with_loader!(self.backend, loader => loader.prefetch_depth())
    }

    /// Shut the pipeline down and join its threads.
    ///
    /// Safe to call from any thread, and more than once: threads blocked in
    /// `submit()` or `next()` return promptly. Called automatically when the
    /// object is garbage collected.
    fn shutdown(&self, py: Python<'_>) {
        with_loader!(self.backend, loader => py.detach(|| loader.shutdown()));
    }

    fn __repr__(&self) -> String {
        // Called on every `print()` and inside debuggers, so live stats stay
        // out of it.
        format!(
            "NeighborLoader(prefetch_depth={}, has_features={})",
            self.prefetch_depth(),
            self.has_features()
        )
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __exit__(
        &self,
        py: Python<'_>,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) {
        self.shutdown(py);
    }
}

mod nvme {
    use super::{PathBuf, PyNeighborLoader, PyOSError, PyResult, PySamplingConfig, Python};

    #[cfg(target_os = "linux")]
    pub(super) fn open(
        py: Python<'_>,
        graph_path: PathBuf,
        config: &PySamplingConfig,
        feature_path: Option<PathBuf>,
        prefetch_depth: usize,
    ) -> PyResult<PyNeighborLoader> {
        use aethergraph_core::Loader;

        let config = config.inner().clone();
        let options = super::loader_options(prefetch_depth, 1)?;
        // Reading the offsets array can take a while on a large graph.
        crate::compute(py, || match feature_path {
            None => Loader::new_nvme(&graph_path, config, options),
            Some(features) => Loader::with_features_nvme(&graph_path, config, features, options),
        })
        .map(PyNeighborLoader::from)
        .map_err(|e| {
            super::build_error(e, |e| {
                PyOSError::new_err(format!("Failed to open NVMe graph: {e}"))
            })
        })
    }

    #[cfg(not(target_os = "linux"))]
    pub(super) fn open(
        _py: Python<'_>,
        _graph_path: PathBuf,
        _config: &PySamplingConfig,
        _feature_path: Option<PathBuf>,
        _prefetch_depth: usize,
    ) -> PyResult<PyNeighborLoader> {
        Err(PyOSError::new_err(
            "NVMe graph sampling requires Linux with io_uring support. \
             On macOS/Windows, use in-memory graphs with NeighborLoader() instead.",
        ))
    }
}
