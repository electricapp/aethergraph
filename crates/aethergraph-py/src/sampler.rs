use aethergraph_core::{
    ALL_NEIGHBORS, Draw, Graph, HopCounts, NeighborSampler, NodeId, ParallelBatchSampler,
    SampledSubgraph, SamplingConfig, SamplingTelemetry, Seeds, SubgraphType, TemporalStrategy,
};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::OnceLock;

use crate::compute;
use crate::error::{arrow_conversion_error, copy_array1, sampling_error};
use crate::graph::PyCsrGraph;

/// Lightweight telemetry for sampling operations.
///
/// Thread-safe, lock-free metrics collection with zero overhead.
/// Call `summary()` to get current metrics on-demand.
#[pyclass(name = "SamplingTelemetry", from_py_object)]
#[derive(Clone)]
pub struct PySamplingTelemetry {
    pub(crate) inner: Arc<SamplingTelemetry>,
}

#[pymethods]
impl PySamplingTelemetry {
    /// Create a new telemetry collector.
    #[new]
    fn new() -> Self {
        Self {
            inner: Arc::new(SamplingTelemetry::new()),
        }
    }

    /// Get a summary of current metrics.
    ///
    /// Returns:
    ///     dict: Dictionary with keys:
    ///         - total_samples: Total sampling operations
    ///         - hub_nodes_capped: Rows a draw capped at `max_degree`
    ///         - total_nodes_sampled: Total nodes across all operations
    ///         - total_edges_sampled: Total edges across all operations
    ///         - avg_latency_us: Average latency in microseconds
    fn summary(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let summary = self.inner.summary();
        let dict = PyDict::new(py);
        dict.set_item("total_samples", summary.total_samples)?;
        dict.set_item("hub_nodes_capped", summary.hub_nodes_capped)?;
        dict.set_item("total_nodes_sampled", summary.total_nodes_sampled)?;
        dict.set_item("total_edges_sampled", summary.total_edges_sampled)?;
        dict.set_item("avg_latency_us", summary.avg_latency_us)?;
        Ok(dict.into())
    }

    /// Reset all counters to zero.
    fn reset(&self) {
        self.inner.reset();
    }

    fn __repr__(&self) -> String {
        let summary = self.inner.summary();
        format!(
            "SamplingTelemetry(samples={}, hub_nodes={}, avg_latency={}µs)",
            summary.total_samples, summary.hub_nodes_capped, summary.avg_latency_us
        )
    }

    fn __str__(&self) -> String {
        self.inner.summary().to_string()
    }
}

/// Parse per-hop neighbor counts, where -1 takes every neighbor.
pub fn parse_fanout(num_neighbors: &[i64]) -> PyResult<Vec<usize>> {
    if num_neighbors.is_empty() {
        return Err(PyValueError::new_err(
            "num_neighbors must be a non-empty list",
        ));
    }
    num_neighbors
        .iter()
        .map(|&n| match n {
            -1 => Ok(ALL_NEIGHBORS),
            n => usize::try_from(n).map_err(|_| {
                PyValueError::new_err(format!(
                    "num_neighbors values must be non-negative, or -1 for all neighbors, \
                     got {num_neighbors:?}"
                ))
            }),
        })
        .collect()
}

/// The inverse of [`parse_fanout`].
pub fn fanout_to_py(fanout: &[usize]) -> Vec<i64> {
    fanout
        .iter()
        .map(|&n| if n == ALL_NEIGHBORS { -1 } else { n as i64 })
        .collect()
}

/// Python wrapper for SamplingConfig.
#[pyclass(name = "SamplingConfig", from_py_object)]
#[derive(Clone)]
pub struct PySamplingConfig {
    inner: SamplingConfig,
    /// As given: a plain uniform draw has no use for it.
    max_degree: Option<NonZeroUsize>,
    /// As given: sampling is always reproducible from its seed.
    deterministic: bool,
}

#[pymethods]
impl PySamplingConfig {
    /// Create a new sampling configuration.
    ///
    /// This constructor is the one runtime check for every field; the
    /// Python `aethergraph.SamplingConfig` dataclass builds one to validate.
    ///
    /// Args:
    ///     num_neighbors: List of neighbor counts to sample per hop (e.g., [25, 10] for 2-hop
    ///         sampling); -1 takes every neighbor once
    ///     replace: Whether to sample with replacement (default: False)
    ///     seed: Random seed for reproducibility (default: None for random)
    ///     max_degree: Degree above which a node counts as a hub (default:
    ///         None). Uniform draws never cap; weighted draws, and
    ///         uniform-temporal draws from rows not stored in time order,
    ///         consider `max_degree` random positions of a hub's row.
    ///     cumulative: Whether every hop re-expands all nodes seen so far
    ///         (default: False, PyG semantics: each hop expands only the
    ///         previous hop's new nodes). No edge is emitted by two hops
    ///         either way.
    ///     weighted: Whether to use edge weights for sampling (default: False)
    ///         When True, neighbors are sampled proportionally to their edge
    ///         weights; an edge of weight zero is never drawn.
    ///     subgraph_type: Type of subgraph to extract (default: "directional")
    ///         - "directional": Edges exactly as sampled
    ///         - "induced": Every graph edge between sampled nodes
    ///         - "bidirectional": Sampled edges plus reverses, each ordered pair once
    ///     track_edge_ids: Whether to track global edge IDs for e_id (default: True)
    ///     temporal_strategy: Temporal sampling strategy (default: None = disabled)
    ///         - "uniform": Sample uniformly from edges with timestamp < node time
    ///         - "last": Take the k most recent edges with timestamp < node time
    ///         As in PyG, temporal sampling is always disjoint.
    ///     disjoint: Whether to produce disjoint subgraphs per seed (default: False)
    ///         Each seed gets an isolated subgraph with no node dedup across seeds.
    ///     deterministic: Has no effect; a fixed `seed` already gives
    ///         bit-identical output at any thread count.
    ///     telemetry: Optional SamplingTelemetry for metrics collection (default: None)
    ///
    /// Raises:
    ///     ValueError: A value is out of range, or `temporal_strategy` is
    ///         combined with `weighted`, or "last" with `replace`.
    #[new]
    #[pyo3(signature = (num_neighbors, replace=false, seed=None, max_degree=None, cumulative=false, weighted=false, subgraph_type="directional", track_edge_ids=true, temporal_strategy=None, disjoint=false, deterministic=false, telemetry=None))]
    #[allow(clippy::too_many_arguments)] // Python API is explicit and mirrors documented kwargs.
    fn new(
        num_neighbors: Vec<i64>,
        replace: bool,
        seed: Option<u64>,
        max_degree: Option<i64>,
        cumulative: bool,
        weighted: bool,
        subgraph_type: &str,
        track_edge_ids: bool,
        temporal_strategy: Option<&str>,
        disjoint: bool,
        deterministic: bool,
        telemetry: Option<PySamplingTelemetry>,
    ) -> PyResult<Self> {
        let fanout = parse_fanout(&num_neighbors)?;
        let max_degree = max_degree
            .map(|given| {
                usize::try_from(given)
                    .ok()
                    .and_then(NonZeroUsize::new)
                    .ok_or_else(|| {
                        PyValueError::new_err(format!(
                            "max_degree must be > 0 if specified, got {given}"
                        ))
                    })
            })
            .transpose()?;
        let subgraph_type = match subgraph_type {
            "directional" => SubgraphType::Directional,
            "induced" => SubgraphType::Induced,
            "bidirectional" => SubgraphType::Bidirectional,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "Invalid subgraph_type '{subgraph_type}'. Must be 'directional', 'induced', or 'bidirectional'"
                )));
            }
        };
        let draw = match (temporal_strategy, weighted) {
            (None, false) => Draw::Uniform { replace },
            (None, true) => Draw::Weighted {
                replace,
                max_degree,
            },
            (Some(_), true) => {
                return Err(PyValueError::new_err(
                    "weighted and temporal_strategy cannot be combined: a temporal draw \
                     does not read edge weights",
                ));
            }
            (Some("uniform"), false) => Draw::Temporal(TemporalStrategy::Uniform {
                replace,
                max_degree,
            }),
            (Some("last"), false) if replace => {
                return Err(PyValueError::new_err(
                    "temporal_strategy 'last' takes the most recent edges and cannot sample \
                     with replacement",
                ));
            }
            (Some("last"), false) => Draw::Temporal(TemporalStrategy::Last),
            (Some(other), false) => {
                return Err(PyValueError::new_err(format!(
                    "Invalid temporal_strategy '{other}'. Must be 'uniform' or 'last'"
                )));
            }
        };

        Ok(Self {
            inner: SamplingConfig {
                fanout,
                draw,
                seed,
                cumulative,
                subgraph_type,
                track_edge_ids,
                disjoint,
                telemetry: telemetry.map(|t| t.inner),
            },
            max_degree,
            deterministic,
        })
    }

    /// The `deterministic` flag as given. It has no effect: a fixed `seed`
    /// already produces byte-identical output across runs, machines, and
    /// thread counts.
    #[getter]
    fn deterministic(&self) -> bool {
        self.deterministic
    }

    /// Neighbors per hop; -1 is every neighbor.
    #[getter]
    fn num_neighbors(&self) -> Vec<i64> {
        fanout_to_py(&self.inner.fanout)
    }

    /// Get the replace flag.
    #[getter]
    fn replace(&self) -> bool {
        match self.inner.draw {
            Draw::Uniform { replace }
            | Draw::Weighted { replace, .. }
            | Draw::Temporal(TemporalStrategy::Uniform { replace, .. }) => replace,
            Draw::Temporal(TemporalStrategy::Last) => false,
        }
    }

    /// Get the random seed.
    #[getter]
    fn seed(&self) -> Option<u64> {
        self.inner.seed
    }

    /// Get the max degree cap.
    #[getter]
    fn max_degree(&self) -> Option<usize> {
        self.max_degree.map(NonZeroUsize::get)
    }

    /// Get the cumulative sampling flag.
    #[getter]
    fn cumulative(&self) -> bool {
        self.inner.cumulative
    }

    /// Get the weighted sampling flag.
    #[getter]
    fn weighted(&self) -> bool {
        matches!(self.inner.draw, Draw::Weighted { .. })
    }

    /// Get the subgraph type.
    #[getter]
    fn subgraph_type(&self) -> &'static str {
        match self.inner.subgraph_type {
            SubgraphType::Directional => "directional",
            SubgraphType::Induced => "induced",
            SubgraphType::Bidirectional => "bidirectional",
        }
    }

    /// Get the track_edge_ids flag.
    #[getter]
    fn track_edge_ids(&self) -> bool {
        self.inner.track_edge_ids
    }

    /// Get the temporal strategy.
    #[getter]
    fn temporal_strategy(&self) -> Option<&'static str> {
        match self.inner.draw {
            Draw::Temporal(TemporalStrategy::Uniform { .. }) => Some("uniform"),
            Draw::Temporal(TemporalStrategy::Last) => Some("last"),
            Draw::Uniform { .. } | Draw::Weighted { .. } => None,
        }
    }

    /// Whether each seed gets its own subgraph: as asked for, or because
    /// the config is temporal.
    #[getter]
    fn disjoint(&self) -> bool {
        self.inner.isolates_seeds()
    }

    fn __repr__(&self) -> String {
        format!(
            "SamplingConfig(num_neighbors={:?}, replace={}, seed={:?}, max_degree={:?}, cumulative={}, weighted={}, subgraph_type={:?}, track_edge_ids={}, temporal_strategy={:?}, disjoint={})",
            self.num_neighbors(),
            self.replace(),
            self.inner.seed,
            self.max_degree(),
            self.inner.cumulative,
            self.weighted(),
            self.subgraph_type(),
            self.inner.track_edge_ids,
            self.temporal_strategy(),
            self.disjoint()
        )
    }
}

impl PySamplingConfig {
    /// Get a reference to the inner SamplingConfig (for use by other Rust modules).
    pub fn inner(&self) -> &SamplingConfig {
        &self.inner
    }
}

/// A sampled subgraph with every O(N + E) conversion already done: IDs
/// widened to `int64` (PyTorch's index dtype) and the local edge index laid
/// out in message-passing order.
///
/// Building one touches no Python state, so loader workers build it ahead of
/// the consumer; [`PySampledSubgraph::from_prepared`] then only wraps the
/// vectors, which `PyArray1::from_vec` does without copying.
pub struct PreparedSubgraph {
    nodes: Vec<i64>,
    seeds: Vec<i64>,
    seed_indices: Vec<i64>,
    edge_ids: Vec<i64>,
    /// `[2, num_edges]` row-major: sampled neighbors, then the nodes that
    /// sampled them.
    edge_index_local: Vec<i64>,
    batch: Option<Vec<i64>>,
    hop_counts: Option<HopCounts>,
}

impl PreparedSubgraph {
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }
}

impl From<SampledSubgraph> for PreparedSubgraph {
    /// Widen and reorient. The core records edges in stored direction (`src`
    /// expanded, `dst` drawn from its row); Python sees PyG's
    /// source-to-target order, so the rows swap here.
    fn from(subgraph: SampledSubgraph) -> Self {
        let widen = |ids: &[u32]| ids.iter().map(|&id| i64::from(id)).collect::<Vec<i64>>();
        let mut edge_index_local = Vec::with_capacity(2 * subgraph.num_edges());
        edge_index_local.extend(subgraph.edge_dst_local.iter().map(|&i| i64::from(i)));
        edge_index_local.extend(subgraph.edge_src_local.iter().map(|&i| i64::from(i)));
        Self {
            nodes: widen(&subgraph.nodes),
            seeds: subgraph.seeds().map(i64::from).collect(),
            seed_indices: widen(&subgraph.seed_indices),
            edge_ids: subgraph.edge_ids.iter().map(|&e| e as i64).collect(),
            edge_index_local,
            batch: subgraph.batch.as_deref().map(widen),
            hop_counts: subgraph.hop_counts,
        }
    }
}

/// Python wrapper for SampledSubgraph.
///
/// Edge arrays follow PyG's source-to-target convention: row 0 of
/// `edge_index` is the sampled neighbor (message source) and row 1 the node
/// whose neighborhood was expanded, so messages flow toward the seeds.
/// `edge_ids` name the stored edge from row 1 to row 0.
#[pyclass(name = "SampledSubgraph", frozen)]
pub struct PySampledSubgraph {
    nodes: Py<PyArray1<i64>>,
    seeds: Py<PyArray1<i64>>,
    /// Global-ID edge index, built on first access: the training path only
    /// reads `edge_index_local`.
    edge_index: OnceLock<Py<PyArray2<i64>>>,
    edge_index_local: Py<PyArray2<i64>>,
    edge_ids: Py<PyArray1<i64>>,
    seed_indices: Py<PyArray1<i64>>,
    batch: Option<Py<PyArray1<i64>>>,
    num_nodes: usize,
    num_edges: usize,
    num_seeds: usize,
    hop_counts: Option<HopCounts>,
}

impl PySampledSubgraph {
    /// Wrap already-converted buffers as numpy arrays — O(1) per array, no
    /// element is touched.
    pub fn from_prepared(py: Python<'_>, prepared: PreparedSubgraph) -> PyResult<Self> {
        Ok(Self {
            num_nodes: prepared.nodes.len(),
            num_seeds: prepared.seeds.len(),
            num_edges: prepared.edge_index_local.len() / 2,
            edge_index_local: two_rows(py, prepared.edge_index_local)?,
            edge_index: OnceLock::new(),
            nodes: PyArray1::from_vec(py, prepared.nodes).unbind(),
            seeds: PyArray1::from_vec(py, prepared.seeds).unbind(),
            edge_ids: PyArray1::from_vec(py, prepared.edge_ids).unbind(),
            seed_indices: PyArray1::from_vec(py, prepared.seed_indices).unbind(),
            batch: prepared.batch.map(|b| PyArray1::from_vec(py, b).unbind()),
            hop_counts: prepared.hop_counts,
        })
    }

    /// `nodes[index]` as `T`, for each entry of a local index.
    fn global_ids<T>(
        &self,
        py: Python<'_>,
        index: &[i64],
        convert: impl Fn(i64) -> T,
    ) -> PyResult<Vec<T>> {
        let nodes = self.nodes.bind(py).try_readonly()?;
        let nodes = nodes.as_slice()?;
        Ok(index.iter().map(|&i| convert(nodes[i as usize])).collect())
    }
}

/// View a flat `[2, n]` row-major buffer as a 2-D array.
fn two_rows(py: Python<'_>, flat: Vec<i64>) -> PyResult<Py<PyArray2<i64>>> {
    let num_edges = flat.len() / 2;
    Ok(PyArray1::from_vec(py, flat)
        .reshape([2, num_edges])
        .map_err(|e| sampling_error(format!("Failed to reshape edge index: {e}")))?
        .unbind())
}

#[pymethods]
impl PySampledSubgraph {
    /// The same subgraph as `inner`, sharing its arrays. Samplers and loaders
    /// are what make new ones.
    #[new]
    fn new(py: Python<'_>, inner: &Self) -> Self {
        Self {
            nodes: inner.nodes.clone_ref(py),
            seeds: inner.seeds.clone_ref(py),
            edge_index: match inner.edge_index.get() {
                Some(built) => OnceLock::from(built.clone_ref(py)),
                None => OnceLock::new(),
            },
            edge_index_local: inner.edge_index_local.clone_ref(py),
            edge_ids: inner.edge_ids.clone_ref(py),
            seed_indices: inner.seed_indices.clone_ref(py),
            batch: inner.batch.as_ref().map(|b| b.clone_ref(py)),
            hop_counts: inner.hop_counts.clone(),
            ..*inner
        }
    }

    /// Number of nodes in the subgraph.
    #[getter]
    fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Number of edges in the subgraph.
    #[getter]
    fn num_edges(&self) -> usize {
        self.num_edges
    }

    /// Number of seed nodes used to produce this subgraph.
    #[getter]
    fn num_seeds(&self) -> usize {
        self.num_seeds
    }

    /// All node IDs in the subgraph as a numpy `int64` array. `int64`
    /// matches PyTorch's `Tensor` index dtype. Returns the same cached
    /// Python-owned array object on every access; it never aliases Rust
    /// memory — treat it as immutable.
    #[getter]
    fn nodes(&self, py: Python<'_>) -> Py<PyAny> {
        self.nodes.clone_ref(py).into_any()
    }

    /// Seed node IDs as a numpy `int64` array. Returns the same cached
    /// Python-owned array object on every access; it never aliases Rust
    /// memory — treat it as immutable.
    #[getter]
    fn seeds(&self, py: Python<'_>) -> Py<PyAny> {
        self.seeds.clone_ref(py).into_any()
    }

    /// Edge index in PyTorch Geometric COO format — shape `[2, num_edges]`,
    /// dtype `int64`. Global node IDs; row 0 is the sampled neighbor, row 1
    /// the node that sampled it. Built on first access and cached.
    #[getter]
    fn edge_index(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if let Some(cached) = self.edge_index.get() {
            return Ok(cached.clone_ref(py).into_any());
        }
        let local = self.edge_index_local.bind(py).try_readonly()?;
        let global = two_rows(py, self.global_ids(py, local.as_slice()?, |id| id)?)?;
        Ok(self
            .edge_index
            .get_or_init(|| global)
            .clone_ref(py)
            .into_any())
    }

    /// Edge index with local IDs remapped to `[0, num_nodes)` — shape
    /// `[2, num_edges]`, dtype `int64`, same orientation as `edge_index`.
    /// Use this for PyG models to avoid OOM on large graphs.
    #[getter]
    fn edge_index_local(&self, py: Python<'_>) -> Py<PyAny> {
        self.edge_index_local.clone_ref(py).into_any()
    }

    /// Global edge IDs (positions in the CSR edges array) — dtype `int64`.
    /// Use for looking up edge features or weights. Empty when the config
    /// does not track them.
    #[getter]
    fn edge_ids(&self, py: Python<'_>) -> Py<PyAny> {
        self.edge_ids.clone_ref(py).into_any()
    }

    /// Local indices of seed nodes in the `nodes` array — dtype `int64`.
    /// Returns the same cached Python-owned array object on every access;
    /// treat it as immutable.
    #[getter]
    fn seed_indices(&self, py: Python<'_>) -> Py<PyAny> {
        self.seed_indices.clone_ref(py).into_any()
    }

    /// The seed each node was sampled for, as an index into `seeds`
    /// (disjoint and temporal sampling only), or `None`. dtype `int64`.
    #[getter]
    fn batch(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.batch.as_ref().map(|b| b.clone_ref(py).into_any())
    }

    /// Nodes each stage added, in PyG's `num_sampled_nodes` layout:
    /// `[seed nodes, hop 1, ..., hop k]`. `None` for induced and
    /// bidirectional subgraphs, whose edges belong to no hop.
    #[getter]
    fn num_sampled_nodes_per_hop(&self) -> Option<Vec<usize>> {
        self.hop_counts.as_ref().map(|c| c.nodes.clone())
    }

    /// Edges each hop sampled, one entry per hop (PyG's
    /// `num_sampled_edges`). `None` for induced and bidirectional subgraphs.
    #[getter]
    fn num_sampled_edges_per_hop(&self) -> Option<Vec<usize>> {
        self.hop_counts.as_ref().map(|c| c.edges.clone())
    }

    /// Convert this subgraph to a dict of PyArrow `RecordBatch`es:
    /// ```python
    /// {"edges": RecordBatch(edge_src, edge_dst, edge_id),
    ///  "nodes": RecordBatch(nodes),
    ///  "seeds": RecordBatch(seeds)}
    /// ```
    ///
    /// `edge_src`/`edge_dst` follow `edge_index` (source = sampled
    /// neighbor); `edge_id` is `uint64`, node columns `uint32`.
    ///
    /// Three batches rather than one because Arrow `RecordBatch` requires
    /// equal-length columns, and the edge / node / seed arrays have different
    /// lengths.
    ///
    /// Raises:
    ///     ArrowConversionError: The config did not track edge IDs.
    fn to_arrow<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let edge_ids = self.edge_ids.bind(py).try_readonly()?;
        let edge_ids: Vec<u64> = edge_ids.as_slice()?.iter().map(|&e| e as u64).collect();
        if edge_ids.len() != self.num_edges {
            return Err(arrow_conversion_error(
                "to_arrow needs edge IDs; sample with track_edge_ids=True",
            ));
        }
        // Every ID came from a u32.
        let narrow = |id: i64| id as NodeId;
        let local = self.edge_index_local.bind(py).try_readonly()?;
        let mut edge_src = self.global_ids(py, local.as_slice()?, narrow)?;
        let edge_dst = edge_src.split_off(self.num_edges);
        let ids = |array: &Py<PyArray1<i64>>| -> PyResult<Vec<NodeId>> {
            let array = array.bind(py).try_readonly()?;
            Ok(array.as_slice()?.iter().map(|&id| narrow(id)).collect())
        };

        let pyarrow = py.import("pyarrow")?;
        // pyarrow wraps a numpy array of a primitive type without copying.
        let column = |values: &Bound<'py, PyAny>| pyarrow.call_method1("array", (values,));
        let node_column = |ids: Vec<NodeId>| column(PyArray1::from_vec(py, ids).as_any());
        let record_batch = |columns: Vec<Bound<'py, PyAny>>, names: Vec<&str>| {
            pyarrow
                .getattr("RecordBatch")?
                .call_method1("from_arrays", (columns, names))
        };
        let batches = PyDict::new(py);
        batches.set_item(
            "edges",
            record_batch(
                vec![
                    node_column(edge_src)?,
                    node_column(edge_dst)?,
                    column(PyArray1::from_vec(py, edge_ids).as_any())?,
                ],
                vec!["edge_src", "edge_dst", "edge_id"],
            )?,
        )?;
        for (name, array) in [("nodes", &self.nodes), ("seeds", &self.seeds)] {
            batches.set_item(
                name,
                record_batch(vec![node_column(ids(array)?)?], vec![name])?,
            )?;
        }
        Ok(batches)
    }

    /// Returns a dictionary representation of the subgraph.
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let dict = PyDict::new(py);
        dict.set_item("num_nodes", self.num_nodes)?;
        dict.set_item("num_edges", self.num_edges)?;
        dict.set_item("nodes", self.nodes(py))?;
        dict.set_item("seeds", self.seeds(py))?;
        dict.set_item("edge_index", self.edge_index(py)?)?;
        Ok(dict.into())
    }

    fn __repr__(&self) -> String {
        format!(
            "SampledSubgraph(num_nodes={}, num_edges={}, num_seeds={})",
            self.num_nodes, self.num_edges, self.num_seeds
        )
    }

    fn __str__(&self) -> String {
        self.__repr__()
    }

    /// `len(subgraph)` returns the number of nodes (matches PyG convention).
    fn __len__(&self) -> usize {
        self.num_nodes
    }
}

/// Map a config/graph mismatch to `ValueError`.
pub fn config_error(e: aethergraph_core::SamplerConfigError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Parse a seed batch and its optional per-seed times.
pub fn extract_timed_seeds(
    seeds: &Bound<'_, PyAny>,
    input_times: Option<PyReadonlyArray1<'_, f64>>,
    num_nodes: usize,
) -> PyResult<Seeds> {
    let seeds = crate::error::extract_seed_batch(seeds, num_nodes)?;
    match input_times {
        None => Ok(seeds),
        Some(times) => seeds
            .with_times(copy_array1(times)?)
            .map_err(|e| sampling_error(e.to_string())),
    }
}

/// Borrow the graph handle's `Arc`, failing instead of panicking while
/// another thread mutably borrows the graph object.
fn graph_arc(py: Python<'_>, graph: &Py<PyCsrGraph>) -> PyResult<Arc<Graph>> {
    Ok(graph
        .try_borrow(py)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("graph is busy: {e}")))?
        .inner_arc())
}

/// Python wrapper for NeighborSampler.
#[pyclass(name = "NeighborSampler")]
pub struct PyNeighborSampler {
    inner: NeighborSampler<Arc<Graph>>,
    config: PySamplingConfig,
}

#[pymethods]
impl PyNeighborSampler {
    /// Create a new neighbor sampler.
    ///
    /// The core sampler (with its dedup and scratch buffers) is built once
    /// here and reused across every `sample()` call.
    ///
    /// Args:
    ///     graph: CsrGraph to sample from
    ///     config: SamplingConfig with num_neighbors, replace, and seed parameters
    ///
    /// Returns:
    ///     NeighborSampler: Sampler instance
    ///
    /// Raises:
    ///     ValueError: `weighted` or `temporal_strategy` is set on a graph
    ///         without edge weights or timestamps.
    #[new]
    fn new(py: Python<'_>, graph: Py<PyCsrGraph>, config: PySamplingConfig) -> PyResult<Self> {
        let inner = NeighborSampler::new(graph_arc(py, &graph)?, config.inner.clone())
            .map_err(config_error)?;
        Ok(Self { inner, config })
    }

    /// Sample k-hop neighborhoods for a batch of seed nodes.
    ///
    /// The persistent sampler's RNG advances across calls, so consecutive
    /// batches draw different samples (a fresh sampler with the same seed
    /// reproduces the same sequence from the start).
    ///
    /// Args:
    ///     seeds: Seed node IDs as numpy array (uint32 or int64) or list
    ///     input_times: Per-seed time bounds (float64, one per seed) under
    ///         temporal sampling; None leaves every seed unbounded.
    ///
    /// Returns:
    ///     SampledSubgraph: Sampled subgraph containing nodes and edges
    ///
    /// Raises:
    ///     SamplingError: A seed is outside the graph, `input_times` is
    ///         given without a temporal strategy, with the wrong length or a
    ///         NaN, or a visited node's edge weights cannot be sampled from.
    #[pyo3(signature = (seeds, input_times=None))]
    fn sample(
        &mut self,
        py: Python<'_>,
        seeds: &Bound<'_, PyAny>,
        input_times: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<PySampledSubgraph> {
        let seeds = extract_timed_seeds(seeds, input_times, self.inner.graph().num_nodes())?;
        // Sampling and the int64 conversion run without the GIL. No Python
        // object is touched inside this closure.
        let sampler = &mut self.inner;
        let prepared = py
            .detach(move || sampler.sample(&seeds).map(PreparedSubgraph::from))
            .map_err(|e| sampling_error(e.to_string()))?;
        PySampledSubgraph::from_prepared(py, prepared)
    }

    fn __repr__(&self) -> String {
        format!(
            "NeighborSampler(num_neighbors={:?}, replace={})",
            self.config.num_neighbors(),
            self.config.replace()
        )
    }
}

/// Python wrapper for ParallelBatchSampler.
///
/// The core sampler — its per-thread sampler pool and its position in the
/// batch stream — lives as long as this object, so repeated calls reuse the
/// node-sized dedup tables and keep drawing fresh samples.
#[pyclass(name = "ParallelBatchSampler", frozen)]
pub struct PyParallelBatchSampler {
    inner: ParallelBatchSampler<Arc<Graph>>,
    config: PySamplingConfig,
}

#[pymethods]
impl PyParallelBatchSampler {
    /// Create a new parallel batch sampler.
    ///
    /// Args:
    ///     graph: CsrGraph to sample from
    ///     config: SamplingConfig with num_neighbors, replace, and seed parameters
    ///
    /// Returns:
    ///     ParallelBatchSampler: Parallel sampler instance
    ///
    /// Raises:
    ///     ValueError: `weighted` or `temporal_strategy` is set on a graph
    ///         without edge weights or timestamps.
    #[new]
    fn new(py: Python<'_>, graph: Py<PyCsrGraph>, config: PySamplingConfig) -> PyResult<Self> {
        let inner = ParallelBatchSampler::new(graph_arc(py, &graph)?, config.inner.clone())
            .map_err(config_error)?;
        Ok(Self { inner, config })
    }

    /// Sample neighborhoods for multiple batches in parallel.
    ///
    /// Each batch draws from its own RNG stream, derived from the config's
    /// seed and the batch's position among every batch this sampler has
    /// handled: a fixed seed reproduces the same sequence of calls exactly,
    /// at any thread count.
    ///
    /// Args:
    ///     batches: One seed collection per batch. Numpy ``uint32`` /
    ///         ``int64`` arrays cross the FFI boundary as bulk slice copies;
    ///         Python ``list[int]`` also works but pays per-element
    ///         unboxing.
    ///     input_times: One array of per-seed time bounds per batch, under
    ///         temporal sampling; None leaves every seed unbounded.
    ///
    /// Returns:
    ///     List[SampledSubgraph]: List of sampled subgraphs, one per batch
    ///
    /// Raises:
    ///     SamplingError: As for `NeighborSampler.sample`, or `input_times`
    ///         does not hold one array per batch.
    #[pyo3(signature = (batches, input_times=None))]
    fn sample_batches(
        &self,
        py: Python<'_>,
        batches: Vec<Bound<'_, PyAny>>,
        input_times: Option<Vec<PyReadonlyArray1<'_, f64>>>,
    ) -> PyResult<Vec<PySampledSubgraph>> {
        // Parse every batch while the GIL is held (numpy arrays land as
        // single slice copies); sampling and conversion then run detached.
        let num_nodes = self.inner.graph().num_nodes();
        let times: Vec<Option<PyReadonlyArray1<'_, f64>>> = match input_times {
            None => batches.iter().map(|_| None).collect(),
            Some(times) if times.len() == batches.len() => times.into_iter().map(Some).collect(),
            Some(times) => {
                return Err(sampling_error(format!(
                    "input_times holds {} arrays for {} batches",
                    times.len(),
                    batches.len()
                )));
            }
        };
        let batches: Vec<Seeds> = batches
            .iter()
            .zip(times)
            .map(|(seeds, times)| extract_timed_seeds(seeds, times, num_nodes))
            .collect::<PyResult<_>>()?;

        let sampler = &self.inner;
        let prepared: Vec<PreparedSubgraph> = compute(py, move || {
            let subgraphs = sampler.sample_batches(&batches)?;
            Ok(subgraphs.into_iter().map(PreparedSubgraph::from).collect())
        })
        .map_err(|e: aethergraph_core::SampleError| sampling_error(e.to_string()))?;

        prepared
            .into_iter()
            .map(|p| PySampledSubgraph::from_prepared(py, p))
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "ParallelBatchSampler(num_neighbors={:?}, replace={})",
            self.config.num_neighbors(),
            self.config.replace()
        )
    }
}
