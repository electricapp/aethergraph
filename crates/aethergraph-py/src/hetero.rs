//! PyO3 bindings for heterogeneous graph support.
//!
//! Thin wrappers around the core `HeteroGraph`, `HeteroNeighborSampler`, and
//! `HeteroSampledSubgraph`. The sampling hot path runs entirely in the core
//! crate; this layer only converts results to numpy arrays at the boundary.
//!
//! Zero-copy path: `Vec<NodeId>` → `PyArray1::from_vec` transfers buffer
//! ownership to numpy without memcpy. The only per-element work is the
//! u32→i64 widening required by PyTorch.

use aethergraph_core::graph::hetero::{EdgeTypeId, HeteroGraph, NodeTypeId};
use aethergraph_core::{
    EdgeList, HeteroFanout, HeteroNeighborLoader, HeteroNeighborSampler, HeteroSampledSubgraph,
    HeteroSamplingConfig, PrefetchWork,
};
use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::HashMap;
use std::sync::Arc;

use crate::compute;
use crate::error::{NodeIds, sampling_error};
use crate::prefetch::{build_error, loader_options};
use crate::sampler::{config_error, fanout_to_py, parse_fanout};

// ---------------------------------------------------------------------------
// HeteroCsrGraph
// ---------------------------------------------------------------------------

/// (src_type, edge_type, dst_type, src_ids, dst_ids) — one COO edge bundle.
type EdgeArrays = (String, String, String, NodeIds, NodeIds);

#[pyclass(name = "HeteroCsrGraph")]
pub struct PyHeteroCsrGraph {
    pub(crate) inner: Arc<HeteroGraph>,
}

#[pymethods]
impl PyHeteroCsrGraph {
    /// Build from per-edge-type COO arrays, any integer dtype.
    ///
    /// Raises:
    ///     ValueError: Mismatched array lengths, an unknown node type, an
    ///         endpoint outside its type's node count, a repeated node or
    ///         edge type, or more than 255 of either.
    #[staticmethod]
    fn from_edge_arrays(
        py: Python<'_>,
        node_types: &Bound<'_, PyDict>,
        edge_types: Vec<EdgeArrays>,
    ) -> PyResult<Self> {
        let node_types = node_types
            .iter()
            .map(|(name, count)| Ok((name.extract()?, count.extract()?)))
            .collect::<PyResult<Vec<(String, usize)>>>()?;
        let edge_types: Vec<_> = edge_types
            .into_iter()
            .map(|(src_type, rel, dst_type, src, dst)| {
                (src_type, rel, dst_type, src.into_vec(), dst.into_vec())
            })
            .collect();

        // The build touches only the owned arrays; run it without the GIL.
        let graph = compute(py, || {
            let edge_types = edge_types
                .iter()
                .map(|(src_type, rel, dst_type, src, dst)| {
                    let edges = EdgeList::new(src, dst, None, None)
                        .map_err(|e| format!("edge type ({src_type}, {rel}, {dst_type}): {e}"))?;
                    Ok((src_type.clone(), rel.clone(), dst_type.clone(), edges))
                })
                .collect::<Result<Vec<_>, String>>()?;
            HeteroGraph::from_edge_lists(node_types, edge_types).map_err(|e| e.to_string())
        });
        Ok(Self {
            inner: Arc::new(graph.map_err(PyValueError::new_err)?),
        })
    }

    fn node_types(&self) -> Vec<String> {
        self.inner
            .node_type_names()
            .into_iter()
            .map(std::borrow::ToOwned::to_owned)
            .collect()
    }

    fn edge_types(&self) -> Vec<(String, String, String)> {
        self.inner
            .edge_type_names()
            .into_iter()
            .map(|(s, r, d)| (s.to_owned(), r.to_owned(), d.to_owned()))
            .collect()
    }

    fn num_nodes(&self, node_type: &str) -> PyResult<usize> {
        let id = self.inner.node_type_id(node_type).ok_or_else(|| {
            pyo3::exceptions::PyKeyError::new_err(format!("unknown node type '{node_type}'"))
        })?;
        Ok(self.inner.num_nodes(id))
    }

    fn num_edges(&self, src_type: &str, rel: &str, dst_type: &str) -> PyResult<usize> {
        let id = self
            .inner
            .edge_type_id(src_type, rel, dst_type)
            .ok_or_else(|| {
                pyo3::exceptions::PyKeyError::new_err(format!(
                    "unknown edge type ('{src_type}', '{rel}', '{dst_type}')"
                ))
            })?;
        Ok(self.inner.num_edges(id))
    }

    fn total_nodes(&self) -> usize {
        self.inner.total_nodes()
    }

    fn total_edges(&self) -> usize {
        self.inner.total_edges()
    }

    fn __repr__(&self) -> String {
        format!(
            "HeteroCsrGraph(node_types={}, edge_types={}, total_nodes={}, total_edges={})",
            self.inner.node_type_count(),
            self.inner.edge_type_count(),
            self.inner.total_nodes(),
            self.inner.total_edges(),
        )
    }
}

impl PyHeteroCsrGraph {
    pub fn inner_arc(&self) -> Arc<HeteroGraph> {
        Arc::clone(&self.inner)
    }
}

// ---------------------------------------------------------------------------
// HeteroSamplingConfig
// ---------------------------------------------------------------------------

#[pyclass(name = "HeteroSamplingConfig", from_py_object)]
#[derive(Clone)]
pub struct PyHeteroSamplingConfig {
    /// Core fanouts, all covering the same hops.
    pub(crate) num_neighbors: HashMap<(String, String, String), Vec<usize>>,
    pub(crate) replace: bool,
    pub(crate) seed: Option<u64>,
    pub(crate) max_degree: Option<usize>,
}

#[pymethods]
impl PyHeteroSamplingConfig {
    /// # Arguments
    /// * `num_neighbors` — dict mapping `(src_type, rel, dst_type)` to a list of
    ///   neighbor counts (one per hop): how many `src_type` nodes with an edge
    ///   into each expanded `dst_type` node to draw, as in PyG; -1 takes them
    ///   all. Edge types left out draw nothing.
    /// * `replace` — sample with replacement (default `False`).
    /// * `seed` — optional RNG seed for reproducible sampling. `None` uses a
    ///   non-deterministic seed.
    /// * `max_degree` — accepted for parity with `SamplingConfig`; every
    ///   heterogeneous draw is uniform over the whole in-neighborhood in
    ///   O(fanout), so no cap applies.
    #[new]
    #[pyo3(signature = (num_neighbors, replace=false, seed=None, max_degree=None))]
    fn new(
        num_neighbors: HashMap<(String, String, String), Vec<i64>>,
        replace: bool,
        seed: Option<u64>,
        max_degree: Option<usize>,
    ) -> PyResult<Self> {
        if num_neighbors.is_empty() {
            return Err(PyValueError::new_err("num_neighbors must not be empty"));
        }
        let num_neighbors = num_neighbors
            .into_iter()
            .map(|(edge_type, hops)| Ok((edge_type, parse_fanout(&hops)?)))
            .collect::<PyResult<HashMap<_, _>>>()?;
        let mut hop_counts = num_neighbors.values().map(std::vec::Vec::len);
        let first_hops = hop_counts.next().unwrap_or(0);
        if hop_counts.any(|h| h != first_hops) {
            return Err(PyValueError::new_err(
                "all edge types must have the same number of hops",
            ));
        }
        if matches!(max_degree, Some(0)) {
            return Err(PyValueError::new_err("max_degree must be > 0 if specified"));
        }
        Ok(Self {
            num_neighbors,
            replace,
            seed,
            max_degree,
        })
    }

    #[getter]
    fn get_num_neighbors(&self) -> HashMap<(String, String, String), Vec<i64>> {
        self.num_neighbors
            .iter()
            .map(|(edge_type, hops)| (edge_type.clone(), fanout_to_py(hops)))
            .collect()
    }

    #[getter]
    fn get_replace(&self) -> bool {
        self.replace
    }

    #[getter]
    fn get_seed(&self) -> Option<u64> {
        self.seed
    }

    #[getter]
    fn get_max_degree(&self) -> Option<usize> {
        self.max_degree
    }

    #[getter]
    fn get_num_hops(&self) -> usize {
        self.num_hops()
    }

    fn __repr__(&self) -> String {
        format!(
            "HeteroSamplingConfig(edge_types={}, num_hops={}, replace={})",
            self.num_neighbors.len(),
            self.num_hops(),
            self.replace,
        )
    }
}

impl PyHeteroSamplingConfig {
    pub fn num_hops(&self) -> usize {
        self.num_neighbors
            .values()
            .next()
            .map(std::vec::Vec::len)
            .unwrap_or(0)
    }

    /// Convert Python config to core config, resolving string type names
    /// to integer IDs using the graph's metadata.
    fn to_core_config(&self, graph: &HeteroGraph) -> PyResult<HeteroSamplingConfig> {
        let num_hops = self.num_hops();
        let num_edge_types = graph.edge_type_count();
        let mut fanout = vec![vec![0usize; num_hops]; num_edge_types];

        for ((src, rel, dst), hops) in &self.num_neighbors {
            let eid = graph.edge_type_id(src, rel, dst).ok_or_else(|| {
                sampling_error(format!("unknown edge type ('{src}', '{rel}', '{dst}')"))
            })?;
            fanout[eid as usize] = hops.clone();
        }

        Ok(HeteroSamplingConfig {
            fanout: HeteroFanout::new(&fanout).map_err(|e| sampling_error(e.to_string()))?,
            replace: self.replace,
            seed: self.seed,
        })
    }
}

// ---------------------------------------------------------------------------
// HeteroSampledSubgraph
// ---------------------------------------------------------------------------

/// Wraps a core `HeteroSampledSubgraph` and lazily creates numpy arrays
/// only when Python accesses them.
#[pyclass(name = "HeteroSampledSubgraph")]
pub struct PyHeteroSampledSubgraph {
    inner: HeteroSampledSubgraph,
    graph: Arc<HeteroGraph>,
}

#[pymethods]
impl PyHeteroSampledSubgraph {
    /// List of node-type names present in the subgraph.
    #[getter]
    fn node_types(&self) -> Vec<String> {
        let mut types = Vec::new();
        for nt_id in 0..self.graph.node_type_count() as NodeTypeId {
            if !self.inner.nodes[nt_id as usize].is_empty() {
                types.push(self.graph.node_type_meta(nt_id).name.clone());
            }
        }
        types
    }

    /// List of `(src_type, relation, dst_type)` edge types in the subgraph.
    #[getter]
    fn edge_types(&self) -> Vec<(String, String, String)> {
        let mut types = Vec::new();
        for et_id in 0..self.graph.edge_type_count() as EdgeTypeId {
            if !self.inner.edge_src_local[et_id as usize].is_empty() {
                let meta = self.graph.edge_type_meta(et_id);
                let src = &self.graph.node_type_meta(meta.src_type).name;
                let dst = &self.graph.node_type_meta(meta.dst_type).name;
                types.push((src.clone(), meta.relation.clone(), dst.clone()));
            }
        }
        types
    }

    /// Returns sampled node IDs for a node type as `int64` numpy array.
    ///
    /// PyTorch indexing requires `int64`, so we widen from the u32 storage
    /// in the core sampler. The widening is a single LLVM-vectorized pass.
    fn nodes<'py>(&self, py: Python<'py>, node_type: &str) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let nodes = &self.inner.nodes[self.node_type(node_type)?];
        let arr: Vec<i64> = nodes.iter().map(|&n| i64::from(n)).collect();
        Ok(PyArray1::from_vec(py, arr))
    }

    /// Returns sampled node IDs as `uint32` numpy array (one bulk slice
    /// copy, no widening). Use this when feeding back into another aether
    /// API that expects u32 — saves a `.astype(np.uint32)` on the Python side.
    fn nodes_u32<'py>(
        &self,
        py: Python<'py>,
        node_type: &str,
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let nt = self.node_type(node_type)?;
        Ok(PyArray1::from_slice(py, &self.inner.nodes[nt]))
    }

    /// Returns local edge index as (2, E) i64 numpy array: row 0 indexes
    /// `nodes(src)`, row 1 `nodes(dst)`, in the edge type's stored direction.
    /// The destination is always the node that was expanded, so messages
    /// along these edges flow toward the seeds (PyG's convention).
    /// Local indices are pre-computed during sampling — no binary search.
    fn edge_index_local<'py>(
        &self,
        py: Python<'py>,
        src: &str,
        rel: &str,
        dst: &str,
    ) -> PyResult<Bound<'py, PyArray2<i64>>> {
        let et = self.edge_type(src, rel, dst)?;
        let src_local = &self.inner.edge_src_local[et];
        let dst_local = &self.inner.edge_dst_local[et];

        let num_edges = src_local.len();
        let mut data: Vec<i64> = Vec::with_capacity(num_edges * 2);
        data.extend(src_local.iter().map(|&x| i64::from(x)));
        data.extend(dst_local.iter().map(|&x| i64::from(x)));

        let flat = PyArray1::from_vec(py, data);
        flat.reshape([2, num_edges])
            .map_err(|e| sampling_error(format!("reshape failed: {e}")))
    }

    /// Position of each sampled edge among the edge type's edges grouped by
    /// destination, parallel to `edge_index_local` — dtype `int64`. For a
    /// graph built from `(src, dst)` arrays, entry `p` is input edge
    /// `np.argsort(dst, kind="stable")[p]`.
    fn edge_ids<'py>(
        &self,
        py: Python<'py>,
        src: &str,
        rel: &str,
        dst: &str,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let ids = &self.inner.edge_ids[self.edge_type(src, rel, dst)?];
        Ok(PyArray1::from_vec(
            py,
            ids.iter().map(|&e| e as i64).collect(),
        ))
    }

    /// Nodes of this type each stage added, in PyG's `num_sampled_nodes`
    /// layout: `[seed nodes, hop 1, ..., hop k]`.
    fn num_sampled_nodes_per_hop(&self, node_type: &str) -> PyResult<Vec<usize>> {
        Ok(self.inner.num_sampled_nodes[self.node_type(node_type)?].clone())
    }

    /// Edges of this type each hop sampled, one entry per hop (PyG's
    /// `num_sampled_edges`).
    fn num_sampled_edges_per_hop(&self, src: &str, rel: &str, dst: &str) -> PyResult<Vec<usize>> {
        Ok(self.inner.num_sampled_edges[self.edge_type(src, rel, dst)?].clone())
    }

    /// Name of the node type the sample was rooted at.
    #[getter]
    fn seed_type(&self) -> &str {
        &self.graph.node_type_meta(self.inner.seed_type).name
    }

    /// Seed node IDs as a numpy `int64` array (PyTorch index dtype).
    #[getter]
    fn seeds<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let arr: Vec<i64> = self.inner.seeds().map(i64::from).collect();
        PyArray1::from_vec(py, arr)
    }

    /// Local indices of each seed into `nodes(seed_type)`, one per input
    /// seed (duplicates preserved). Same contract as homogeneous
    /// `SampledSubgraph.seed_indices`.
    #[getter]
    fn seed_indices<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let arr: Vec<i64> = self
            .inner
            .seed_indices
            .iter()
            .map(|&s| i64::from(s))
            .collect();
        PyArray1::from_vec(py, arr)
    }

    fn __repr__(&self) -> String {
        format!(
            "HeteroSampledSubgraph(node_types={}, edge_types={}, seed_type='{}')",
            // Getters are still methods at the Rust ABI level — the `#[getter]`
            // attribute only changes Python-side dispatch.
            self.node_types().len(),
            self.edge_types().len(),
            self.seed_type(),
        )
    }
}

impl PyHeteroSampledSubgraph {
    fn node_type(&self, name: &str) -> PyResult<usize> {
        self.graph
            .node_type_id(name)
            .map(usize::from)
            .ok_or_else(|| {
                pyo3::exceptions::PyKeyError::new_err(format!("unknown node type '{name}'"))
            })
    }

    fn edge_type(&self, src: &str, rel: &str, dst: &str) -> PyResult<usize> {
        self.graph
            .edge_type_id(src, rel, dst)
            .map(usize::from)
            .ok_or_else(|| {
                pyo3::exceptions::PyKeyError::new_err(format!(
                    "unknown edge type ('{src}', '{rel}', '{dst}')"
                ))
            })
    }
}

// ---------------------------------------------------------------------------
// HeteroNeighborSampler
// ---------------------------------------------------------------------------

#[pyclass(name = "HeteroNeighborSampler")]
pub struct PyHeteroNeighborSampler {
    inner: HeteroNeighborSampler<Arc<HeteroGraph>>,
    /// For the subgraphs handed out, which outlive the sampler.
    graph: Arc<HeteroGraph>,
}

#[pymethods]
impl PyHeteroNeighborSampler {
    /// Building the first sampler on a graph transposes its relations, with
    /// the GIL released.
    #[new]
    fn new(
        py: Python<'_>,
        graph: &PyHeteroCsrGraph,
        config: PyHeteroSamplingConfig,
    ) -> PyResult<Self> {
        let graph = graph.inner_arc();
        let config = config.to_core_config(&graph)?;
        let handle = Arc::clone(&graph);
        let inner =
            compute(py, || HeteroNeighborSampler::new(handle, config)).map_err(config_error)?;
        Ok(Self { inner, graph })
    }

    fn sample(
        &mut self,
        py: Python<'_>,
        seed_type: &str,
        seeds: &Bound<'_, PyAny>,
    ) -> PyResult<PyHeteroSampledSubgraph> {
        let seed_type_id = self
            .graph
            .node_type_id(seed_type)
            .ok_or_else(|| sampling_error(format!("unknown seed type '{seed_type}'")))?;

        let seeds = crate::error::extract_seed_batch(seeds, self.graph.num_nodes(seed_type_id))?;

        // Run the core sampler with the GIL released. The closure touches no
        // Python state.
        let sampler = &mut self.inner;
        let sub = py
            .detach(move || sampler.sample(seed_type_id, &seeds))
            .map_err(|e| sampling_error(e.to_string()))?;

        Ok(PyHeteroSampledSubgraph {
            inner: sub,
            graph: Arc::clone(&self.graph),
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "HeteroNeighborSampler(edge_types={})",
            self.graph.edge_type_count(),
        )
    }
}

// ---------------------------------------------------------------------------
// HeteroNeighborLoader
// ---------------------------------------------------------------------------

/// Prefetching heterogeneous neighbor loader for pipelined GNN training.
///
/// Spawns `sampler_threads` Rust worker threads over one work queue — the
/// same pipeline as the homogeneous `NeighborLoader`. Results come back in
/// submission order. The seed node type is fixed at construction; every
/// submitted batch is rooted at it.
///
/// Every method is safe to call from any thread at any time: `shutdown()`
/// from one thread wakes others blocked in `submit()` or `next()`. Blocked
/// calls respond to Ctrl-C.
///
/// Args:
///     graph: HeteroCsrGraph to sample from
///     config: HeteroSamplingConfig with per-edge-type fanout parameters
///     seed_type: Node type name every submitted seed batch is rooted at
///     prefetch_depth: Number of batches to keep ready (default: 2)
///     sampler_threads: Sampler worker threads pulling from the shared
///         work queue (default: 1)
///
/// Example:
///     >>> loader = HeteroNeighborLoader(graph, config, "user", prefetch_depth=3)
///     >>> for i, batch in enumerate(batches):
///     ...     loader.submit(i, batch)
///     >>> for _ in range(len(batches)):
///     ...     subgraph = loader.next()  # Already ready!
///     ...     train(subgraph)
#[pyclass(name = "HeteroNeighborLoader", frozen)]
pub struct PyHeteroNeighborLoader {
    inner: HeteroNeighborLoader,
    /// Graph handle for wrapping results (type-name lookups in
    /// `PyHeteroSampledSubgraph`); the loader's workers hold their own Arcs.
    graph: Arc<HeteroGraph>,
}

impl PyHeteroNeighborLoader {
    fn wrap(&self, subgraph: HeteroSampledSubgraph) -> PyHeteroSampledSubgraph {
        PyHeteroSampledSubgraph {
            inner: subgraph,
            graph: Arc::clone(&self.graph),
        }
    }
}

#[pymethods]
impl PyHeteroNeighborLoader {
    #[new]
    #[pyo3(signature = (graph, config, seed_type, prefetch_depth=2, sampler_threads=1))]
    fn new(
        py: Python<'_>,
        graph: &PyHeteroCsrGraph,
        config: PyHeteroSamplingConfig,
        seed_type: &str,
        prefetch_depth: usize,
        sampler_threads: usize,
    ) -> PyResult<Self> {
        let graph_arc = graph.inner_arc();
        let seed_type_id = graph_arc
            .node_type_id(seed_type)
            .ok_or_else(|| sampling_error(format!("unknown seed type '{seed_type}'")))?;
        let core_config = config.to_core_config(&graph_arc)?;

        let options = loader_options(prefetch_depth, sampler_threads)?;
        let handle = Arc::clone(&graph_arc);
        let inner = compute(py, || {
            HeteroNeighborLoader::hetero(handle, core_config, seed_type_id, options)
        })
        .map_err(|e| {
            build_error(e, |e| {
                pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "Failed to create HeteroNeighborLoader: {e}"
                ))
            })
        })?;

        Ok(Self {
            inner,
            graph: graph_arc,
        })
    }

    /// Submit a batch to be sampled.
    ///
    /// `batch_idx` is caller bookkeeping: it comes back with the result from
    /// `next_batch()`, and any value is accepted, repeats and gaps included.
    ///
    /// Blocks (with the GIL released) when the pipeline is full, until the
    /// consumer drains a result — so interleave `submit()` with `next()`, or
    /// submit from a separate thread. A `shutdown()` from another thread
    /// unblocks it, as does Ctrl-C.
    ///
    /// Args:
    ///     batch_idx: Caller-chosen index for this batch.
    ///     seeds: Seed node IDs of the loader's seed type (numpy uint32,
    ///         numpy int64, or `list[int]`), each below that type's count.
    ///
    /// Raises:
    ///     SamplingError: A seed is out of range, or the loader was shut
    ///         down or a worker failed.
    fn submit(&self, py: Python<'_>, batch_idx: usize, seeds: &Bound<'_, PyAny>) -> PyResult<()> {
        let seeds = crate::error::extract_seed_batch(seeds, self.inner.num_nodes())?;
        crate::prefetch::submit(py, &self.inner, PrefetchWork { batch_idx, seeds })
    }

    /// Get the next sampled subgraph, waiting for it as long as the workers
    /// live.
    ///
    /// Returns:
    ///     HeteroSampledSubgraph: The next prefetched subgraph
    ///     None: Only after `shutdown()`
    ///
    /// Raises:
    ///     RuntimeError: A sampler worker failed.
    fn next(&self, py: Python<'_>) -> PyResult<Option<PyHeteroSampledSubgraph>> {
        Ok(self.next_batch(py)?.map(|(_, subgraph)| subgraph))
    }

    /// Get the next batch with its `batch_idx` (blocking).
    ///
    /// Returns:
    ///     tuple: (batch_idx, HeteroSampledSubgraph) — `batch_idx` as passed
    ///         to `submit()`
    ///     None: Only after `shutdown()`
    ///
    /// Raises:
    ///     RuntimeError: A sampler worker failed.
    fn next_batch(&self, py: Python<'_>) -> PyResult<Option<(usize, PyHeteroSampledSubgraph)>> {
        Ok(crate::prefetch::next(py, &self.inner)?
            .map(|batch| (batch.batch_idx, self.wrap(batch.subgraph))))
    }

    /// Get current prefetch statistics.
    ///
    /// Returns:
    ///     PrefetchStats: Statistics about hit rate, misses, etc.
    ///     (`feature_load_time_ns` stays 0 — this loader samples only).
    fn stats(&self) -> crate::prefetch::PyPrefetchStats {
        crate::prefetch::PyPrefetchStats::snapshot(self.inner.stats())
    }

    /// Get the prefetch depth.
    #[getter]
    fn prefetch_depth(&self) -> usize {
        self.inner.prefetch_depth()
    }

    /// Shut the sampler pool down and join its threads.
    ///
    /// Safe to call from any thread, and more than once. Called
    /// automatically when the object is garbage collected.
    fn shutdown(&self, py: Python<'_>) {
        py.detach(|| self.inner.shutdown());
    }

    fn __repr__(&self) -> String {
        format!(
            "HeteroNeighborLoader(prefetch_depth={})",
            self.inner.prefetch_depth()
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
