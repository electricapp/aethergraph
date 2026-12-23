use aethergraph_core::{
    Delimiter, EdgeList, EdgeTextError, EdgeTextFormat, Graph, GraphValidationMode, LoadOptions,
    NodeId, Storage, graph_info, load_graph_with, read_edge_text, save_graph,
    save_graph_compressed,
};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use std::path::PathBuf;
use std::sync::Arc;

use crate::compute;
use crate::error::{NodeIds, copy_array1, graph_load_error};

/// Python wrapper for Graph.
///
/// This exposes the high-performance Rust graph structure to Python
/// with zero-copy access to neighbor data.
///
/// A row lists the nodes a node aggregates from: sampling expands seed `u`
/// to the `dst` of every edge `(u, dst)`. `HeteroCsrGraph` follows PyG
/// instead and expands `dst` to `src`.
#[pyclass(name = "CsrGraph")]
pub struct PyCsrGraph {
    pub(crate) inner: Arc<Graph>,
}

#[pymethods]
impl PyCsrGraph {
    /// Load a graph from disk.
    ///
    /// Single entry point; pick mmap vs owned via the `storage` argument.
    ///
    /// Args:
    ///     path: Path to graph file.
    ///     storage: One of:
    ///         - `"auto"` (default) — mmap-backed for a flat file, decoded
    ///           into RAM for a compressed one.
    ///         - `"mmap"` — explicit mmap-backed; topology stays on disk and
    ///           is paged in on access. Rejects compressed files.
    ///         - `"owned"` — read the whole file into RAM at load time.
    ///     validation: One of:
    ///         - `"auto"` (default) — `"offsets_only"` for files >512 MiB,
    ///           `"full"` for smaller. Mmap path uses `"offsets_only"`.
    ///         - `"header_only"` — check the header, the file length and the
    ///           first and last offset; read nothing else.
    ///         - `"offsets_only"` — also check that CSR offsets are monotonic.
    ///         - `"full"` — additionally verify the checksum, that every
    ///           neighbor ID is in range, and that every weight is finite and
    ///           non-negative.
    ///
    /// Returns:
    ///     CsrGraph: Loaded graph instance.
    ///
    /// Raises:
    ///     GraphLoadError: If `path` cannot be read, the file is corrupt, or
    ///         validation fails.
    #[staticmethod]
    #[pyo3(signature = (path, *, storage = "auto", validation = "auto"))]
    fn load(py: Python<'_>, path: PathBuf, storage: &str, validation: &str) -> PyResult<Self> {
        let options = LoadOptions {
            storage: parse_storage(storage)?,
            validation: parse_validation(validation)?,
        };
        // Reading + validating the file is O(E) I/O and touches no Python
        // state; release the GIL so other Python threads keep running.
        let graph = compute(py, || load_graph_with(&path, options))
            .map_err(|e| graph_load_error(format!("Failed to load graph ({storage}): {e:#}")))?;
        Ok(Self::own(graph))
    }

    /// Node and edge counts of a graph file, flat or compressed, from its
    /// 32-byte header alone.
    ///
    /// Returns:
    ///     tuple[int, int]: (num_nodes, num_edges)
    ///
    /// Raises:
    ///     GraphLoadError: If `path` cannot be read or is not a graph file.
    #[staticmethod]
    fn file_shape(path: PathBuf) -> PyResult<(usize, usize)> {
        let info = graph_info(&path)
            .map_err(|e| graph_load_error(format!("Failed to read graph header: {e:#}")))?;
        Ok((info.num_nodes, info.num_edges))
    }

    /// Create a graph from edge arrays.
    ///
    /// Edges are regrouped by source, so an edge's position in the graph is
    /// not its position in the input unless `src` was already sorted.
    /// `weights` and `timestamps` move with their edges. For any other
    /// per-edge array use `from_edges_with_order`.
    ///
    /// Args:
    ///     num_nodes: Number of nodes in the graph
    ///     src: Source node IDs, any integer dtype
    ///     dst: Destination node IDs, any integer dtype
    ///     weights: Edge weights in input order (float32), finite and
    ///         non-negative
    ///     timestamps: Edge timestamps in input order (float64), no NaN
    ///
    /// Returns:
    ///     CsrGraph: New graph instance
    #[staticmethod]
    #[pyo3(signature = (num_nodes, src, dst, weights=None, *, timestamps=None))]
    fn from_edges(
        py: Python<'_>,
        num_nodes: usize,
        src: NodeIds,
        dst: NodeIds,
        weights: Option<PyReadonlyArray1<f32>>,
        timestamps: Option<PyReadonlyArray1<f64>>,
    ) -> PyResult<Self> {
        let edges = OwnedEdges::copy(src, dst, weights, timestamps)?;
        // Release the GIL across the O(E) CSR construct.
        compute(py, || Graph::from_edge_list(num_nodes, &edges.list()?))
            .map(Self::own)
            .map_err(|e| graph_load_error(format!("Failed to create graph: {e:#}")))
    }

    /// `from_edges`, also returning where each edge came from.
    ///
    /// `order[i]` is the input index of the edge at CSR position `i`. Edge
    /// IDs reported by sampling (`edge_ids`, `e_id`) are CSR positions, so
    /// input-order edge data reads as `edge_attr[order[e_id]]`.
    ///
    /// Returns:
    ///     tuple[CsrGraph, numpy.ndarray]: The graph and `order` (int64,
    ///     length num_edges)
    #[staticmethod]
    #[pyo3(signature = (num_nodes, src, dst, weights=None, *, timestamps=None))]
    fn from_edges_with_order<'py>(
        py: Python<'py>,
        num_nodes: usize,
        src: NodeIds,
        dst: NodeIds,
        weights: Option<PyReadonlyArray1<f32>>,
        timestamps: Option<PyReadonlyArray1<f64>>,
    ) -> PyResult<(Self, Bound<'py, PyArray1<i64>>)> {
        let edges = OwnedEdges::copy(src, dst, weights, timestamps)?;
        let (graph, order) = compute(py, || {
            let (graph, order) = Graph::from_edge_list_with_order(num_nodes, &edges.list()?)?;
            // int64 is what numpy and torch index with.
            let order: Vec<i64> = order.into_iter().map(|i| i as i64).collect();
            anyhow::Ok((graph, order))
        })
        .map_err(|e| graph_load_error(format!("Failed to create graph: {e:#}")))?;
        Ok((Self::own(graph), PyArray1::from_vec(py, order)))
    }

    /// Create a graph from a text edge list: one `source destination` pair
    /// per line, further fields ignored, `#` starting a comment.
    ///
    /// Args:
    ///     path: Text file to read
    ///     num_nodes: Number of nodes in the graph
    ///     delimiter: `"tab"`, `"comma"`, `"space"` (any run of whitespace)
    ///         or a single character. Detected from the first data line when
    ///         omitted.
    ///     skip_lines: Leading lines to ignore
    ///
    /// Raises:
    ///     ValueError: The delimiter is invalid or lines are malformed;
    ///         `args` then holds one message per line, at most ten.
    ///     OSError: The file cannot be read.
    #[staticmethod]
    #[pyo3(signature = (path, num_nodes, *, delimiter=None, skip_lines=0))]
    fn from_edge_text(
        py: Python<'_>,
        path: PathBuf,
        num_nodes: usize,
        delimiter: Option<&str>,
        skip_lines: usize,
    ) -> PyResult<Self> {
        let delimiter = delimiter
            .map(str::parse::<Delimiter>)
            .transpose()
            .map_err(PyValueError::new_err)?;
        let format = EdgeTextFormat {
            num_nodes,
            delimiter,
            skip_lines,
        };
        let (src, dst) = compute(py, || {
            read_edge_text(std::fs::File::open(&path)?, &format, |_| {})
        })
        .map_err(|e| match e {
            EdgeTextError::Io(e) => PyErr::from(e),
            EdgeTextError::Malformed(lines) => match PyTuple::new(py, lines) {
                Ok(args) => PyValueError::new_err(args.unbind()),
                Err(e) => e,
            },
        })?;
        compute(py, || Graph::from_src_dst(num_nodes, &src, &dst, None))
            .map(Self::own)
            .map_err(|e| graph_load_error(format!("Failed to create graph: {e:#}")))
    }

    /// Compute Rabbit Order permutation for improved cache locality.
    ///
    /// Returns:
    ///     numpy.ndarray: uint32 array where perm[new_id] = old_id.
    ///
    /// Raises:
    ///     GraphLoadError: If the graph's edges fail validation.
    fn reorder_rabbit<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let perm = compute(py, || self.inner.reorder_rabbit())
            .map_err(|e| graph_load_error(format!("Rabbit Order failed: {e:#}")))?;
        Ok(PyArray1::from_vec(py, perm))
    }

    /// Rabbit Order community of every node.
    ///
    /// Returns:
    ///     numpy.ndarray: uint32 partition id per node, dense from 0.
    ///
    /// Raises:
    ///     GraphLoadError: If the graph's edges fail validation.
    fn rabbit_partitions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let parts = compute(py, || self.inner.rabbit_partitions())
            .map_err(|e| graph_load_error(format!("Rabbit Order failed: {e:#}")))?;
        Ok(PyArray1::from_vec(py, parts))
    }

    /// Rabbit Order permutation and partitions from one community pass.
    ///
    /// Returns:
    ///     tuple[numpy.ndarray, numpy.ndarray]: (perm, partitions), as from
    ///     `reorder_rabbit()` and `rabbit_partitions()`.
    ///
    /// Raises:
    ///     GraphLoadError: If the graph's edges fail validation.
    #[allow(clippy::type_complexity)]
    fn reorder_rabbit_with_partitions<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyArray1<u32>>, Bound<'py, PyArray1<u32>>)> {
        let (perm, parts) = compute(py, || self.inner.reorder_rabbit_with_partitions())
            .map_err(|e| graph_load_error(format!("Rabbit Order failed: {e:#}")))?;
        Ok((PyArray1::from_vec(py, perm), PyArray1::from_vec(py, parts)))
    }

    /// Apply a node permutation to create a reordered graph.
    ///
    /// Args:
    ///     perm: Integer array where perm[new_id] = old_id.
    ///
    /// Returns:
    ///     CsrGraph: Reordered graph with improved cache locality.
    fn permute(&self, py: Python<'_>, perm: NodeIds) -> PyResult<Self> {
        let perm_vec = perm.into_vec();
        // Own the permutation before detach (free-threaded safety), then
        // release the GIL across the O(V + E) rebuild.
        let new_graph = compute(py, || self.inner.permute(&perm_vec))
            .map_err(|e| graph_load_error(format!("Permutation failed: {e:#}")))?;
        Ok(Self {
            inner: Arc::new(new_graph),
        })
    }

    /// Save graph to a binary file.
    ///
    /// Args:
    ///     path: Path to save the binary graph file
    ///     compressed: Write the succinct-coded format (Elias-Fano offsets,
    ///         StreamVByte edges) instead of flat arrays. Smallest when each
    ///         node's neighbors are in ascending order. `load` reads either
    ///         format automatically, but a compressed file always loads into
    ///         owned storage, so `storage="mmap"` rejects it.
    ///
    /// Weights and timestamps are stored when the graph has them.
    #[pyo3(signature = (path, *, compressed = false))]
    fn save(&self, py: Python<'_>, path: std::path::PathBuf, compressed: bool) -> PyResult<()> {
        // The O(E) file write touches no Python state; release the GIL.
        compute(py, || {
            if compressed {
                save_graph_compressed(self.inner.as_ref(), &path)
            } else {
                save_graph(self.inner.as_ref(), &path)
            }
        })
        .map_err(|e| graph_load_error(format!("Failed to save graph: {e:#}")))
    }

    /// Number of nodes in the graph.
    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    /// Number of edges in the graph.
    #[getter]
    fn num_edges(&self) -> usize {
        self.inner.num_edges()
    }

    /// Returns the degree (number of outgoing edges) for a node.
    ///
    /// Args:
    ///     node: Node ID (u32)
    ///
    /// Returns:
    ///     int: Number of outgoing edges from this node
    ///
    /// Raises:
    ///     ValueError: If `node` is not below `num_nodes`.
    fn degree(&self, node: u32) -> PyResult<usize> {
        Ok(self.inner.degree(self.node(node)?))
    }

    /// Returns the degree of every node as a numpy array.
    ///
    /// One FFI call and a single pass over the CSR offsets — use this instead
    /// of a per-node `degree()` loop when the whole distribution is needed.
    ///
    /// Returns:
    ///     numpy.ndarray: Per-node degrees, length num_nodes (dtype=uint32)
    fn degrees<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        // O(V) scan over the (possibly mmap'd) offsets; release the GIL.
        let degrees = compute(py, || self.inner.degrees());
        PyArray1::from_vec(py, degrees)
    }

    /// Returns the degree of each node in `nodes`, in input order.
    ///
    /// Unlike `degrees()`, this touches only the requested nodes — the
    /// right shape for a sampled batch, where materializing all
    /// `num_nodes` degrees would dominate the work. Out-of-range nodes
    /// report 0.
    ///
    /// Args:
    ///     nodes: Node IDs, any integer dtype
    ///
    /// Returns:
    ///     numpy.ndarray: Degrees (dtype=uint32), same length as `nodes`
    fn degrees_of<'py>(
        &self,
        py: Python<'py>,
        nodes: NodeIds,
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let nodes = nodes.into_vec();
        // Own the ID list before detach; release the GIL across scattered
        // offsets lookups on a possibly-mmap'd array.
        let degrees = compute(py, || self.inner.degrees_of(&nodes));
        Ok(PyArray1::from_vec(py, degrees))
    }

    /// Returns the neighbor IDs for a given node as a numpy array.
    ///
    /// Args:
    ///     node: Node ID (u32)
    ///
    /// Returns:
    ///     numpy.ndarray: Array of neighbor node IDs (dtype=uint32)
    ///
    /// Raises:
    ///     ValueError: If `node` is not below `num_nodes`.
    fn neighbors<'py>(&self, py: Python<'py>, node: u32) -> PyResult<Bound<'py, PyArray1<u32>>> {
        Ok(PyArray1::from_slice(
            py,
            self.inner.neighbors(self.node(node)?),
        ))
    }

    /// Returns neighbors for multiple nodes in a batch.
    ///
    /// Raises:
    ///     ValueError: If any node is not below `num_nodes`.
    fn batch_neighbors<'py>(
        &self,
        py: Python<'py>,
        nodes: NodeIds,
    ) -> PyResult<Vec<Bound<'py, PyArray1<u32>>>> {
        nodes
            .into_vec()
            .into_iter()
            .map(|node| self.neighbors(py, node))
            .collect()
    }

    /// Returns edge weights for a node's neighbors, if available.
    ///
    /// Raises:
    ///     ValueError: If `node` is not below `num_nodes`.
    fn neighbor_weights<'py>(
        &self,
        py: Python<'py>,
        node: u32,
    ) -> PyResult<Option<Bound<'py, PyArray1<f32>>>> {
        let node = self.node(node)?;
        Ok(self
            .inner
            .neighbor_weights(node)
            .map(|weights| PyArray1::from_slice(py, weights)))
    }

    /// Whether the graph has edge weights.
    #[getter]
    fn has_weights(&self) -> bool {
        self.inner.weights().is_some()
    }

    /// Set edge timestamps, given in CSR order.
    ///
    /// Entry `i` belongs to the edge at CSR position `i`, which is not the
    /// order edges were passed to `from_edges`. Pass input-order timestamps
    /// to `from_edges(..., timestamps=...)` instead.
    ///
    /// Args:
    ///     timestamps: numpy array of f64 timestamps (length must equal
    ///         num_edges, no NaN)
    fn set_timestamps(&mut self, timestamps: PyReadonlyArray1<f64>) -> PyResult<()> {
        let ts = timestamps.as_slice()?.to_vec();
        // `Arc::get_mut` mutates the single shared allocation in place. If a
        // sampler or loader already captured an `inner_arc()` clone, there is
        // more than one owner and we refuse rather than silently deep-copying
        // (which would leave those consumers reading the timestamp-less graph).
        Arc::get_mut(&mut self.inner)
            .ok_or_else(|| {
                pyo3::exceptions::PyRuntimeError::new_err(
                    "cannot set timestamps: the graph is already shared with a sampler/loader; \
                     set timestamps before constructing them",
                )
            })?
            .set_timestamps(ts)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    /// Whether the graph has edge timestamps.
    #[getter]
    fn has_timestamps(&self) -> bool {
        self.inner.has_timestamps()
    }

    /// Returns basic graph statistics.
    fn stats(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let stats = compute(py, || self.inner.stats());

        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("num_nodes", stats.num_nodes)?;
        dict.set_item("num_edges", stats.num_edges)?;
        dict.set_item("max_degree", stats.max_degree)?;
        dict.set_item("avg_degree", stats.avg_degree)?;
        dict.set_item("has_weights", stats.has_weights)?;

        Ok(dict.into())
    }

    /// `len(graph)` returns the number of nodes.
    fn __len__(&self) -> usize {
        self.inner.num_nodes()
    }

    /// `graph[node]` returns the neighbor array (uint32), and iterating a
    /// graph yields every node's in turn.
    ///
    /// The returned numpy array is allocated fresh (a copy of the CSR slice),
    /// so it remains valid even after the graph is dropped or replaced.
    ///
    /// Raises:
    ///     IndexError: If `node` is not below `num_nodes`.
    fn __getitem__<'py>(&self, py: Python<'py>, node: u32) -> PyResult<Bound<'py, PyArray1<u32>>> {
        self.neighbors(py, node)
            .map_err(|e| PyIndexError::new_err(e.value(py).to_string()))
    }

    /// String representation. `__str__` aliases `__repr__` to keep Python
    /// `print()` and the REPL consistent.
    fn __repr__(&self) -> String {
        format!(
            "CsrGraph(num_nodes={}, num_edges={}, weighted={})",
            self.inner.num_nodes(),
            self.inner.num_edges(),
            self.inner.weights().is_some()
        )
    }

    fn __str__(&self) -> String {
        self.__repr__()
    }
}

impl PyCsrGraph {
    fn own(graph: Graph) -> Self {
        Self {
            inner: Arc::new(graph),
        }
    }

    /// `node`, if it is one of this graph's.
    fn node(&self, node: NodeId) -> PyResult<NodeId> {
        let num_nodes = self.inner.num_nodes();
        if (node as usize) < num_nodes {
            Ok(node)
        } else {
            Err(PyValueError::new_err(format!(
                "node {node} out of range for a graph of {num_nodes} nodes"
            )))
        }
    }

    /// Get a reference to the inner Graph (for use by other Rust modules).
    pub fn inner(&self) -> &Graph {
        self.inner.as_ref()
    }

    /// Get a shared Arc to the graph (for zero-copy sharing across loaders).
    pub fn inner_arc(&self) -> Arc<Graph> {
        Arc::clone(&self.inner)
    }
}

/// Edge arrays copied out of numpy, so free-threaded Python cannot free them
/// while a build runs detached.
struct OwnedEdges {
    src: Vec<NodeId>,
    dst: Vec<NodeId>,
    weights: Option<Vec<f32>>,
    timestamps: Option<Vec<f64>>,
}

impl OwnedEdges {
    fn copy(
        src: NodeIds,
        dst: NodeIds,
        weights: Option<PyReadonlyArray1<f32>>,
        timestamps: Option<PyReadonlyArray1<f64>>,
    ) -> PyResult<Self> {
        let (src, dst) = (src.into_vec(), dst.into_vec());
        if src.len() != dst.len() {
            return Err(PyValueError::new_err(format!(
                "src and dst must have the same length, got {} and {}",
                src.len(),
                dst.len()
            )));
        }
        Ok(Self {
            src,
            dst,
            weights: weights.map(copy_array1).transpose()?,
            timestamps: timestamps.map(copy_array1).transpose()?,
        })
    }

    fn list(&self) -> anyhow::Result<EdgeList<'_>> {
        EdgeList::new(
            &self.src,
            &self.dst,
            self.weights.as_deref(),
            self.timestamps.as_deref(),
        )
    }
}

/// `CsrGraph.load`'s `storage` argument, parsed once at the FFI edge.
fn parse_storage(value: &str) -> PyResult<Storage> {
    match value {
        "auto" => Ok(Storage::Auto),
        "mmap" => Ok(Storage::Mapped),
        "owned" => Ok(Storage::Owned),
        _ => Err(PyValueError::new_err(format!(
            "Invalid storage mode '{value}'. Must be one of: auto, mmap, owned"
        ))),
    }
}

/// `CsrGraph.load`'s `validation` argument, parsed once at the FFI edge.
/// `auto` leaves the choice to the core loader.
fn parse_validation(value: &str) -> PyResult<Option<GraphValidationMode>> {
    match value {
        "auto" => Ok(None),
        "header_only" => Ok(Some(GraphValidationMode::HeaderOnly)),
        "offsets_only" => Ok(Some(GraphValidationMode::OffsetsOnly)),
        "full" => Ok(Some(GraphValidationMode::Full)),
        _ => Err(PyValueError::new_err(format!(
            "Invalid validation mode '{value}'. Must be one of: auto, header_only, offsets_only, full"
        ))),
    }
}
