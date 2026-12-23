use aether_graph::{DynamicGraph, InsertError, Snapshot, WalError, Writer};
use aethergraph_core::Graph;
use numpy::PyArray1;
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::path::PathBuf;
use std::sync::Arc;

use crate::error::NodeIds;
use crate::graph::PyCsrGraph;

/// Python wrapper for the lock-free DynamicGraph.
///
/// Supports concurrent edge inserts and neighbor reads for live
/// GNN training on evolving graphs.
///
/// At the Rust level, only one writer may exist at a time; Python callers
/// wait for each other, so multiple threads can call `insert_edge*`.
#[pyclass(name = "DynamicGraph")]
pub struct PyDynamicGraph {
    inner: Arc<DynamicGraph>,
}

impl PyDynamicGraph {
    fn map_insert_err(err: InsertError) -> PyErr {
        match err {
            InsertError::ArenaFull => {
                PyRuntimeError::new_err("C-tree arena is full; compact(arena_mb=...) can make room")
            }
            InsertError::VertexOutOfRange { src, dst } => PyValueError::new_err(format!(
                "edge ({src}, {dst}) references a vertex out of range for this graph"
            )),
            InsertError::WalAppend => PyOSError::new_err("WAL append failed; edge not inserted"),
        }
    }

    fn map_wal_err(err: WalError) -> PyErr {
        match err {
            WalError::Io(e) => PyOSError::new_err(format!("WAL io error: {e}")),
            WalError::BadMagic { found } => PyValueError::new_err(format!(
                "WAL bad magic header: {found:?} — file is not an AetherGraph WAL"
            )),
            WalError::UnknownVersion(v) => {
                PyValueError::new_err(format!("WAL version {v} not supported"))
            }
            WalError::Locked => PyOSError::new_err(
                "WAL file is exclusively locked by another writer (this process \
                 or another); close the other DynamicGraph before reopening",
            ),
            WalError::Corrupt { .. } => PyRuntimeError::new_err(err.to_string()),
            WalError::RecordOutOfRange {
                src,
                dst,
                num_vertices,
            } => PyValueError::new_err(format!(
                "WAL record ({src}, {dst}) exceeds num_vertices {num_vertices}; \
                 reopen with the num_vertices the log was written against"
            )),
            WalError::ReplayArenaFull => PyRuntimeError::new_err(
                "arena filled during WAL replay; reopen with a larger arena_mb",
            ),
        }
    }

    /// Run `insert` in one writer guard and commit it. The commit counts
    /// even when `insert` failed part-way, and its failure outranks: then
    /// nothing at all is durable.
    fn write<T: Send>(
        &self,
        py: Python<'_>,
        insert: impl FnOnce(&mut Writer<'_>) -> Result<T, InsertError> + Send,
    ) -> PyResult<T> {
        py.detach(|| {
            let mut writer = self
                .inner
                .wait_writer()
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            let inserted = insert(&mut writer);
            writer
                .commit()
                .map_err(|e| PyOSError::new_err(format!("{e}; the graph takes no more writes")))?;
            inserted.map_err(Self::map_insert_err)
        })
    }

    /// Parse an arena size: 1 MiB up to [`DynamicGraph::MAX_ARENA_BYTES`].
    fn parse_arena(arena_mb: usize) -> PyResult<usize> {
        let max_mb = DynamicGraph::MAX_ARENA_BYTES >> 20;
        if arena_mb == 0 || arena_mb > max_mb {
            return Err(PyValueError::new_err(format!(
                "arena_mb must be in 1..={max_mb}, got {arena_mb}"
            )));
        }
        Ok(arena_mb << 20)
    }

    /// Parse the graph dimensions at the edge: vertex ids are u32.
    fn parse_dims(num_vertices: usize, arena_mb: usize) -> PyResult<usize> {
        if num_vertices > u32::MAX as usize {
            return Err(PyValueError::new_err(format!(
                "num_vertices {num_vertices} exceeds the u32 vertex id range"
            )));
        }
        Self::parse_arena(arena_mb)
    }

    /// Pair two equal-length id arrays into edges.
    fn edge_pairs(src: NodeIds, dst: NodeIds) -> PyResult<Vec<(u32, u32)>> {
        let (src, dst) = (src.into_vec(), dst.into_vec());
        if src.len() != dst.len() {
            return Err(PyValueError::new_err(format!(
                "src and dst must have the same length, got {} and {}",
                src.len(),
                dst.len()
            )));
        }
        Ok(src.into_iter().zip(dst).collect())
    }
}

/// Bounds-check a vertex id so out-of-range reads raise `ValueError` instead
/// of reading as empty.
fn check_vertex(vertex: u32, num_vertices: usize) -> PyResult<()> {
    if (vertex as usize) < num_vertices {
        return Ok(());
    }
    Err(PyValueError::new_err(format!(
        "vertex {vertex} out of range for graph with {num_vertices} vertices"
    )))
}

/// Freeze one commit into a static CSR graph. Runs without the GIL, so other
/// Python threads (e.g. concurrent inserters) keep going.
fn freeze(py: Python<'_>, snap: &Snapshot<Arc<DynamicGraph>>) -> PyResult<PyCsrGraph> {
    let graph = crate::compute(py, || {
        let (offsets, edges) = snap.snapshot_csr();
        Graph::from_csr_arrays(snap.num_vertices(), offsets, edges, None)
    })
    .map_err(|e| crate::error::graph_load_error(format!("snapshot failed: {e}")))?;
    Ok(PyCsrGraph {
        inner: Arc::new(graph),
    })
}

#[pymethods]
impl PyDynamicGraph {
    /// Create an empty dynamic graph.
    ///
    /// Args:
    ///     num_vertices: Number of vertices (fixed at construction).
    ///     arena_mb: Arena capacity in megabytes (default 256).
    #[new]
    #[pyo3(signature = (num_vertices, arena_mb = 256))]
    fn new(num_vertices: usize, arena_mb: usize) -> PyResult<Self> {
        let arena_bytes = Self::parse_dims(num_vertices, arena_mb)?;
        Ok(Self {
            inner: Arc::new(DynamicGraph::new(num_vertices, arena_bytes)),
        })
    }

    /// Build a DynamicGraph from numpy edge arrays.
    ///
    /// Args:
    ///     num_vertices: Number of vertices.
    ///     src: Source vertex IDs, integers of any width.
    ///     dst: Destination vertex IDs, integers of any width.
    ///     arena_mb: Arena capacity in megabytes (default 256).
    ///
    /// Returns:
    ///     DynamicGraph with all edges inserted (duplicates collapse).
    ///
    /// Raises:
    ///     ValueError: Mismatched lengths, an edge referencing a vertex
    ///         >= num_vertices, or dimensions out of range.
    ///     RuntimeError: The arena filled up.
    #[staticmethod]
    #[pyo3(signature = (num_vertices, src, dst, arena_mb = 256))]
    fn from_edges(
        py: Python<'_>,
        num_vertices: usize,
        src: NodeIds,
        dst: NodeIds,
        arena_mb: usize,
    ) -> PyResult<Self> {
        let arena_bytes = Self::parse_dims(num_vertices, arena_mb)?;
        let mut edges = Self::edge_pairs(src, dst)?;
        let graph = py
            .detach(move || DynamicGraph::try_from_edges(num_vertices, &mut edges, arena_bytes))
            .map_err(Self::map_insert_err)?;
        Ok(Self {
            inner: Arc::new(graph),
        })
    }

    /// Open a DynamicGraph backed by an append-only write-ahead log.
    ///
    /// If the WAL at ``path`` already contains records from a previous run,
    /// they are replayed before this returns. If a crash left an unfinished
    /// commit at the end, it is cut off. Every subsequent ``insert_edge*``
    /// call appends to the log and returns once its edges are durable.
    ///
    /// Args:
    ///     path: WAL file path. Created if it does not exist.
    ///     num_vertices: Number of vertices (fixed at construction).
    ///     arena_mb: Arena capacity in megabytes (default 256).
    ///
    /// Raises:
    ///     OSError: I/O failure opening, reading, or writing the WAL, or
    ///         another writer has it open.
    ///     ValueError: File exists but is not a valid AetherGraph WAL
    ///         (bad magic or unsupported version), or a record exceeds
    ///         num_vertices.
    ///     RuntimeError: Records that were already durable are damaged (the
    ///         file is left as it is), or the arena filled up.
    #[staticmethod]
    #[pyo3(signature = (path, num_vertices, arena_mb = 256))]
    fn open_with_wal(
        py: Python<'_>,
        path: PathBuf,
        num_vertices: usize,
        arena_mb: usize,
    ) -> PyResult<Self> {
        let arena_bytes = Self::parse_dims(num_vertices, arena_mb)?;
        let graph = py
            .detach(|| DynamicGraph::open_with_wal(&path, num_vertices, arena_bytes))
            .map_err(Self::map_wal_err)?;
        Ok(Self {
            inner: Arc::new(graph),
        })
    }

    /// Insert a directed edge from src to dst and commit it.
    ///
    /// Returns True if the edge was new, False if it already existed.
    ///
    /// Raises:
    ///     ValueError: src or dst is >= num_vertices.
    ///     RuntimeError: The arena is full, or an earlier commit failed.
    ///     OSError: The WAL could not make the edge durable. The graph takes
    ///         no more writes; reopen it from the WAL.
    fn insert_edge(&self, py: Python<'_>, src: u32, dst: u32) -> PyResult<bool> {
        self.write(py, |w| w.insert_edge(src, dst))
    }

    /// Batch-insert edges from numpy arrays, in one commit.
    ///
    /// Args:
    ///     src: Source vertex IDs, integers of any width.
    ///     dst: Destination vertex IDs, integers of any width.
    ///
    /// Returns:
    ///     Number of new edges inserted (duplicates are skipped).
    ///
    /// Raises:
    ///     ValueError: Mismatched lengths, or an edge referencing a vertex
    ///         >= num_vertices (nothing is inserted).
    ///     RuntimeError: The arena is full: the edges of some sources are in,
    ///         the rest are not, and inserting the batch again is safe. Or an
    ///         earlier commit failed.
    ///     OSError: The WAL could not make the batch durable. The graph takes
    ///         no more writes; reopen it from the WAL.
    fn insert_edges(&self, py: Python<'_>, src: NodeIds, dst: NodeIds) -> PyResult<u64> {
        let mut edges = Self::edge_pairs(src, dst)?;
        self.write(py, |w| w.insert_edges(&mut edges))
    }

    /// Repack every neighbor list into a fresh arena, optionally of another
    /// size: the way to keep inserting once the arena is full.
    ///
    /// Needs the graph to itself. Release every GraphSnapshot first, and make
    /// no other call on this graph until it returns.
    ///
    /// Args:
    ///     arena_mb: New arena capacity in megabytes (default: unchanged).
    ///
    /// Raises:
    ///     ValueError: arena_mb out of range.
    ///     RuntimeError: A GraphSnapshot is alive, another call is running,
    ///         the edges do not fit arena_mb, or an earlier commit failed.
    ///         The graph is unchanged.
    #[pyo3(signature = (arena_mb = None))]
    fn compact(&mut self, py: Python<'_>, arena_mb: Option<usize>) -> PyResult<()> {
        let bytes = arena_mb.map(Self::parse_arena).transpose()?;
        let graph = Arc::get_mut(&mut self.inner).ok_or_else(|| {
            PyRuntimeError::new_err("cannot compact while a GraphSnapshot is alive")
        })?;
        py.detach(|| match bytes {
            Some(bytes) => graph.compact_with_capacity(bytes),
            None => graph.compact(),
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// Degree (number of outgoing edges) for a vertex.
    ///
    /// Raises ValueError if the vertex is out of range.
    fn degree(&self, vertex: u32) -> PyResult<usize> {
        check_vertex(vertex, self.inner.num_vertices())?;
        Ok(self.inner.degree(vertex))
    }

    /// Check whether edge (src -> dst) exists.
    ///
    /// Raises ValueError if src or dst is out of range.
    fn has_edge(&self, src: u32, dst: u32) -> PyResult<bool> {
        check_vertex(src, self.inner.num_vertices())?;
        check_vertex(dst, self.inner.num_vertices())?;
        Ok(self.inner.has_edge(src, dst))
    }

    /// Get sorted neighbor array for a vertex as int64 (PyTorch compatible).
    ///
    /// Raises ValueError if the vertex is out of range.
    fn neighbors<'py>(&self, py: Python<'py>, vertex: u32) -> PyResult<Bound<'py, PyArray1<i64>>> {
        check_vertex(vertex, self.inner.num_vertices())?;
        let mut out = Vec::with_capacity(self.inner.degree(vertex));
        self.inner.for_each_chunk(vertex, |chunk| {
            out.extend(chunk.as_slice().iter().map(|&v| i64::from(v)));
        });
        Ok(PyArray1::from_vec(py, out))
    }

    /// Get sorted neighbor array for a vertex as uint32.
    ///
    /// Raises ValueError if the vertex is out of range.
    fn neighbors_u32<'py>(
        &self,
        py: Python<'py>,
        vertex: u32,
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        check_vertex(vertex, self.inner.num_vertices())?;
        let mut out = Vec::new();
        self.inner.neighbors_into(vertex, &mut out);
        Ok(PyArray1::from_vec(py, out))
    }

    /// Number of vertices (fixed at construction).
    #[getter]
    fn num_vertices(&self) -> usize {
        self.inner.num_vertices()
    }

    /// Total number of edges.
    #[getter]
    fn num_edges(&self) -> u64 {
        self.inner.num_edges()
    }

    /// Arena bytes currently used.
    #[getter]
    fn arena_used(&self) -> usize {
        self.inner.arena_used()
    }

    /// Arena total capacity in bytes.
    #[getter]
    fn arena_capacity(&self) -> usize {
        self.inner.arena_capacity()
    }

    /// Current epoch — the monotonic version counter advanced once per
    /// successful commit.
    /// Pin this before a multi-source read to coordinate consistency with
    /// other subsystems sharing the same `EpochClock`.
    #[getter]
    fn current_epoch(&self) -> u64 {
        self.inner.current_epoch().as_u64()
    }

    /// Acquire a pinned snapshot of the latest committed state.
    ///
    /// The snapshot is immutable and strictly serializable: it reflects
    /// every commit up to its epoch and never changes, while inserts keep
    /// running concurrently. Reads on it are lock-free and gate-free.
    /// Holding it defers arena recycling of its state — drop it when done.
    fn acquire(&self) -> PyGraphSnapshot {
        PyGraphSnapshot {
            snap: self.inner.acquire_owned(),
        }
    }

    /// Create a frozen CSR snapshot for use with NeighborSampler/NeighborLoader:
    /// ``acquire().to_static()``.
    ///
    /// Reflects exactly the commits up to one epoch, however many inserts run
    /// meanwhile. O(V + E) time — call once per epoch, not per batch.
    fn snapshot(&self, py: Python<'_>) -> PyResult<PyCsrGraph> {
        freeze(py, &self.inner.acquire_owned())
    }

    fn __len__(&self) -> usize {
        self.inner.num_vertices()
    }

    fn __repr__(&self) -> String {
        format!(
            "DynamicGraph(num_vertices={}, num_edges={}, arena={}/{}MB)",
            self.inner.num_vertices(),
            self.inner.num_edges(),
            self.inner.arena_used() / (1024 * 1024),
            self.inner.arena_capacity() / (1024 * 1024),
        )
    }

    fn __str__(&self) -> String {
        self.__repr__()
    }
}

/// Pinned, immutable snapshot of a DynamicGraph at one committed epoch.
///
/// Reads are lock-free and gate-free; concurrent inserts never move it.
/// Holding it defers arena recycling of its state.
#[pyclass(name = "GraphSnapshot", frozen)]
pub struct PyGraphSnapshot {
    snap: Snapshot<Arc<DynamicGraph>>,
}

#[pymethods]
impl PyGraphSnapshot {
    /// Epoch of the commit this snapshot reflects.
    #[getter]
    fn epoch(&self) -> u64 {
        self.snap.epoch().as_u64()
    }

    #[getter]
    fn num_vertices(&self) -> usize {
        self.snap.num_vertices()
    }

    /// Edge count as of this snapshot's commit.
    #[getter]
    fn num_edges(&self) -> u64 {
        self.snap.num_edges()
    }

    /// Degree of a vertex at this snapshot's epoch.
    ///
    /// Raises ValueError if the vertex is out of range.
    fn degree(&self, vertex: u32) -> PyResult<usize> {
        check_vertex(vertex, self.snap.num_vertices())?;
        Ok(self.snap.degree(vertex))
    }

    /// Check whether edge (src -> dst) existed at this snapshot's epoch.
    ///
    /// Raises ValueError if src or dst is out of range.
    fn has_edge(&self, src: u32, dst: u32) -> PyResult<bool> {
        check_vertex(src, self.snap.num_vertices())?;
        check_vertex(dst, self.snap.num_vertices())?;
        Ok(self.snap.has_edge(src, dst))
    }

    /// Sorted neighbor array as int64 (PyTorch compatible).
    ///
    /// Raises ValueError if the vertex is out of range.
    fn neighbors<'py>(&self, py: Python<'py>, vertex: u32) -> PyResult<Bound<'py, PyArray1<i64>>> {
        check_vertex(vertex, self.snap.num_vertices())?;
        let mut out = Vec::with_capacity(self.snap.degree(vertex));
        self.snap.for_each_chunk(vertex, |chunk| {
            out.extend(chunk.as_slice().iter().map(|&v| i64::from(v)));
        });
        Ok(PyArray1::from_vec(py, out))
    }

    /// Sorted neighbor array as uint32.
    ///
    /// Raises ValueError if the vertex is out of range.
    fn neighbors_u32<'py>(
        &self,
        py: Python<'py>,
        vertex: u32,
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        check_vertex(vertex, self.snap.num_vertices())?;
        let mut out = Vec::new();
        self.snap.neighbors_into(vertex, &mut out);
        Ok(PyArray1::from_vec(py, out))
    }

    /// Freeze this snapshot into a static CSR graph.
    fn to_static(&self, py: Python<'_>) -> PyResult<PyCsrGraph> {
        freeze(py, &self.snap)
    }

    fn __len__(&self) -> usize {
        self.snap.num_vertices()
    }

    fn __repr__(&self) -> String {
        format!(
            "GraphSnapshot(epoch={}, num_vertices={}, num_edges={})",
            self.snap.epoch().as_u64(),
            self.snap.num_vertices(),
            self.snap.num_edges(),
        )
    }
}
