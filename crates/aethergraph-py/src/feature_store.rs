//! Python bindings for FeatureStore with zero-copy numpy integration.

use aethergraph_core::{
    FeatureData as CoreFeatureData, FeatureStore as CoreFeatureStore, NodeId,
    create_features as core_create_features, save_feature_data as core_save_feature_data,
    save_features as core_save_features, save_features_bf16 as core_save_features_bf16,
    save_features_f16 as core_save_features_f16,
};
use numpy::ndarray::{ArrayView1, ArrayView2, Dimension};
use numpy::{PyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use std::path::{Path, PathBuf};

use crate::error::NodeIds;

/// Clear the array's WRITEABLE flag, so Python writes raise ValueError
/// instead of faulting on read-only mapped pages.
///
/// Goes through numpy: rust-numpy only clears it under an exclusive borrow of
/// the base object, which every view of one store shares.
fn read_only<D: Dimension>(
    array: Bound<'_, PyArray<f32, D>>,
) -> PyResult<Bound<'_, PyArray<f32, D>>> {
    array.call_method1("setflags", (false,))?;
    Ok(array)
}

/// Python wrapper for FeatureStore (memory-mapped feature access).
///
/// # Zero-Copy Integration
/// - Returns numpy arrays that reference mmap'd memory (no copy)
/// - Perfect for TB-scale features that don't fit in RAM
/// - Automatic OS paging from NVMe as needed
///
/// # Example
/// ```python
/// from aethergraph import FeatureStore, save_features
/// import numpy as np
///
/// # Create features
/// features = np.random.randn(100000, 768).astype(np.float32)
/// save_features("features.bin", features)
///
/// # Load with zero-copy mmap
/// store = FeatureStore.load("features.bin")
/// print(f"{store.num_nodes} nodes, {store.feature_dim} dims")
///
/// # Get features for sampled nodes (batch optimized)
/// sampled_nodes = [0, 100, 1000, 5000]
/// batch_features = store.get_batch(sampled_nodes)  # shape: [4, 768]
/// ```
#[pyclass(name = "FeatureStore")]
pub struct PyFeatureStore {
    pub(crate) inner: CoreFeatureStore,
}

#[pymethods]
impl PyFeatureStore {
    /// Load features from file (memory-mapped, zero-copy).
    ///
    /// # Arguments
    /// - path: Path to feature file created with save_features()
    /// - telemetry: Enable telemetry tracking (default: False)
    ///
    /// # Performance
    /// - O(1) load time (just mmaps the file)
    /// - No data copied into memory
    /// - ~100ns per node access if in cache, ~10μs if on NVMe
    ///
    /// # Example
    /// ```python
    /// store = FeatureStore.load("features.bin", telemetry=True)
    /// # ... do feature loading ...
    /// stats = store.telemetry()
    /// print(f"Throughput: {stats.throughput_gb_per_sec():.2f} GB/s")
    /// ```
    #[staticmethod]
    #[pyo3(signature = (path, telemetry=false))]
    fn load(py: Python<'_>, path: PathBuf, telemetry: bool) -> PyResult<Self> {
        let mut inner = py
            .detach(|| CoreFeatureStore::load(&path))
            .map_err(|e| PyOSError::new_err(format!("Failed to load features: {e}")))?;

        if telemetry {
            inner = inner.with_telemetry();
        }

        Ok(Self { inner })
    }

    /// Load features demand-paged from disk with a bounded resident set.
    ///
    /// Unlike `load`, which maps the file and lets the kernel decide what
    /// stays in RAM, this registers the region with `userfaultfd` and
    /// pages it in on demand, holding at most `budget_pages` pages. Pass
    /// `degrees` (one entry per node) to make eviction degree-weighted, so
    /// a hub node's pages outlive a leaf's.
    ///
    /// # Arguments
    /// - path: Path to feature file created with save_features()
    /// - budget_pages: Maximum resident pages (page size is typically 4096)
    /// - degrees: Optional per-node degrees driving retention
    /// - telemetry: Enable telemetry tracking (default: False)
    ///
    /// Requires Linux 5.11, or an older kernel with
    /// `vm.unprivileged_userfaultfd=1` or CAP_SYS_PTRACE; raises OSError
    /// elsewhere, where `load` is the fallback.
    ///
    /// Raises ValueError when `degrees` does not hold one entry per node.
    ///
    /// `get` returns a copy of the row, and `features()` raises: the pages
    /// can fail to load after a view is handed out.
    #[cfg(all(target_os = "linux", feature = "uffd"))]
    #[staticmethod]
    #[pyo3(signature = (path, budget_pages, degrees=None, telemetry=false))]
    fn load_paged(
        py: Python<'_>,
        path: PathBuf,
        budget_pages: usize,
        degrees: Option<PyReadonlyArray1<'_, u32>>,
        telemetry: bool,
    ) -> PyResult<Self> {
        use aethergraph_core::{PageWeights, parse_feature_header, uffd_page_size};

        let failed = |e: anyhow::Error| PyOSError::new_err(format!("Failed to page features: {e}"));
        let degrees = degrees.map(crate::error::copy_array1).transpose()?;
        let mut inner = py.detach(|| {
            let weights = match degrees {
                None => PageWeights::default(),
                Some(degrees) => {
                    let file = std::fs::File::open(&path).map_err(|e| failed(e.into()))?;
                    let header = parse_feature_header(&file).map_err(failed)?;
                    if degrees.len() != header.num_nodes {
                        return Err(PyValueError::new_err(format!(
                            "degrees holds {} entries, the store has {} nodes",
                            degrees.len(),
                            header.num_nodes
                        )));
                    }
                    PageWeights::from_node_degrees(
                        &degrees,
                        header.features_start_offset,
                        header.feature_size,
                        uffd_page_size(),
                    )
                }
            };
            CoreFeatureStore::load_paged(&path, budget_pages, std::sync::Arc::new(weights))
                .map_err(failed)
        })?;

        if telemetry {
            inner = inner.with_telemetry();
        }

        Ok(Self { inner })
    }

    /// Pager counters as `(faults, evictions)`, or None for a store opened
    /// with `load` rather than `load_paged`.
    #[cfg(all(target_os = "linux", feature = "uffd"))]
    fn pager_stats(&self) -> Option<(u64, u64)> {
        self.inner.pager_stats()
    }

    /// Get telemetry statistics (if enabled).
    ///
    /// Returns None if telemetry not enabled.
    fn telemetry(&self) -> Option<crate::feature_telemetry::PyFeatureLoadTelemetry> {
        self.inner
            .telemetry()
            .map(|t| crate::feature_telemetry::PyFeatureLoadTelemetry { inner: t })
    }

    /// Get number of nodes
    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    /// Get feature dimension
    #[getter]
    fn feature_dim(&self) -> usize {
        self.inner.feature_dim()
    }

    /// Get features for a single node (zero-copy; copied for a store opened
    /// with `load_paged`).
    ///
    /// # Returns
    /// Read-only numpy array of shape [feature_dim] (float32), viewing the
    /// mmap'd file. Writing to it raises ValueError.
    ///
    /// # Example
    /// ```python
    /// features = store.get(node_id)  # shape: [768]
    /// ```
    fn get<'py>(slf: Bound<'py, Self>, node: NodeId) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let py = slf.py();
        if slf.borrow().inner.is_paged() {
            let this = slf.borrow();
            let store = &this.inner;
            // Without the GIL: this may wait on storage.
            let row = py
                .detach(|| {
                    let mut row = vec![0f32; store.feature_dim()];
                    store.get_into(node, &mut row).map(|()| row)
                })
                .map_err(|e| PyValueError::new_err(format!("{e:#}")))?;
            return read_only(PyArray1::from_vec(py, row));
        }

        // Lift the (ptr, len) out of the borrow so we can move `slf` into the
        // numpy container after the borrow ends.
        let (ptr, len) = {
            let store = slf.borrow();
            let features = store
                .inner
                .get(node)
                .map_err(|e| PyValueError::new_err(format!("{e}")))?;
            (features.as_ptr(), features.len())
        };

        // SAFETY: `ptr`/`len` describe a slice into the mmap owned by `inner`.
        // The mmap is stable for the FeatureStore's lifetime and is never
        // reallocated. Passing `slf` as the numpy container increfs the
        // PyFeatureStore so the mmap outlives the returned array.
        let view = unsafe { ArrayView1::from_shape_ptr(len, ptr) };
        // SAFETY: same backing mmap; `slf.into_any()` is the lifetime anchor.
        read_only(unsafe { PyArray1::borrow_from_array(&view, slf.into_any()) })
    }

    /// Get features for multiple nodes in batch (optimized).
    ///
    /// # Arguments
    /// - nodes: List, integer numpy array, or CPU tensor of node IDs. An ID
    ///   that is not a node of the store raises `ValueError`.
    ///
    /// # Returns
    /// numpy array of shape [len(nodes), feature_dim] (float32)
    ///
    /// # Performance
    /// - Vectorized batch loading (better than individual gets)
    /// - ~1-10ms for 1000 nodes depending on cache hits
    ///
    /// # Example
    /// ```python
    /// sampled_nodes = np.array([0, 10, 100, 1000], dtype=np.int64)
    /// batch = store.get_batch(sampled_nodes)  # shape: [4, feature_dim]
    /// ```
    fn get_batch<'py>(
        &self,
        py: Python<'py>,
        nodes: NodeIds,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let nodes = nodes.into_vec();
        let rows = py
            .detach(|| self.inner.get_batch(&nodes))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        PyArray1::from_vec(py, rows).reshape([nodes.len(), self.inner.feature_dim()])
    }

    /// Get all features as a 2D array (zero-copy when possible).
    ///
    /// # Returns
    /// Read-only numpy array of shape [num_nodes, feature_dim] (float32),
    /// viewing the mmap'd file. Writing to it raises ValueError.
    ///
    /// # Warning
    /// Only use this if features fit in RAM! For large graphs, use get_batch() instead.
    /// Raises ValueError for a store opened with `load_paged`.
    ///
    /// # Example
    /// ```python
    /// all_features = store.features()  # shape: [num_nodes, feature_dim]
    /// ```
    fn features<'py>(slf: Bound<'py, Self>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (ptr, num_nodes, feature_dim) = {
            let store = slf.borrow();
            let features = store
                .inner
                .features()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            let num_nodes = store.inner.num_nodes();
            let feature_dim = store.inner.feature_dim();
            debug_assert_eq!(features.len(), num_nodes * feature_dim);
            (features.as_ptr(), num_nodes, feature_dim)
        };

        // SAFETY: `ptr` points to `num_nodes * feature_dim` contiguous f32s in
        // the mmap inside `inner`. The mmap is stable and never reallocated.
        // Passing `slf` as the container keeps the PyFeatureStore — and thus
        // the mmap — alive for as long as Python holds the array.
        let view = unsafe { ArrayView2::from_shape_ptr((num_nodes, feature_dim), ptr) };
        // SAFETY: same backing mmap; `slf.into_any()` is the lifetime anchor.
        read_only(unsafe { PyArray2::borrow_from_array(&view, slf.into_any()) })
    }

    fn __repr__(&self) -> String {
        format!(
            "FeatureStore(num_nodes={}, feature_dim={})",
            self.inner.num_nodes(),
            self.inner.feature_dim()
        )
    }
}

/// Save features to file (memory-mapped format).
///
/// # Arguments
/// - path: Output file path
/// - features: numpy array of shape [num_nodes, feature_dim] (float32)
///
/// # File Format
/// Simple binary format with 32-byte header + raw f32 data.
/// Compatible with both FeatureStore (sync) and AsyncFeatureStore (async).
///
/// # Performance
/// - ~1-2 GB/s write throughput
/// - Single-file format (no fragmentation)
///
/// # Example
/// ```python
/// import numpy as np
/// from aethergraph import save_features
///
/// features = np.random.randn(100000, 768).astype(np.float32)
/// save_features("features.bin", features)
/// ```
///
/// `dtype` selects the on-disk element type:
/// - `"f32"` (default): full precision, 4 bytes/element
/// - `"f16"`: half the bytes; range is ~6e-5 to 65504, so small
///   magnitudes flush to zero and large ones saturate
/// - `"bf16"`: half the bytes with f32's exponent range, ~3 decimal
///   digits of precision — the right choice for embeddings trained in
///   bf16
#[pyfunction]
#[pyo3(signature = (path, features, dtype="f32"))]
fn save_features(
    py: Python<'_>,
    path: PathBuf,
    features: PyReadonlyArray2<f32>,
    dtype: &str,
) -> PyResult<()> {
    let save: fn(&Path, &[f32], usize, usize) -> anyhow::Result<()> = match dtype {
        "f32" => |path, rows, n, dim| core_save_features(path, rows, n, dim),
        "f16" => |path, rows, n, dim| core_save_features_f16(path, rows, n, dim),
        "bf16" => |path, rows, n, dim| core_save_features_bf16(path, rows, n, dim),
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown dtype {other:?}: expected \"f32\", \"f16\", or \"bf16\""
            )));
        }
    };

    let features_array = features.as_array();
    let shape = features_array.shape();
    let num_nodes = shape[0];
    let feature_dim = shape[1];

    // C-contiguous input (the overwhelmingly common case) materializes with
    // one bulk memcpy via `as_slice`; only genuinely non-contiguous views
    // fall back to element iteration, which yields C order regardless of
    // the source layout.
    let features_vec: Vec<f32> = match features_array.as_slice() {
        Some(s) => s.to_vec(),
        None => features_array.iter().copied().collect(),
    };

    // The rows are ours now, so the write needs no GIL.
    py.detach(|| save(&path, &features_vec, num_nodes, feature_dim))
        .map_err(|e| PyOSError::new_err(format!("Failed to save features: {e}")))
}

/// Mutable feature data builder for incremental construction.
///
/// # Example
/// ```python
/// from aethergraph import FeatureData
/// import numpy as np
///
/// # Create empty feature data
/// data = FeatureData(num_nodes=1000, feature_dim=128)
///
/// # Set features for each node
/// for node_id in range(1000):
///     features = np.random.randn(128).astype(np.float32)
///     data.set(node_id, features)
///
/// # Save to file
/// data.save("features.bin")
/// ```
#[pyclass(name = "FeatureData")]
pub struct PyFeatureData {
    inner: CoreFeatureData,
}

#[pymethods]
impl PyFeatureData {
    /// Create new empty feature data.
    ///
    /// # Arguments
    /// - num_nodes: Number of nodes
    /// - feature_dim: Feature dimension per node
    #[new]
    fn new(num_nodes: usize, feature_dim: usize) -> Self {
        Self {
            inner: core_create_features(num_nodes, feature_dim),
        }
    }

    /// Get number of nodes
    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.num_nodes as usize
    }

    /// Get feature dimension
    #[getter]
    fn feature_dim(&self) -> usize {
        self.inner.feature_dim as usize
    }

    /// Get features for a node.
    fn get(&self, py: Python, node: NodeId) -> PyResult<Py<PyAny>> {
        let features = self
            .inner
            .get(node)
            .ok_or_else(|| PyValueError::new_err(format!("node {node} out of bounds")))?;

        Ok(PyArray1::from_slice(py, features).unbind().into_any())
    }

    /// Set features for a node.
    ///
    /// # Arguments
    /// - node: Node ID
    /// - features: numpy array of shape [feature_dim] (float32)
    fn set(&mut self, node: NodeId, features: PyReadonlyArray1<f32>) -> PyResult<()> {
        let features_array = features.as_array();

        if features_array.len() != self.inner.feature_dim as usize {
            return Err(PyValueError::new_err(format!(
                "feature dimension mismatch: expected {}, got {}",
                self.inner.feature_dim,
                features_array.len()
            )));
        }

        let slot = self
            .inner
            .get_mut(node)
            .ok_or_else(|| PyValueError::new_err(format!("node {node} out of bounds")))?;

        slot.copy_from_slice(
            features_array
                .as_slice()
                .ok_or_else(|| PyValueError::new_err("features array must be C-contiguous"))?,
        );
        Ok(())
    }

    /// Save to file.
    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        py.detach(|| core_save_feature_data(&path, &self.inner))
            .map_err(|e| PyOSError::new_err(format!("Failed to save features: {e}")))
    }

    fn __repr__(&self) -> String {
        format!(
            "FeatureData(num_nodes={}, feature_dim={})",
            self.inner.num_nodes, self.inner.feature_dim
        )
    }
}

/// Register feature store module with Python
pub fn register_feature_store(_py: Python, parent_module: &Bound<'_, PyModule>) -> PyResult<()> {
    parent_module.add_class::<PyFeatureStore>()?;
    parent_module.add_class::<PyFeatureData>()?;
    parent_module.add_class::<crate::feature_telemetry::PyFeatureLoadTelemetry>()?;
    parent_module.add_function(wrap_pyfunction!(save_features, parent_module)?)?;
    Ok(())
}
