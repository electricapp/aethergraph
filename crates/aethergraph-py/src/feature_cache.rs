use aethergraph_core::features::{FeatureCache, FeatureCacheConfig};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_async_runtimes::tokio::future_into_py;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;

use crate::error::{NodeIds, cache_error, copy_array1};

/// Python wrapper for FeatureCacheConfig.
#[pyclass(name = "FeatureCacheConfig", from_py_object)]
#[derive(Clone)]
pub struct PyFeatureCacheConfig {
    inner: FeatureCacheConfig,
}

#[pymethods]
impl PyFeatureCacheConfig {
    /// Create a new feature cache configuration.
    ///
    /// Args:
    ///     gpu_capacity: Maximum number of features in GPU cache
    ///     cpu_capacity: Maximum number of features in CPU cache
    ///     feature_dim: Feature vector dimension
    ///     nvme_path: Path to NVMe storage for cold features. Required —
    ///         every inserted row is written to a file in this directory.
    ///     cold_store_path: Optional feature-store file to compress into a
    ///         resident backing tier. With it, a node in no other tier
    ///         decompresses out of its block instead of raising, so the
    ///         cache becomes a complete feature source. Sparse or repetitive
    ///         features shrink many times over; dense float embeddings
    ///         barely compress, so the tier costs nearly the raw matrix.
    ///     cold_level: zstd level for that tier (1-22, default 12).
    ///
    /// Returns:
    ///     FeatureCacheConfig: Configuration object
    ///
    /// Raises:
    ///     ValueError: If nvme_path is missing, feature_dim is 0, both
    ///         capacities are 0, or cold_level is out of range.
    #[new]
    #[pyo3(signature = (gpu_capacity=10_000, cpu_capacity=1_000_000, feature_dim=128, nvme_path=None, cold_store_path=None, cold_level=12))]
    fn new(
        gpu_capacity: usize,
        cpu_capacity: usize,
        feature_dim: usize,
        nvme_path: Option<PathBuf>,
        cold_store_path: Option<PathBuf>,
        cold_level: i32,
    ) -> PyResult<Self> {
        let Some(feature_dim) = NonZeroUsize::new(feature_dim) else {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "feature_dim must be > 0",
            ));
        };
        if gpu_capacity == 0 && cpu_capacity == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "at least one of gpu_capacity / cpu_capacity must be > 0",
            ));
        }
        let Some(nvme_path) = nvme_path else {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "nvme_path is required: the cache spills cold features to it, \
                 e.g. FeatureCacheConfig(nvme_path=\"/tmp/feature_cache\")",
            ));
        };
        if !(1..=22).contains(&cold_level) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "cold_level must be in 1..=22",
            ));
        }
        Ok(Self {
            inner: FeatureCacheConfig {
                gpu_capacity,
                cpu_capacity,
                cold_store_path,
                cold_level,
                ..FeatureCacheConfig::new(nvme_path, feature_dim)
            },
        })
    }

    #[getter]
    fn gpu_capacity(&self) -> usize {
        self.inner.gpu_capacity
    }

    #[getter]
    fn cpu_capacity(&self) -> usize {
        self.inner.cpu_capacity
    }

    #[getter]
    fn feature_dim(&self) -> usize {
        self.inner.feature_dim.get()
    }

    #[getter]
    fn nvme_path(&self) -> String {
        self.inner.nvme_path.to_string_lossy().into_owned()
    }

    #[getter]
    fn cold_store_path(&self) -> Option<String> {
        self.inner
            .cold_store_path
            .as_ref()
            .map(|p| p.to_string_lossy().to_string())
    }

    #[getter]
    fn cold_level(&self) -> i32 {
        self.inner.cold_level
    }

    fn __repr__(&self) -> String {
        format!(
            "FeatureCacheConfig(gpu_capacity={}, cpu_capacity={}, feature_dim={}, nvme_path={})",
            self.inner.gpu_capacity,
            self.inner.cpu_capacity,
            self.inner.feature_dim,
            self.inner.nvme_path.display()
        )
    }
}

/// A feature row argument: a float32 array, copied in one pass, or any
/// sequence of floats.
#[derive(FromPyObject)]
enum FeatureRow<'py> {
    Array(PyReadonlyArray1<'py, f32>),
    Sequence(Vec<f32>),
}

impl FeatureRow<'_> {
    fn into_vec(self) -> PyResult<Vec<f32>> {
        match self {
            Self::Array(row) => copy_array1(row),
            Self::Sequence(row) => Ok(row),
        }
    }
}

/// Python wrapper for FeatureCache.
#[pyclass(name = "FeatureCache")]
pub struct PyFeatureCache {
    inner: Arc<FeatureCache>,
}

#[pymethods]
impl PyFeatureCache {
    /// Create a new feature cache (async constructor).
    ///
    /// Args:
    ///     config: FeatureCacheConfig with capacity and dimension settings
    ///
    /// Returns:
    ///     asyncio.Future: Resolves to the FeatureCache
    ///
    /// Example:
    ///     config = FeatureCacheConfig(nvme_path="/tmp/feature_cache")
    ///     cache = await FeatureCache.create(config)
    #[staticmethod]
    fn create<'py>(py: Python<'py>, config: PyFeatureCacheConfig) -> PyResult<Bound<'py, PyAny>> {
        future_into_py(py, async move {
            let cache = FeatureCache::new(config.inner)
                .await
                .map_err(|e| cache_error(format!("Failed to create feature cache: {e}")))?;

            Ok(Self {
                inner: Arc::new(cache),
            })
        })
    }

    /// Get features for a single node (async).
    ///
    /// Args:
    ///     node: Node ID
    ///
    /// Returns:
    ///     numpy.ndarray: Feature vector (dtype=float32)
    ///
    /// GIL: the returned future releases the GIL while it awaits the
    /// underlying I/O, so other Python threads run concurrently. The GIL is
    /// reacquired only to materialize the numpy result.
    fn get<'py>(&self, py: Python<'py>, node: u32) -> PyResult<Bound<'py, PyAny>> {
        let cache = Arc::clone(&self.inner);

        future_into_py(py, async move {
            let features = cache
                .get(node)
                .await
                .map_err(|e| cache_error(format!("Failed to get features for node {node}: {e}")))?;

            Ok(Python::attach(|py| {
                PyArray1::from_vec(py, features).unbind().into_any()
            }))
        })
    }

    /// Get features for multiple nodes in batch (async).
    ///
    /// This is more efficient than calling get() multiple times.
    ///
    /// Args:
    ///     nodes: List, integer numpy array, or CPU tensor of node IDs
    ///
    /// Returns:
    ///     numpy.ndarray: Feature matrix with shape [len(nodes), feature_dim] (dtype=float32)
    ///
    /// # Async/GIL contract
    /// The future returned by `future_into_py` runs the inner `async move`
    /// block on the `pyo3-async-runtimes` tokio runtime. The GIL is released
    /// across `cache.get_batch(...).await`. The `Python::attach(|py| ...)`
    /// block at the end reacquires the GIL on the worker thread purely to
    /// materialize the numpy result — `pyo3-async-runtimes` guarantees this
    /// is sound for any task it drives. Do not hand-spawn the inner future
    /// onto a different runtime, or `Python::attach` may panic.
    fn get_batch<'py>(&self, py: Python<'py>, nodes: NodeIds) -> PyResult<Bound<'py, PyAny>> {
        let nodes = nodes.into_vec();
        let cache = Arc::clone(&self.inner);
        let feature_dim = self.inner.feature_dim();

        future_into_py(py, async move {
            let flat = cache
                .get_batch(&nodes)
                .await
                .map_err(|e| cache_error(format!("Failed to get batch features: {e}")))?;

            Python::attach(|py| {
                let array_2d = PyArray1::from_vec(py, flat)
                    .reshape([nodes.len(), feature_dim])
                    .map_err(|e| cache_error(format!("Failed to reshape array: {e}")))?;

                Ok(array_2d.unbind().into_any())
            })
        })
    }

    /// Insert features for a node into the cache (async), replacing any row
    /// the node already has.
    ///
    /// Once the future completes, every later read returns the new row. A
    /// read that overlaps it returns the old row or the new one, never a mix.
    ///
    /// Args:
    ///     node: Node ID
    ///     features: Feature vector as numpy array or list
    fn insert<'py>(
        &self,
        py: Python<'py>,
        node: u32,
        features: FeatureRow<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let cache = Arc::clone(&self.inner);
        let features = features.into_vec()?;

        future_into_py(py, async move {
            cache
                .insert(node, features)
                .await
                .map_err(|e| cache_error(format!("Failed to insert features: {e}")))?;

            Ok(())
        })
    }

    /// Get cache statistics.
    ///
    /// Returns:
    ///     dict: Dictionary with keys:
    ///         - gpu_hits: Rows served from the GPU tier
    ///         - cpu_hits: Rows served from the CPU tier
    ///         - nvme_hits: Rows read from NVMe; a node repeated in one
    ///           batch is read once
    ///         - cold_hits: Rows read from the compressed backing tier
    ///         - misses: Number of cache misses
    ///         - evictions: Number of evictions
    ///         - gpu_hit_rate: GPU hit rate percentage
    ///         - cpu_hit_rate: CPU hit rate percentage
    ///         - total_requests: Total number of requests
    fn stats(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let stats = self.inner.stats();

        let total_requests = stats.total_requests();

        let gpu_hit_rate = if total_requests > 0 {
            (stats.gpu_hits as f64 / total_requests as f64) * 100.0
        } else {
            0.0
        };

        let cpu_hit_rate = if total_requests > 0 {
            (stats.cpu_hits as f64 / total_requests as f64) * 100.0
        } else {
            0.0
        };

        let dict = PyDict::new(py);
        dict.set_item("gpu_hits", stats.gpu_hits)?;
        dict.set_item("cpu_hits", stats.cpu_hits)?;
        dict.set_item("nvme_hits", stats.nvme_hits)?;
        dict.set_item("cold_hits", stats.cold_hits)?;
        dict.set_item("misses", stats.misses)?;
        dict.set_item("evictions", stats.evictions)?;
        dict.set_item("gpu_hit_rate", gpu_hit_rate)?;
        dict.set_item("cpu_hit_rate", cpu_hit_rate)?;
        dict.set_item("total_requests", total_requests)?;

        Ok(dict.into())
    }

    /// Print hit rates and tier occupancy through Python's `print`, so a
    /// redirected `sys.stdout` or a notebook receives them.
    fn print_stats(&self, py: Python<'_>) -> PyResult<()> {
        py.import("builtins")?
            .call_method1("print", (self.inner.summary(),))?;
        Ok(())
    }

    /// `cache[node]` — awaitable shorthand for `cache.get(node)`.
    ///
    /// Returns the future; users still need to `await` it. Matches the
    /// `__getitem__` shape PyG users expect from feature stores.
    fn __getitem__<'py>(&self, py: Python<'py>, node: u32) -> PyResult<Bound<'py, PyAny>> {
        self.get(py, node)
    }

    fn __repr__(&self) -> String {
        let stats = self.inner.stats();
        format!(
            "FeatureCache(gpu_hits={}, cpu_hits={}, nvme_hits={}, misses={})",
            stats.gpu_hits, stats.cpu_hits, stats.nvme_hits, stats.misses
        )
    }
}

impl PyFeatureCache {
    /// Get a reference to the inner FeatureCache (for internal use).
    pub fn inner(&self) -> &FeatureCache {
        &self.inner
    }
}
