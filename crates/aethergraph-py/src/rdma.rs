//! Python bindings for the GPUDirect RDMA feature connection.

use aether_stream::rdma::gather::{OwnedGpuFeatures, RdmaFeatureGather};
use aethergraph_core::NodeId;
use parking_lot::Mutex;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::sync::Arc;

use crate::error::NodeIds;

/// A connection to a remote feature table, gathering rows into VRAM.
///
/// Connecting opens the NIC, registers VRAM with it and compiles the GPU
/// validation kernel, so keep one for as long as its server is in use and
/// share it between loaders (`NeighborLoader.with_rdma`). Gathers take turns.
/// A connection that fails a gather may stay failed; connect again.
///
/// Args:
///     server_addr: RDMA control plane address ("host:port")
///     gpu_id: CUDA device ordinal the rows land on (default: 0)
///     max_batch_nodes: Expected nodes per gather (default: 65536); a larger
///         one grows the buffers once
///     gid_index: Local GID-table index for RoCEv2 (default: 1, the typical
///         IPv4-mapped GID on Linux; verify with `show_gids`)
///
/// Raises:
///     RuntimeError: The connection could not be set up.
#[pyclass(name = "RdmaFeatures", frozen)]
pub struct PyRdmaFeatures {
    inner: Arc<Mutex<RdmaFeatureGather>>,
    feature_dim: usize,
}

#[pymethods]
impl PyRdmaFeatures {
    #[new]
    #[pyo3(signature = (server_addr, gpu_id=0, max_batch_nodes=65536, gid_index=1))]
    pub fn connect(
        py: Python<'_>,
        server_addr: &str,
        gpu_id: usize,
        max_batch_nodes: usize,
        gid_index: u8,
    ) -> PyResult<Self> {
        // Connecting and pinning can take a while.
        let gather = py
            .detach(|| {
                RdmaFeatureGather::connect(server_addr, gpu_id, max_batch_nodes, gid_index)
                    .map_err(|e| e.to_string())
            })
            .map_err(|e| {
                PyRuntimeError::new_err(format!("Failed to connect RDMA feature gather: {e}"))
            })?;
        Ok(Self {
            feature_dim: gather.feature_dim(),
            inner: Arc::new(Mutex::new(gather)),
        })
    }

    /// Width of the table's rows.
    #[getter]
    pub fn feature_dim(&self) -> usize {
        self.feature_dim
    }

    /// Gather the rows of `nodes` into VRAM.
    ///
    /// Returns:
    ///     PyCapsule: A DLPack float32 tensor `[len(nodes), feature_dim]`
    ///         owning its VRAM, for `torch.from_dlpack()`
    ///
    /// Raises:
    ///     RuntimeError: The gather failed, or a node has no row.
    fn gather(&self, py: Python<'_>, nodes: NodeIds) -> PyResult<Py<PyAny>> {
        let nodes = nodes.into_vec();
        let rows = py
            .detach(|| gather(&self.inner, &nodes))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::dlpack::create_dlpack_capsule(py, rows)
    }

    fn __repr__(&self) -> String {
        format!("RdmaFeatures(feature_dim={})", self.feature_dim)
    }
}

impl PyRdmaFeatures {
    /// The gather step for a loader over a graph of `num_nodes` nodes, all of
    /// which the table must cover: a node past it would fail its batch
    /// mid-epoch.
    pub fn gather_for(
        &self,
        py: Python<'_>,
        num_nodes: usize,
    ) -> PyResult<impl Fn(&[NodeId]) -> anyhow::Result<OwnedGpuFeatures> + Send + Sync + use<>>
    {
        let connection = Arc::clone(&self.inner);
        // Without the GIL: another loader's gather may hold the lock.
        py.detach(|| {
            connection
                .lock()
                .require_nodes(num_nodes)
                .map_err(|e| e.to_string())
        })
        .map_err(PyValueError::new_err)?;
        Ok(move |nodes: &[NodeId]| gather(&connection, nodes))
    }
}

fn gather(
    connection: &Mutex<RdmaFeatureGather>,
    nodes: &[NodeId],
) -> anyhow::Result<OwnedGpuFeatures> {
    connection
        .lock()
        .gather(nodes)
        .map_err(|e| anyhow::anyhow!("RDMA gather failed: {e}"))
}
