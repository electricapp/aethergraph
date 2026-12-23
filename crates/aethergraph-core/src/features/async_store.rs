//! Async feature store with io_uring for parallel feature reads from NVMe.
//!
//! TB-scale node features do not fit in RAM, and loading them through a
//! mapping blocks a thread per page fault. This store issues a batch's reads
//! together instead, from the best tier the host and the file allow:
//!
//! 1. NVMe passthrough (`nvme-passthru`): device commands, no block layer.
//! 2. io_uring through O_DIRECT, when the payload offset and the row size are
//!    multiples of what the device requires.
//! 3. io_uring through the page cache, for any other layout.
//! 4. Positional reads on the blocking pool, where there is no usable ring.

use super::header::FeatureHeader;
use super::rows::{RowFile, RowIds};
use super::store::{FeatureLoadTelemetry, LoadTimer, TelemetryCells};
use crate::graph::NodeId;
use anyhow::{Context, Result};
use std::path::Path;
use std::sync::Arc;
use tracing::{debug, trace};

/// Async feature store backed by NVMe.
///
/// Reads the format [`save_features`](super::save_features) writes. On
/// Linux, batches go to io_uring lanes with registered descriptors and
/// landing buffers, each lane owned by one thread.
pub struct AsyncFeatureStore {
    rows: Arc<RowFile>,

    /// Lanes for concurrent `get_batch` calls to interleave across. `None`
    /// when the host has no usable ring.
    #[cfg(target_os = "linux")]
    rings: Option<super::gather::RowRings>,

    /// Optional telemetry collector
    telemetry: Option<Arc<TelemetryCells>>,
}

impl AsyncFeatureStore {
    /// Load feature store from disk for async access.
    ///
    /// The opens, the device probes and the ring setup run on the blocking
    /// pool, never on a runtime worker.
    pub async fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        tokio::task::spawn_blocking(move || Self::load_blocking(&path))
            .await
            .context("feature load task failed")?
    }

    fn load_blocking(path: &Path) -> Result<Self> {
        debug!("Loading async feature store from {}", path.display());
        let rows = Arc::new(RowFile::open(path)?);
        #[cfg(target_os = "linux")]
        let rings = super::gather::RowRings::open(&rows, "aethergraph-feat-ring");
        #[cfg(all(target_os = "linux", feature = "nvme-passthru"))]
        let rings = rings.map(super::gather::RowRings::with_passthrough);
        Ok(Self {
            #[cfg(target_os = "linux")]
            rings,
            rows,
            telemetry: None,
        })
    }

    /// Enable telemetry tracking
    pub fn with_telemetry(mut self) -> Self {
        self.telemetry = Some(Arc::new(TelemetryCells::default()));
        self
    }

    /// Get telemetry statistics
    pub fn telemetry(&self) -> Option<FeatureLoadTelemetry> {
        self.telemetry.as_ref().map(|t| t.snapshot())
    }

    fn header(&self) -> &FeatureHeader {
        self.rows.header()
    }

    /// Get number of nodes
    pub fn num_nodes(&self) -> usize {
        self.header().num_nodes
    }

    /// Get feature dimension
    pub fn feature_dim(&self) -> usize {
        self.header().feature_dim.get()
    }

    /// Get features for a single node (async).
    ///
    /// One row is one positional read on the blocking pool: a ring would
    /// add a hop and overlap nothing. Use [`get_batch`](Self::get_batch) for
    /// more than one.
    pub async fn get(&self, node: NodeId) -> Result<Vec<f32>> {
        let timer = LoadTimer::start(&self.telemetry);
        let node = self.header().check(&[node])?.into_owned();
        let rows = Arc::clone(&self.rows);
        let features = tokio::task::spawn_blocking(move || rows.read(&node))
            .await
            .context("feature read task failed")??;
        timer.finish_single(self.feature_dim());
        Ok(features)
    }

    /// Get features for multiple nodes in batch (async, parallel), as one
    /// row-major buffer in `nodes` order.
    pub async fn get_batch(&self, nodes: &[NodeId]) -> Result<Vec<f32>> {
        trace!("Batch loading {} node features (async)", nodes.len());
        let timer = LoadTimer::start(&self.telemetry);
        let ids = Arc::new(self.header().check(nodes)?.into_owned());
        let features = self.gather(ids).await?;
        timer.finish_batch(nodes.len(), self.feature_dim());
        Ok(features)
    }

    async fn gather(&self, nodes: Arc<RowIds<'static>>) -> Result<Vec<f32>> {
        #[cfg(target_os = "linux")]
        if let Some(rings) = &self.rings
            && let Some(features) = rings.gather(&nodes).await?
        {
            return Ok(features);
        }
        self.positional_gather(nodes).await
    }

    /// Gather with positional reads, one contiguous chunk of the batch per
    /// core.
    ///
    /// One task per node would put a blocking-pool dispatch (~µs) and a Vec
    /// allocation in front of every read — for a 1000-node batch that
    /// overhead dominates the preads whenever pages are cached.
    async fn positional_gather(&self, nodes: Arc<RowIds<'static>>) -> Result<Vec<f32>> {
        let len = nodes.len();
        if len == 0 {
            return Ok(Vec::new());
        }
        let cores = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
        let chunk = len.div_ceil(cores);
        let tasks: Vec<_> = (0..len)
            .step_by(chunk)
            .map(|at| {
                let (rows, nodes) = (Arc::clone(&self.rows), Arc::clone(&nodes));
                tokio::task::spawn_blocking(move || {
                    if at == 0 {
                        rows.hint(&nodes);
                    }
                    rows.read(&nodes.slice(at..(at + chunk).min(len)))
                })
            })
            .collect();

        let mut features = Vec::with_capacity(len * self.feature_dim());
        for task in tasks {
            features.extend(task.await.context("feature read task failed")??);
        }
        Ok(features)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::{save_features, save_features_bf16, save_features_f16};

    fn rows(num_nodes: usize, dim: usize) -> Vec<f32> {
        (0..num_nodes * dim)
            .map(|i| i as f32 * 0.25 - 7.0)
            .collect()
    }

    /// Every read path — single rows, batches with repeats, and whichever
    /// tier the host selects (io_uring + O_DIRECT, buffered ring, pread) —
    /// must agree with the source rows for every on-disk dtype.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn gathers_match_the_source_for_every_dtype() {
        let dir = tempfile::tempdir().unwrap();
        // 128 f32 lanes = 512-byte rows: the O_DIRECT-compatible layout,
        // so on Linux this also covers the aligned ring path.
        let (num_nodes, dim) = (700usize, 128usize);
        let src = rows(num_nodes, dim);
        let nodes: Vec<NodeId> = vec![0, 699, 3, 3, 350, 1, 2, 698];

        for (name, tol) in [("f32", 0.0f32), ("f16", 0.01), ("bf16", 0.05)] {
            let path = dir.path().join(format!("{name}.bin"));
            match name {
                "f32" => save_features(&path, &src, num_nodes, dim).unwrap(),
                "f16" => save_features_f16(&path, &src, num_nodes, dim).unwrap(),
                _ => save_features_bf16(&path, &src, num_nodes, dim).unwrap(),
            }
            let store = AsyncFeatureStore::load(&path).await.unwrap();
            assert_eq!((store.num_nodes(), store.feature_dim()), (num_nodes, dim));

            let close = |got: &[f32], node: NodeId| {
                let want = &src[node as usize * dim..(node as usize + 1) * dim];
                got.iter()
                    .zip(want)
                    .all(|(g, w)| (g - w).abs() <= tol * w.abs().max(1.0))
            };
            for &node in &nodes {
                let row = store.get(node).await.unwrap();
                assert!(close(&row, node), "{name}: single row {node}");
            }
            let batch = store.get_batch(&nodes).await.unwrap();
            assert_eq!(batch.len(), nodes.len() * dim);
            for (i, &node) in nodes.iter().enumerate() {
                assert!(
                    close(&batch[i * dim..(i + 1) * dim], node),
                    "{name}: batch row {i} (node {node})"
                );
            }
        }
    }

    /// When the rings turn out unable to serve the file, positional reads
    /// return the same rows, for O_DIRECT layouts and others.
    #[cfg(target_os = "linux")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn positional_reads_take_over_from_the_rings() {
        let dir = tempfile::tempdir().unwrap();
        for dim in [1024usize, 3] {
            let path = dir.path().join("f.bin");
            save_features_f16(&path, &rows(500, dim), 500, dim).unwrap();
            let store = AsyncFeatureStore::load(&path).await.unwrap();
            let nodes: Vec<NodeId> = (0..700).map(|i| i * 13 % 500).collect();
            let want = store.get_batch(&nodes).await.unwrap();
            if let Some(rings) = &store.rings {
                rings.disable();
            }
            for _ in 0..3 {
                assert!(store.get_batch(&nodes).await.unwrap() == want, "dim {dim}");
            }
        }
    }

    /// Rows that are not a multiple of any O_DIRECT alignment take the
    /// buffered paths and must still read correctly.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn unaligned_rows_read_through_the_buffered_paths() {
        let dir = tempfile::tempdir().unwrap();
        let (num_nodes, dim) = (300usize, 3usize);
        let src = rows(num_nodes, dim);
        let path = dir.path().join("odd.bin");
        save_features(&path, &src, num_nodes, dim).unwrap();

        let store = AsyncFeatureStore::load(&path).await.unwrap();
        assert_eq!(store.get(17).await.unwrap(), &src[51..54]);
        let batch = store.get_batch(&[299, 0, 299]).await.unwrap();
        assert_eq!(&batch[0..3], &src[897..900]);
        assert_eq!(&batch[3..6], &src[0..3]);
        assert_eq!(&batch[6..9], &src[897..900]);
        assert!(store.get_batch(&[]).await.unwrap().is_empty());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn out_of_range_nodes_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f.bin");
        save_features(&path, rows(10, 128), 10, 128).unwrap();
        let store = AsyncFeatureStore::load(&path).await.unwrap();
        assert!(store.get(10).await.is_err());
        assert!(store.get_batch(&[0, 10]).await.is_err());
    }
}
