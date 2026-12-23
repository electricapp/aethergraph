//! Async CSR graph with io_uring for parallel neighbor reads from NVMe.
//!
//! **The Problem**: Billion-scale graphs don't fit in RAM. When training GNNs, we need
//! to fetch neighbors for many nodes simultaneously, but synchronous disk I/O is too slow
//! and leaves the GPU starved.
//!
//! **The Solution**:
//! - Store CSR graph in file on NVMe
//! - Use io_uring (Linux) to issue many parallel async reads
//! - Batched I/O hides NVMe latency, keeping GPU fed
//!
//! Where io_uring is unavailable, positional reads on the blocking pool take
//! over.

use super::csr::NodeId;
use crate::internal::mmap::CsrFile;
use anyhow::{Context, Result};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;
use tracing::{debug, trace};

#[cfg(target_os = "linux")]
use std::os::unix::io::AsRawFd;

/// Longest single io_uring read. Linux moves at most 2 GiB less a page per
/// read, so a longer neighbor list is split.
#[cfg(target_os = "linux")]
const MAX_READ_BYTES: usize = 1 << 30;

/// Async CSR graph backed by NVMe storage with io_uring.
///
/// The offsets array is held in memory; neighbor lists stay in the file and
/// are read on demand. Destinations are not range-checked: they are what the
/// file holds.
///
/// On Linux a batch is submitted to one io_uring together, through a
/// registered descriptor.
pub struct AsyncCsrGraph {
    graph: Arc<CsrFile>,

    /// Pool of io_uring handles for concurrent batch reads (Linux only)
    #[cfg(target_os = "linux")]
    uring_pool: Option<AdjacencyRings>,
}

#[cfg(target_os = "linux")]
type AdjacencyRings = crate::internal::uring::RingPool<
    crate::internal::uring::UringHandle<crate::internal::uring::OneThread>,
>;

impl CsrFile {
    /// A zeroed buffer for `node`'s neighbors and the file offset they are
    /// read from. Empty for an out-of-range node.
    fn neighbor_buffer(&self, node: NodeId) -> (Vec<NodeId>, u64) {
        let idx = node as usize;
        if idx >= self.num_nodes() {
            return (Vec::new(), 0);
        }
        let (start, end) = (self.offsets[idx], self.offsets[idx + 1]);
        let at = self.edges_start + start * size_of::<NodeId>() as u64;
        (vec![0; (end - start) as usize], at)
    }
}

impl AsyncCsrGraph {
    /// Load graph from disk for async access.
    ///
    /// Reads the offsets array into memory, keeps the file open for async
    /// neighbor reads via io_uring. The open, the offsets read (8 GB for a
    /// billion nodes), its validation, and the ring setup all run on the
    /// blocking pool, never on a runtime worker.
    pub async fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        tokio::task::spawn_blocking(move || Self::load_blocking(&path))
            .await
            .context("graph load task failed")?
    }

    fn load_blocking(path: &Path) -> Result<Self> {
        debug!("Loading async graph from {}", path.display());
        let graph = Arc::new(CsrFile::open(path)?);
        #[cfg(target_os = "linux")]
        let uring_pool = Self::setup_uring(&graph);
        Ok(Self {
            graph,
            #[cfg(target_os = "linux")]
            uring_pool,
        })
    }

    /// Lanes for concurrent batches to interleave across. Each ring is built
    /// on the thread that will own it — see
    /// [`RingPool`](crate::internal::uring::RingPool).
    ///
    /// Reads go through the page cache: adjacency rows vary in length, and
    /// O_DIRECT wants every offset and length aligned.
    #[cfg(target_os = "linux")]
    fn setup_uring(graph: &Arc<CsrFile>) -> Option<AdjacencyRings> {
        use crate::internal::uring::{default_lanes, open_ring};

        let graph = Arc::clone(graph);
        AdjacencyRings::new(default_lanes(), "aethergraph-adj-ring", move |_| {
            open_ring(&graph.file)
        })
    }

    /// Get number of nodes
    pub fn num_nodes(&self) -> usize {
        self.graph.num_nodes()
    }

    /// Get number of edges
    pub fn num_edges(&self) -> usize {
        self.graph.offsets[self.num_nodes()] as usize
    }

    /// True when `batch_neighbors` uses the io_uring fast path, false when it
    /// falls back to tokio spawn_blocking pread (non-Linux, or when ring
    /// setup failed e.g. under seccomp).
    /// Exposed so perf tests can confirm which path they actually exercised.
    pub fn io_uring_active(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.uring_pool.is_some()
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// Get degree of a node (number of neighbors)
    #[inline]
    pub fn degree(&self, node: NodeId) -> usize {
        let idx = node as usize;
        if idx >= self.num_nodes() {
            return 0;
        }
        // Offsets were proven monotone at load.
        (self.graph.offsets[idx + 1] - self.graph.offsets[idx]) as usize
    }

    /// Async read neighbors for a single node: a [`Self::batch_neighbors`]
    /// of one.
    pub async fn neighbors(&self, node: NodeId) -> Result<Vec<NodeId>> {
        let mut batch = self.batch_neighbors(&[node]).await?;
        Ok(batch.pop().unwrap_or_default())
    }

    /// Batch read neighbors for many nodes in parallel, in input order.
    /// Out-of-range nodes read as empty.
    ///
    /// On Linux the reads go to io_uring together, so the drive's internal
    /// parallelism serves them at once; elsewhere, or without a ring, they
    /// spread over the blocking pool.
    pub async fn batch_neighbors(&self, nodes: &[NodeId]) -> Result<Vec<Vec<NodeId>>> {
        debug!("Batch reading neighbors for {} nodes", nodes.len());
        #[cfg(target_os = "linux")]
        if let Some(pool) = &self.uring_pool {
            return self.batch_neighbors_io_uring(pool, nodes).await;
        }
        self.batch_neighbors_tokio(nodes).await
    }

    /// io_uring implementation (Linux only).
    ///
    /// Runs on the thread that owns the ring, so no tokio blocking-pool slot
    /// is held and the ring keeps its single submitter.
    #[cfg(target_os = "linux")]
    async fn batch_neighbors_io_uring(
        &self,
        pool: &AdjacencyRings,
        nodes: &[NodeId],
    ) -> Result<Vec<Vec<NodeId>>> {
        let graph = Arc::clone(&self.graph);
        let nodes = nodes.to_vec();
        pool.submit(move |handle| {
            // io_uring DMAs straight into each result Vec's typed backing —
            // no byte-buffer temporaries, decode pass or second copy. The
            // heap allocations behind the inner Vecs are address-stable even
            // as the outer Vec grows, so the read pointers stay valid.
            let mut results: Vec<Vec<NodeId>> = Vec::with_capacity(nodes.len());
            let mut reads: Vec<(u64, *mut u8, usize)> = Vec::with_capacity(nodes.len());
            for &node in &nodes {
                let (mut neighbors, at) = graph.neighbor_buffer(node);
                reads.extend(split_read(at, &mut neighbors, MAX_READ_BYTES));
                results.push(neighbors);
            }
            if !reads.is_empty() {
                // SAFETY: each ptr in `reads` points into a result Vec's heap
                // allocation, which lives until this closure returns;
                // batch_read reaps every submitted completion before
                // returning — on success AND on error.
                unsafe {
                    crate::internal::uring::batch_read(handle, graph.file.as_raw_fd(), &reads)?;
                };
            }
            trace!("Completed {} reads via io_uring", reads.len());
            Ok(results)
        })
        .await
        .context("io_uring lane thread stopped before answering")?
    }

    /// Tokio fallback implementation - still async but not io_uring.
    ///
    /// One blocking task per core-sized chunk of nodes, each running a
    /// pread loop — one task and one syscall per node would put a
    /// blocking-pool dispatch in front of every read, and for a 1000-node
    /// batch that overhead dominates whenever pages are cached.
    async fn batch_neighbors_tokio(&self, nodes: &[NodeId]) -> Result<Vec<Vec<NodeId>>> {
        trace!("Using tokio fallback for batch read (not io_uring)");
        if nodes.is_empty() {
            return Ok(Vec::new());
        }
        let parallelism = std::thread::available_parallelism()
            .map(std::num::NonZero::get)
            .unwrap_or(4)
            .min(nodes.len());
        let tasks: Vec<_> = nodes
            .chunks(nodes.len().div_ceil(parallelism))
            .map(|chunk| {
                let chunk = chunk.to_vec();
                let graph = Arc::clone(&self.graph);
                tokio::task::spawn_blocking(move || {
                    let read = |&node: &NodeId| {
                        let (mut neighbors, at) = graph.neighbor_buffer(node);
                        graph
                            .file
                            .read_exact_at(bytemuck::cast_slice_mut(&mut neighbors), at)
                            .context("failed to read from file")?;
                        Ok(neighbors)
                    };
                    chunk.iter().map(read).collect::<Result<Vec<_>>>()
                })
            })
            .collect();

        let mut results = Vec::with_capacity(nodes.len());
        for task in tasks {
            results.extend(task.await.context("blocking task failed")??);
        }
        Ok(results)
    }
}

/// The reads that fill `buf` from file offset `at`, each at most `max` bytes.
#[cfg(any(target_os = "linux", test))]
fn split_read(
    mut at: u64,
    buf: &mut [NodeId],
    max: usize,
) -> impl Iterator<Item = (u64, *mut u8, usize)> {
    let bytes: &mut [u8] = bytemuck::cast_slice_mut(buf);
    bytes.chunks_mut(max).map(move |piece| {
        let read = (at, piece.as_mut_ptr(), piece.len());
        at += piece.len() as u64;
        read
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Graph, save_graph};
    use tempfile::NamedTempFile;

    async fn create_test_graph_file() -> NamedTempFile {
        let edges = vec![
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 2),
            (1, 3),
            (2, 3),
            (2, 4),
            (3, 4),
        ];
        let graph = Graph::from_edges(5, &edges, None).unwrap();

        let temp_file = NamedTempFile::new().unwrap();
        save_graph(&graph, temp_file.path()).unwrap();

        temp_file
    }

    #[tokio::test]
    async fn test_async_neighbors() {
        let temp_file = create_test_graph_file().await;
        let graph = AsyncCsrGraph::load(temp_file.path()).await.unwrap();

        let neighbors = graph.neighbors(0).await.unwrap();
        assert_eq!(neighbors.len(), 3);
        assert!(neighbors.contains(&1));
        assert!(neighbors.contains(&2));
        assert!(neighbors.contains(&3));
    }

    #[tokio::test]
    async fn test_batch_neighbors() {
        let temp_file = create_test_graph_file().await;
        let graph = AsyncCsrGraph::load(temp_file.path()).await.unwrap();

        let batch = graph.batch_neighbors(&[0, 1, 2]).await.unwrap();

        assert_eq!(batch.len(), 3);
        assert_eq!(batch[0].len(), 3); // node 0 has 3 neighbors
        assert_eq!(batch[1].len(), 2); // node 1 has 2 neighbors
        assert_eq!(batch[2].len(), 2); // node 2 has 2 neighbors
    }

    #[tokio::test]
    async fn test_large_batch() {
        let temp_file = create_test_graph_file().await;
        let graph = AsyncCsrGraph::load(temp_file.path()).await.unwrap();

        // Simulate GNN sampling: fetch neighbors for 100 nodes in parallel
        let nodes: Vec<NodeId> = (0..100).map(|i| i % 5).collect();
        let batch = graph.batch_neighbors(&nodes).await.unwrap();

        assert_eq!(batch.len(), 100);
    }

    #[tokio::test]
    async fn test_reads_match_the_graph_and_ignore_unknown_nodes() {
        let temp_file = create_test_graph_file().await;
        let want = crate::load_graph(temp_file.path()).unwrap();
        let graph = AsyncCsrGraph::load(temp_file.path()).await.unwrap();
        println!("io_uring active: {}", graph.io_uring_active());
        assert_eq!((graph.num_nodes(), graph.num_edges()), (5, 8));
        let batch = graph.batch_neighbors(&[3, 99, 0, 4]).await.unwrap();
        for (got, node) in batch.iter().zip([3, 99, 0, 4]) {
            assert_eq!(got, want.neighbors(node));
            assert_eq!(graph.degree(node), got.len());
            assert_eq!(&graph.neighbors(node).await.unwrap(), got);
        }
    }

    #[test]
    fn test_long_reads_split_into_adjacent_pieces() {
        let mut buf = vec![0u32; 10];
        let base = buf.as_mut_ptr() as usize;
        let reads: Vec<_> = split_read(100, &mut buf, 16)
            .map(|(at, ptr, len)| (at, ptr as usize - base, len))
            .collect();
        assert_eq!(reads, [(100, 0, 16), (116, 16, 16), (132, 32, 8)]);
        assert_eq!(split_read(100, &mut [], 16).count(), 0);
    }
}
