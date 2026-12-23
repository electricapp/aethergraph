//! Feature reads for loader worker threads: the page cache for a file that
//! fits in memory, io_uring for one that does not.

use crate::features::FeatureStore;
#[cfg(target_os = "linux")]
use crate::features::rows::RowFile;
use crate::graph::NodeId;
use anyhow::Context;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;
use tracing::debug;

/// A feature file a pool of loader threads reads from.
///
/// Any thread may gather from it through the mapping. A worker that reads
/// batch after batch takes a [`reader`](Self::reader), which for a file too
/// large to stay cached reads through an io_uring of the worker's own.
pub struct SyncFeatureStore {
    mapped: FeatureStore,
    /// The file as rings read it; `None` when the page cache holds it.
    #[cfg(target_os = "linux")]
    uncached: Option<RowFile>,
}

impl SyncFeatureStore {
    /// Load a feature file.
    ///
    /// # Errors
    /// When the file cannot be opened or its header is invalid.
    pub fn load(path: impl AsRef<Path>) -> anyhow::Result<Self> {
        Self::open(path.as_ref(), stays_cached)
    }

    /// `stays_cached` says whether a payload of that many bytes does.
    fn open(path: &Path, stays_cached: impl Fn(usize) -> bool) -> anyhow::Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("failed to open feature file {}", path.display()))?;
        let mapped = FeatureStore::map(&file)?;
        let cached = stays_cached(mapped.payload_bytes());
        debug!(
            num_nodes = mapped.num_nodes(),
            feature_dim = mapped.feature_dim(),
            cached,
            "loaded feature file {}",
            path.display()
        );
        Ok(Self {
            mapped,
            // Over the same descriptor: the rings read the file the mapping
            // shows, whatever the path names by now.
            #[cfg(target_os = "linux")]
            uncached: match cached {
                true => None,
                false => Some(RowFile::over(file)?),
            },
        })
    }

    /// Get feature dimension
    pub fn feature_dim(&self) -> usize {
        self.mapped.feature_dim()
    }

    /// Get number of nodes
    pub fn num_nodes(&self) -> usize {
        self.mapped.num_nodes()
    }

    /// Features of `nodes`, row by row in input order, from the mapping.
    ///
    /// # Errors
    /// When a node is out of range.
    pub fn get_batch(&self, nodes: &[NodeId]) -> anyhow::Result<Vec<f32>> {
        self.mapped.get_batch(nodes)
    }

    /// A reader for the calling thread.
    pub fn reader(self: &Arc<Self>) -> FeatureReader {
        FeatureReader {
            #[cfg(target_os = "linux")]
            lane: self.uncached.as_ref().and_then(RowFile::lane),
            store: Arc::clone(self),
        }
    }
}

/// One thread's way into a [`SyncFeatureStore`]. On Linux it may own an
/// io_uring, which ties it to the thread that made it.
pub struct FeatureReader {
    store: Arc<SyncFeatureStore>,
    /// `None` when the page cache serves this file, or the host or the
    /// filesystem cannot give it a ring.
    #[cfg(target_os = "linux")]
    lane: Option<crate::internal::uring::UringLane>,
}

impl FeatureReader {
    /// Features of `nodes`, row by row in input order.
    ///
    /// # Errors
    /// When a node is out of range, or a read fails.
    pub fn get_batch(&mut self, nodes: &[NodeId]) -> anyhow::Result<Vec<f32>> {
        #[cfg(target_os = "linux")]
        if let (Some(lane), Some(rows)) = (&mut self.lane, &self.store.uncached) {
            use crate::features::gather::uring_gather;
            match uring_gather(lane, rows, &rows.header().check(nodes)?) {
                // The ring was built, but this filesystem cannot serve its
                // reads: the mapping takes over for good.
                Err(e) if crate::internal::uring::is_ring_unsupported(&e) => {
                    tracing::warn!(
                        "io_uring cannot serve this feature file ({e:#}); using the mapping"
                    );
                    self.lane = None;
                }
                rows => return rows,
            }
        }
        self.store.get_batch(nodes)
    }
}

/// Whether the page cache can be expected to hold a payload of `bytes`: up
/// to half of the memory this process may use.
///
/// A gather from cached pages is a memory copy, several times faster than
/// any read, and the first epoch puts them there. Past what memory holds, the
/// cache only churns, and rings read around it.
fn stays_cached(bytes: usize) -> bool {
    bytes as u64 <= memory_limit() / 2
}

/// Physical memory, or this container's share of it.
fn memory_limit() -> u64 {
    let sysconf = |name| {
        // SAFETY: sysconf has no preconditions; a failure is negative.
        u64::try_from(unsafe { libc::sysconf(name) }).unwrap_or(0)
    };
    let physical = sysconf(libc::_SC_PHYS_PAGES) * sysconf(libc::_SC_PAGESIZE);
    // cgroup v2, where a container sees its own group at the root. The file
    // is absent on a bare host and holds "max" when there is no limit.
    std::fs::read_to_string("/sys/fs/cgroup/memory.max")
        .ok()
        .and_then(|limit| limit.trim().parse().ok())
        .map_or(physical, |limit: u64| limit.min(physical))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn rejects_a_header_with_no_payload_offset() {
        // The dtype tag lives at byte 32, so a payload cannot start at 0.
        let mut file = NamedTempFile::new().unwrap();
        file.write_all(b"AETHFEAT").unwrap();
        for word in [2u64, 3, 0] {
            file.write_all(&word.to_le_bytes()).unwrap();
        }
        file.write_all(&[0u8; 24]).unwrap();
        assert!(SyncFeatureStore::load(file.path()).is_err());
    }

    /// Every way a worker may read returns the rows of the file: cached,
    /// through its own ring, and through the mapping once the ring is gone.
    #[test]
    fn readers_agree_however_the_file_is_served() {
        let dir = tempfile::tempdir().unwrap();
        // Rows an O_DIRECT read can serve, and rows it cannot.
        for dim in [1024usize, 3] {
            let path = dir.path().join("f.bin");
            let features: Vec<f32> = (0..500 * dim).map(|v| v as f32).collect();
            crate::features::save_features(&path, &features, 500, dim).unwrap();
            let nodes: Vec<NodeId> = (0..700).map(|i| i * 13 % 500).collect();
            let want: Vec<f32> = nodes
                .iter()
                .flat_map(|&n| &features[n as usize * dim..][..dim])
                .copied()
                .collect();
            for cached in [true, false] {
                let store = Arc::new(SyncFeatureStore::open(&path, |_| cached).unwrap());
                assert!(store.get_batch(&nodes).unwrap() == want);
                std::thread::scope(|s| {
                    for _ in 0..3 {
                        s.spawn(|| {
                            let mut reader = store.reader();
                            for _ in 0..3 {
                                assert!(reader.get_batch(&nodes).unwrap() == want);
                            }
                            assert!(reader.get_batch(&[500]).is_err());
                            #[cfg(target_os = "linux")]
                            {
                                assert!(!cached || reader.lane.is_none());
                                reader.lane = None;
                            }
                            assert!(reader.get_batch(&nodes).unwrap() == want);
                        });
                    }
                });
            }
        }
    }

    #[test]
    fn only_files_well_within_memory_count_as_cached() {
        assert!(memory_limit() > 0);
        assert!(stays_cached(4096));
        assert!(!stays_cached(usize::MAX));
        assert!(!stays_cached(memory_limit() as usize));
    }

    #[test]
    fn gathers_scattered_rows_from_many_threads() {
        let file = NamedTempFile::new().unwrap();
        let (num_nodes, dim) = (20_000u32, 3);
        let features: Vec<f32> = (0..num_nodes as usize * dim).map(|v| v as f32).collect();
        crate::features::save_features(file.path(), features.clone(), num_nodes as usize, dim)
            .unwrap();

        let store = SyncFeatureStore::load(file.path()).unwrap();
        std::thread::scope(|s| {
            for t in 0..4u32 {
                let (store, features) = (&store, &features);
                s.spawn(move || {
                    for round in 0..8 {
                        let nodes: Vec<NodeId> = (0..500)
                            .map(|i| (i * 7919 + t * 31 + round) % num_nodes)
                            .collect();
                        let want: Vec<f32> = nodes
                            .iter()
                            .flat_map(|&n| {
                                let at = n as usize * dim;
                                features[at..at + dim].iter().copied()
                            })
                            .collect();
                        assert_eq!(store.get_batch(&nodes).unwrap(), want);
                    }
                });
            }
        });
        assert!(store.get_batch(&[num_nodes]).is_err());
    }
}
