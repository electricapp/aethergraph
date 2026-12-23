//! Cold tier: single-file NVMe spill store.
//!
//! On Linux, batch loads go through a pool of io_uring lanes (O_DIRECT when
//! the padded slot stride is device-aligned); elsewhere, and once a ring
//! proves unusable, loads fall back to positional `pread`.

use super::FeatureVector;
use crate::graph::NodeId;
use anyhow::{Context, Result};
use parking_lot::RwLock;
use rustc_hash::FxHashSet;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;
#[cfg(target_os = "linux")]
use std::sync::{
    OnceLock,
    atomic::{AtomicBool, Ordering},
};

#[cfg(target_os = "linux")]
use crate::internal::uring::{self, RingPool, UringLane};
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;

/// Single-file NVMe spill tier.
///
/// One sparse file holds every spilled node at byte offset
/// `node * record_bytes`, so a spill or a reload is one positional
/// read/write on a single always-open file — no per-node opens, closes,
/// inodes, or filesystem-block roundups. The file is anonymous (created
/// already unlinked) and private to this tier: two caches given the same
/// directory never see each other's records, and the space returns to the
/// filesystem when the tier drops. Presence is tracked in memory — a cache
/// is rebuildable by definition, so a cold start just misses.
///
/// `record_bytes` is the on-disk stride. Under O_DIRECT it is the `dim * 4`
/// payload rounded up to the device alignment, so a batch gather can use
/// the aligned landing pool; buffered records are packed at the payload
/// size. The tier does not order a read against a write of the same node: a
/// read that overlaps one may return part of each row, and the cache above
/// reads again when that can have happened.
pub(super) struct NvmeTier {
    file: Arc<File>,
    /// On-disk bytes per node (payload, plus O_DIRECT padding).
    record_bytes: u64,
    /// Feature payload bytes (`dim * size_of::<f32>()`).
    payload_bytes: usize,
    dim: usize,
    present: RwLock<FxHashSet<NodeId>>,
    /// Linux: ring lanes for batch gathers, built on the first `load_batch`
    /// so construction stays cheap when the spill tier is never hit. `None`
    /// inside when no ring could be set up.
    #[cfg(target_os = "linux")]
    rings: OnceLock<Option<RingPool<UringLane>>>,
    /// Set once the ring has failed in a way only positional reads can
    /// serve, so later batches do not submit reads bound to fail.
    #[cfg(target_os = "linux")]
    ring_disabled: AtomicBool,
    /// Whether the file is open O_DIRECT. Cleared, for good, the first time
    /// the device rejects a direct transfer's alignment; the padded stride
    /// stays valid for buffered I/O.
    #[cfg(target_os = "linux")]
    direct_io: AtomicBool,
    #[cfg(test)]
    writes_fail: bool,
}

impl NvmeTier {
    pub(super) fn open(dir: &Path, dim: usize) -> Result<Self> {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("failed to create NVMe cache directory: {}", dir.display()))?;
        let payload_bytes = dim
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| anyhow::anyhow!("feature dim {dim} overflows record size"))?;
        let file = anonymous_spill_file(dir)?;

        #[cfg(target_os = "linux")]
        let (record_bytes, direct_io) = {
            let align = uring::DirectIoAlignment::probe(&file).bytes();
            match crate::features::set_direct_io(&file, true) {
                Ok(()) => ((payload_bytes.div_ceil(align) * align) as u64, true),
                Err(e) => {
                    tracing::debug!(
                        "O_DIRECT unavailable for the spill file in {} ({e}); buffered",
                        dir.display()
                    );
                    (payload_bytes as u64, false)
                }
            }
        };
        #[cfg(not(target_os = "linux"))]
        let record_bytes = payload_bytes as u64;

        Ok(Self {
            file: Arc::new(file),
            record_bytes,
            payload_bytes,
            dim,
            present: RwLock::new(FxHashSet::default()),
            #[cfg(target_os = "linux")]
            rings: OnceLock::new(),
            #[cfg(target_os = "linux")]
            ring_disabled: AtomicBool::new(false),
            #[cfg(target_os = "linux")]
            direct_io: AtomicBool::new(direct_io),
            #[cfg(test)]
            writes_fail: false,
        })
    }

    /// Whether `node` has a record in the tier.
    pub(super) fn contains(&self, node: NodeId) -> bool {
        self.present.read().contains(&node)
    }

    /// Read one record, or `None` when the node was never spilled.
    pub(super) fn load_blocking(&self, node: NodeId) -> Result<Option<FeatureVector>> {
        if !self.contains(node) {
            return Ok(None);
        }
        let mut features = vec![0f32; self.dim];
        self.read_record(node, bytemuck::cast_slice_mut(&mut features))?;
        Ok(Some(features))
    }

    /// Load many nodes in one pass. Present nodes are gathered via a single
    /// io_uring submission on Linux (O_DIRECT when the slot stride allows);
    /// absent nodes return `None` without I/O. Order matches `nodes`.
    pub(super) fn load_batch(
        &self,
        nodes: &[NodeId],
    ) -> Result<Vec<(NodeId, Option<FeatureVector>)>> {
        if nodes.is_empty() {
            return Ok(Vec::new());
        }

        let present = self.present.read();
        let mut out: Vec<(NodeId, Option<FeatureVector>)> = Vec::with_capacity(nodes.len());
        let mut hits: Vec<(usize, NodeId)> = Vec::new();
        for (i, &node) in nodes.iter().enumerate() {
            if present.contains(&node) {
                hits.push((i, node));
            }
            out.push((node, None));
        }
        drop(present);

        if hits.is_empty() {
            return Ok(out);
        }

        #[cfg(target_os = "linux")]
        if let Some(rows) = self.load_batch_uring(&hits) {
            for ((idx, _), row) in hits.iter().zip(rows) {
                out[*idx].1 = Some(row);
            }
            return Ok(out);
        }

        for (idx, node) in hits {
            let mut features = vec![0f32; self.dim];
            self.read_record(node, bytemuck::cast_slice_mut(&mut features))?;
            out[idx].1 = Some(features);
        }
        Ok(out)
    }

    fn read_record(&self, node: NodeId, dest: &mut [u8]) -> Result<()> {
        debug_assert_eq!(dest.len(), self.payload_bytes);
        let offset = u64::from(node) * self.record_bytes;
        #[cfg(target_os = "linux")]
        if self.direct_io.load(Ordering::Relaxed) {
            let n = self.record_bytes as usize;
            let mut slot = crate::internal::aligned::AlignedBuffer::try_new_default(n)
                .context("aligned O_DIRECT spill read buffer")?;
            match self
                .file
                .read_exact_at(&mut slot.as_mut_slice()[..n], offset)
            {
                Ok(()) => {
                    dest.copy_from_slice(&slot.as_slice()[..self.payload_bytes]);
                    return Ok(());
                }
                Err(e) if !self.demote_on_einval(&e) => {
                    return Err(e)
                        .with_context(|| format!("failed to read NVMe slot for node {node}"));
                }
                // Demoted: retry below through the now-buffered file.
                Err(_) => {}
            }
        }
        self.file
            .read_exact_at(dest, offset)
            .with_context(|| format!("failed to read NVMe slot for node {node}"))
    }

    /// If `e` is the device rejecting an O_DIRECT transfer's alignment,
    /// drop O_DIRECT for good and report that the caller should retry
    /// buffered. The padded stride stays valid for buffered I/O.
    #[cfg(target_os = "linux")]
    fn demote_on_einval(&self, e: &std::io::Error) -> bool {
        if e.raw_os_error() != Some(libc::EINVAL) {
            return false;
        }
        // The descriptor first: a thread that still sees `direct_io` issues
        // aligned transfers, which a buffered descriptor also takes.
        if let Err(err) = crate::features::set_direct_io(&self.file, false) {
            tracing::warn!("failed to drop O_DIRECT from the spill file: {err}");
        }
        if self.direct_io.swap(false, Ordering::Relaxed) {
            tracing::warn!("NVMe spill tier: device rejected O_DIRECT alignment; buffered");
        }
        true
    }

    /// Gather `hits` through a ring lane. `None` sends the caller to its
    /// positional reads: no ring here, or this batch failed on one.
    #[cfg(target_os = "linux")]
    fn load_batch_uring(&self, hits: &[(usize, NodeId)]) -> Option<Vec<FeatureVector>> {
        if self.ring_disabled.load(Ordering::Relaxed) {
            return None;
        }
        let rings = self.rings.get_or_init(|| self.build_rings()).as_ref()?;

        let batch = SpillBatch {
            nodes: hits.iter().map(|&(_, node)| node).collect(),
            file: Arc::clone(&self.file),
            record_bytes: self.record_bytes,
            payload_bytes: self.payload_bytes,
            dim: self.dim,
            direct_io: self.direct_io.load(Ordering::Relaxed),
        };
        let loaded = rings
            .run(move |lane| batch.load(lane))
            .context("spill ring lane stopped before answering")
            .flatten();
        match loaded {
            Ok(rows) => Some(rows),
            Err(e) => {
                if uring::is_ring_unsupported(&e)
                    && !self.ring_disabled.swap(true, Ordering::Relaxed)
                {
                    tracing::warn!("io_uring cannot serve the spill file ({e:#}); using pread");
                } else {
                    tracing::debug!("spill gather failed on the ring, retrying by pread: {e:#}");
                }
                None
            }
        }
    }

    #[cfg(target_os = "linux")]
    fn build_rings(&self) -> Option<RingPool<UringLane>> {
        let file = Arc::clone(&self.file);
        RingPool::new(
            uring::default_lanes(),
            "aethergraph-spill-ring",
            move |_| uring::open_ring(&file).map(UringLane::new),
        )
    }

    /// Write one record and mark it present. No fsync: this is a
    /// rebuildable cache, and an fsync per eviction serializes the write
    /// path on device flushes — a crash at worst loses cache entries.
    ///
    /// On an error the node has no record: the write may have replaced part
    /// of the one it had.
    pub(super) fn save_blocking(&self, node: NodeId, features: &[f32]) -> Result<()> {
        let written = self
            .write_record(node, features)
            .with_context(|| format!("failed to write NVMe slot for node {node}"));
        let mut present = self.present.write();
        if written.is_ok() {
            present.insert(node);
        } else {
            present.remove(&node);
        }
        written
    }

    fn write_record(&self, node: NodeId, features: &[f32]) -> Result<()> {
        debug_assert_eq!(features.len(), self.dim);
        #[cfg(test)]
        anyhow::ensure!(!self.writes_fail, "writes broken by the test");
        let offset = u64::from(node) * self.record_bytes;
        #[cfg(target_os = "linux")]
        if self.direct_io.load(Ordering::Relaxed) {
            // O_DIRECT needs an address-aligned buffer of aligned length:
            // one full stride, the payload followed by zeroed padding.
            let n = self.record_bytes as usize;
            let mut slot = crate::internal::aligned::AlignedBuffer::try_new_default(n)
                .context("aligned O_DIRECT spill write buffer")?;
            let buf = &mut slot.as_mut_slice()[..n];
            buf[..self.payload_bytes].copy_from_slice(bytemuck::cast_slice(features));
            buf[self.payload_bytes..].fill(0);
            match self.file.write_all_at(buf, offset) {
                Ok(()) => return Ok(()),
                Err(e) if !self.demote_on_einval(&e) => return Err(e.into()),
                // Demoted: retry below through the now-buffered file.
                Err(_) => {}
            }
        }
        self.file
            .write_all_at(bytemuck::cast_slice(features), offset)?;
        Ok(())
    }

    /// Make every later write fail, leaving reads working.
    #[cfg(test)]
    pub(super) fn break_writes(&mut self) {
        self.writes_fail = true;
    }
}

/// One batch gather, owning what its ring lane needs.
#[cfg(target_os = "linux")]
struct SpillBatch {
    nodes: Vec<NodeId>,
    file: Arc<File>,
    record_bytes: u64,
    payload_bytes: usize,
    dim: usize,
    direct_io: bool,
}

#[cfg(target_os = "linux")]
impl SpillBatch {
    fn load(&self, lane: &mut UringLane) -> Result<Vec<FeatureVector>> {
        let n = self.nodes.len();
        let slot = self.record_bytes as usize;
        let offsets = self
            .nodes
            .iter()
            .map(|&node| u64::from(node) * self.record_bytes);
        let reads: Vec<(u64, *mut u8, usize)> = if self.direct_io {
            // O_DIRECT reads whole aligned records into aligned slots.
            let pool = lane.direct_pool(n, slot)?;
            offsets
                .enumerate()
                .map(|(i, offset)| (offset, pool.slot_ptr(i), slot))
                .collect()
        } else {
            // Buffered reads fetch just the payload, which is all a
            // buffered write stored.
            let total = n
                .checked_mul(self.payload_bytes)
                .context("NVMe batch buffer size overflow")?;
            let rows = lane.scratch(total).chunks_exact_mut(self.payload_bytes);
            offsets
                .zip(rows)
                .map(|(offset, row)| (offset, row.as_mut_ptr(), row.len()))
                .collect()
        };

        // SAFETY: each destination is its own slot of the lane's pool or row
        // of its scratch, kept alive by the exclusive `lane` borrow;
        // batch_read reaps every CQE before returning on both success and
        // error.
        unsafe { uring::batch_read(&mut lane.handle, self.file.as_raw_fd(), &reads)? };

        Ok(if self.direct_io {
            let pool = lane.direct_pool(n, slot)?;
            (0..n)
                .map(|i| pool.slot_slice_f32(i, self.dim).to_vec())
                .collect()
        } else {
            lane.scratch_f32(n * self.dim)
                .chunks_exact(self.dim)
                .map(<[f32]>::to_vec)
                .collect()
        })
    }
}

/// Create a spill file unique to one tier and already unlinked.
///
/// `O_TMPFILE` makes it anonymous from the start; where the filesystem
/// lacks it, a fresh `O_EXCL` name is created and unlinked at once.
fn anonymous_spill_file(dir: &Path) -> Result<File> {
    use std::fs::OpenOptions;
    use std::os::unix::fs::OpenOptionsExt;

    #[cfg(target_os = "linux")]
    match OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(libc::O_TMPFILE)
        .mode(0o600)
        .open(dir)
    {
        Ok(f) => return Ok(f),
        Err(e) => tracing::debug!("O_TMPFILE unavailable in {} ({e})", dir.display()),
    }

    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let pid = std::process::id();
    loop {
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = dir.join(format!(".aethergraph-spill.{pid}.{n}"));
        match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
        {
            Ok(f) => {
                std::fs::remove_file(&path)
                    .with_context(|| format!("failed to unlink spill file {}", path.display()))?;
                return Ok(f);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("failed to create NVMe spill file in {}", dir.display())
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Records round-trip whatever I/O mode the host filesystem allows,
    /// both singly and through the batch gather — including the record at
    /// the highest offset, whose read ends at end of file.
    #[test]
    fn records_round_trip_through_every_read_path() {
        let dir = tempfile::tempdir().unwrap();
        // 100 lanes: a 400-byte payload, not a multiple of any alignment.
        let tier = NvmeTier::open(dir.path(), 100).unwrap();
        for node in [0u32, 7, 3, 12] {
            tier.save_blocking(node, &vec![node as f32 + 0.5; 100])
                .unwrap();
        }
        assert!(tier.contains(12) && !tier.contains(4));
        assert_eq!(tier.load_blocking(12).unwrap(), Some(vec![12.5; 100]));
        assert_eq!(tier.load_blocking(4).unwrap(), None);

        let got = tier.load_batch(&[12, 4, 0, 7, 12]).unwrap();
        let want: Vec<Option<Vec<f32>>> = [Some(12.5), None, Some(0.5), Some(7.5), Some(12.5)]
            .into_iter()
            .map(|v| v.map(|x| vec![x; 100]))
            .collect();
        assert_eq!(got.into_iter().map(|(_, r)| r).collect::<Vec<_>>(), want);
    }

    /// Concurrent batches on one tier each get their own rows back.
    #[test]
    fn concurrent_batches_do_not_mix() {
        let dir = tempfile::tempdir().unwrap();
        let tier = NvmeTier::open(dir.path(), 16).unwrap();
        for node in 0..256u32 {
            tier.save_blocking(node, &[node as f32; 16]).unwrap();
        }
        std::thread::scope(|s| {
            for t in 0..8u32 {
                let tier = &tier;
                s.spawn(move || {
                    let nodes: Vec<NodeId> = (0..64).map(|i| (i * 7 + t * 31) % 256).collect();
                    for _ in 0..10 {
                        for (node, row) in tier.load_batch(&nodes).unwrap() {
                            assert_eq!(row, Some(vec![node as f32; 16]));
                        }
                    }
                });
            }
        });
    }

    /// Losing O_DIRECT mid-life changes how records are read, not what they
    /// hold, and a ring that has been ruled out is not tried again.
    #[cfg(target_os = "linux")]
    #[test]
    fn demotion_and_a_disabled_ring_keep_records_readable() {
        let dir = tempfile::tempdir().unwrap();
        let tier = NvmeTier::open(dir.path(), 100).unwrap();
        tier.save_blocking(1, &[1.5; 100]).unwrap();
        let want = vec![(1, Some(vec![1.5; 100])), (2, None)];
        assert_eq!(tier.load_batch(&[1, 2]).unwrap(), want);

        let einval = std::io::Error::from_raw_os_error(libc::EINVAL);
        assert!(tier.demote_on_einval(&einval));
        assert!(!tier.direct_io.load(Ordering::Relaxed));
        assert_eq!(tier.load_batch(&[1, 2]).unwrap(), want);
        assert_eq!(tier.load_blocking(1).unwrap(), Some(vec![1.5; 100]));

        tier.ring_disabled.store(true, Ordering::Relaxed);
        assert!(tier.load_batch_uring(&[(0, 1)]).is_none());
        assert_eq!(tier.load_batch(&[1, 2]).unwrap(), want);
    }

    /// A failed overwrite may have torn the record, so the node loses it
    /// rather than serving the pieces.
    #[test]
    fn a_failed_write_drops_the_record() {
        let dir = tempfile::tempdir().unwrap();
        let mut tier = NvmeTier::open(dir.path(), 4).unwrap();
        tier.save_blocking(3, &[1.0; 4]).unwrap();
        tier.save_blocking(5, &[5.0; 4]).unwrap();
        tier.break_writes();
        assert!(tier.save_blocking(3, &[2.0; 4]).is_err());
        assert_eq!(tier.load_blocking(3).unwrap(), None);
        assert_eq!(tier.load_batch(&[3, 5]).unwrap()[0].1, None);
        assert_eq!(tier.load_blocking(5).unwrap(), Some(vec![5.0; 4]));
    }

    /// The spill file is anonymous: nothing is left in the directory, and a
    /// second tier over the same directory starts empty and stays
    /// independent of the first.
    #[test]
    fn tiers_sharing_a_directory_are_independent() {
        let dir = tempfile::tempdir().unwrap();
        let a = NvmeTier::open(dir.path(), 4).unwrap();
        a.save_blocking(3, &[1.0; 4]).unwrap();
        let b = NvmeTier::open(dir.path(), 4).unwrap();
        b.save_blocking(9, &[2.0; 4]).unwrap();

        assert_eq!(a.load_blocking(3).unwrap(), Some(vec![1.0; 4]));
        assert_eq!(b.load_blocking(9).unwrap(), Some(vec![2.0; 4]));
        assert_eq!(b.load_blocking(3).unwrap(), None);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }
}
