//! A feature file read row by row through descriptors.

use super::header::{FeatureHeader, parse_feature_header};
use crate::graph::NodeId;
use crate::internal::hint;
use anyhow::{Context, Result};
use std::borrow::Cow;
use std::fs::File;
use std::ops::{Deref, Range};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

/// Rows within one page of each other share a readahead hint: a hint
/// faults whole pages anyway, and a merge saves a syscall per row.
const HINT_MERGE_GAP_BYTES: u64 = 4096;

/// Node ids in range of the file whose header checked them.
///
/// [`FeatureHeader::check`] is the only way to make one, so a gather that
/// takes `RowIds` cannot be handed an id past the payload.
#[derive(Clone, Debug)]
pub(crate) struct RowIds<'a>(Cow<'a, [NodeId]>);

impl RowIds<'_> {
    pub(crate) fn into_owned(self) -> RowIds<'static> {
        RowIds(Cow::Owned(self.0.into_owned()))
    }

    pub(crate) fn slice(&self, range: Range<usize>) -> RowIds<'_> {
        RowIds(Cow::Borrowed(&self.0[range]))
    }
}

impl Deref for RowIds<'_> {
    type Target = [NodeId];
    fn deref(&self) -> &[NodeId] {
        &self.0
    }
}

impl FeatureHeader {
    /// The bounds check for a batch.
    pub(crate) fn check<'a>(&self, nodes: &'a [NodeId]) -> Result<RowIds<'a>> {
        if let Some(&max) = nodes.iter().max() {
            anyhow::ensure!(
                (max as usize) < self.num_nodes,
                "node {max} out of bounds (num_nodes={})",
                self.num_nodes
            );
        }
        Ok(RowIds(Cow::Borrowed(nodes)))
    }

    /// File offset of `node`'s row. For a node in range this is inside the
    /// file, so it cannot overflow.
    #[inline(always)]
    pub(crate) fn row_start(&self, node: NodeId) -> u64 {
        self.features_start_offset + u64::from(node) * self.feature_size as u64
    }
}

/// A feature file opened for positional and ring reads.
pub(crate) struct RowFile {
    header: FeatureHeader,
    /// Buffered descriptor the header was parsed from.
    buffered: File,
    /// The same inode opened O_DIRECT, when device and layout allow it.
    /// Only rings read through it, into aligned memory.
    #[cfg(target_os = "linux")]
    direct: Option<File>,
    /// Whether recent reads came from the device. While rows are cached, a
    /// hint per row costs more than reading them.
    reads_disk: AtomicBool,
}

impl RowFile {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("failed to open feature file {}", path.display()))?;
        Self::over(file)
    }

    pub(crate) fn over(buffered: File) -> Result<Self> {
        let header = parse_feature_header(&buffered)?;
        Ok(Self {
            #[cfg(target_os = "linux")]
            direct: open_direct_twin(&buffered, &header),
            header,
            buffered,
            reads_disk: AtomicBool::new(true),
        })
    }

    pub(crate) fn header(&self) -> &FeatureHeader {
        &self.header
    }

    /// The O_DIRECT descriptor, when this file has one.
    #[cfg(target_os = "linux")]
    pub(crate) fn direct(&self) -> Option<&File> {
        self.direct.as_ref()
    }

    /// The descriptor rings read through.
    #[cfg(target_os = "linux")]
    pub(crate) fn ring_file(&self) -> &File {
        self.direct.as_ref().unwrap_or(&self.buffered)
    }

    /// A lane reading this file from the calling thread, or `None` when the
    /// host has no usable ring.
    #[cfg(target_os = "linux")]
    pub(crate) fn lane(&self) -> Option<crate::internal::uring::UringLane> {
        crate::internal::uring::open_ring(self.ring_file())
            .map(crate::internal::uring::UringLane::new)
    }

    /// Ask the kernel to read `nodes`' rows in parallel, one hint per run of
    /// rows within a page of each other. Does nothing while reads are served
    /// from the page cache.
    pub(crate) fn hint(&self, nodes: &RowIds<'_>) {
        if !self.reads_disk.load(Ordering::Relaxed) {
            return;
        }
        let before = disk_reads();
        let mut rows = nodes.to_vec();
        rows.sort_unstable();
        rows.dedup();
        let end_of = |node: NodeId| self.header.row_start(node) + self.header.feature_size as u64;
        for run in
            rows.chunk_by(|&a, &b| self.header.row_start(b) <= end_of(a) + HINT_MERGE_GAP_BYTES)
        {
            let start = self.header.row_start(run[0]);
            let len = end_of(run[run.len() - 1]) - start;
            hint::prefetch_file_range(&self.buffered, start, len as usize);
        }
        self.reads_disk
            .store(disk_reads() != before, Ordering::Relaxed);
    }

    /// Run a read of this file on the current thread, so that hints resume
    /// once it reaches the device.
    fn watch<R>(&self, read: impl FnOnce() -> R) -> R {
        let before = disk_reads();
        let out = read();
        if disk_reads() != before {
            self.reads_disk.store(true, Ordering::Relaxed);
        }
        out
    }

    /// Read `nodes`' rows with one positional read each, row by row in input
    /// order.
    pub(crate) fn read(&self, nodes: &RowIds<'_>) -> Result<Vec<f32>> {
        let dim = self.header.feature_dim.get();
        let decoder = self.header.dtype.row_decoder();
        let mut out = vec![0f32; nodes.len() * dim];
        let mut encoded = vec![0u8; self.header.feature_size];
        self.watch(|| {
            for (&node, row) in nodes.iter().zip(out.chunks_exact_mut(dim)) {
                let offset = self.header.row_start(node);
                let dst = if decoder.is_f32_passthrough() {
                    bytemuck::cast_slice_mut(row)
                } else {
                    &mut encoded[..]
                };
                self.buffered
                    .read_exact_at(dst, offset)
                    .with_context(|| format!("failed to read features of node {node}"))?;
                if !decoder.is_f32_passthrough() {
                    decoder.decode_row(&encoded, row);
                }
            }
            Ok(out)
        })
    }
}

/// Open `file`'s inode again with O_DIRECT, when the device and the layout
/// allow it.
///
/// Going through the descriptor rather than the path means the twin is the
/// inode the header came from, whatever the path names by now.
#[cfg(target_os = "linux")]
fn open_direct_twin(file: &File, header: &FeatureHeader) -> Option<File> {
    use crate::internal::uring::{
        DirectIoAlignment, is_layout_direct_io_compatible_with, open_direct_or_fallback,
    };
    use std::os::unix::io::AsRawFd;

    // Ask the file what its device actually requires: on a 4Kn device a
    // layout that clears 512 but not 4096 would fail every read.
    let alignment = DirectIoAlignment::probe(file);
    if !is_layout_direct_io_compatible_with(
        header.features_start_offset,
        header.feature_size,
        alignment,
    ) {
        tracing::warn!(
            "Feature layout not O_DIRECT compatible at {alignment} alignment: offset={}, row size={}",
            header.features_start_offset,
            header.feature_size,
        );
        return None;
    }
    match open_direct_or_fallback(format!("/proc/self/fd/{}", file.as_raw_fd())) {
        Ok((direct, true)) => Some(direct),
        Ok((_, false)) => None,
        Err(e) => {
            tracing::warn!("reading features through the page cache: {e:#}");
            None
        }
    }
}

/// Block reads and major faults so far: of this thread where the platform
/// counts per thread, else of the process.
fn disk_reads() -> i64 {
    #[cfg(target_os = "linux")]
    const WHO: libc::c_int = libc::RUSAGE_THREAD;
    #[cfg(not(target_os = "linux"))]
    const WHO: libc::c_int = libc::RUSAGE_SELF;
    // SAFETY: `rusage` is plain integers, for which all-zero is valid.
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `usage` is a valid out-pointer; a failure leaves it zeroed.
    unsafe { libc::getrusage(WHO, &mut usage) };
    usage.ru_inblock + usage.ru_majflt
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::{save_features, save_features_bf16, save_features_f16};

    /// Positional reads agree with the source for every dtype, repeats and
    /// order included, whether or not a hint went first.
    #[test]
    fn reads_match_the_source_for_every_dtype() {
        let dir = tempfile::tempdir().unwrap();
        let (num_nodes, dim) = (400usize, 5usize);
        let src: Vec<f32> = (0..num_nodes * dim).map(|i| (i % 64) as f32).collect();
        for (i, save) in [
            |p: &Path, s: &[f32]| save_features(p, s, 400, 5),
            |p: &Path, s: &[f32]| save_features_f16(p, s, 400, 5),
            |p: &Path, s: &[f32]| save_features_bf16(p, s, 400, 5),
        ]
        .into_iter()
        .enumerate()
        {
            let path = dir.path().join(format!("{i}.bin"));
            save(&path, &src).unwrap();
            let file = RowFile::open(&path).unwrap();
            let nodes = [399u32, 0, 7, 7, 8, 200];
            let ids = file.header().check(&nodes).unwrap();
            for _ in 0..3 {
                file.hint(&ids);
                let got = file.read(&ids).unwrap();
                for (&n, row) in nodes.iter().zip(got.chunks_exact(dim)) {
                    let at = n as usize * dim;
                    assert_eq!(row, &src[at..at + dim], "save {i} node {n}");
                }
            }
            assert!(file.header().check(&[0, 400]).is_err());
            assert!(
                file.read(&file.header().check(&[]).unwrap())
                    .unwrap()
                    .is_empty()
            );
        }
    }

    /// The O_DIRECT twin is the file the header was read from, even when
    /// the path has since been given to another one.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_direct_twin_follows_the_descriptor_not_the_path() {
        use std::os::unix::fs::MetadataExt;
        let dir = tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR"))
            .or_else(|_| tempfile::tempdir())
            .unwrap();
        let path = dir.path().join("f.bin");
        save_features(&path, vec![1f32; 64 * 1024], 64, 1024).unwrap();
        let file = File::open(&path).unwrap();
        let header = parse_feature_header(&file).unwrap();
        save_features(&path, vec![2f32; 64 * 1024], 64, 1024).unwrap();
        let Some(direct) = open_direct_twin(&file, &header) else {
            eprintln!("no O_DIRECT here; skipping");
            return;
        };
        let (want, got) = (file.metadata().unwrap(), direct.metadata().unwrap());
        assert_eq!((want.dev(), want.ino()), (got.dev(), got.ino()));
        assert_ne!(want.ino(), std::fs::metadata(&path).unwrap().ino());
    }
}
