//! Graph file storage: the shared header and section layout, the flat
//! (mmap-able) format, and the loaders.
//!
//! Every graph file starts with a 32-byte [`Header`], whose checksum covers
//! the whole file. A flat file stores the CSR arrays as they sit in memory;
//! `internal::compressed_graph` stores them succinct-coded.

use super::compressed_graph;
use crate::graph::csr::{alloc_hinted, check_monotone, check_offsets_shape};
use crate::graph::{Csr, EdgeOffset, Graph, GraphValidationMode, MAX_NODES, NodeId};
use anyhow::{Context, Result, ensure};
use bytemuck::cast_slice;
use memmap2::{Mmap, MmapOptions};
use rayon::prelude::*;
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Read, Write};
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tracing::debug;

// File sizes and offsets are computed in `usize`; with node and edge counts
// bounded by `CsrDims`, 64 bits hold every sum.
const _: () = assert!(usize::BITS == 64, "graph files need 64-bit offsets");
const _: () = assert!(
    cfg!(target_endian = "little"),
    "graph files are little-endian"
);

/// Magic number to identify AetherGraph files: "AETH" in ASCII
const MAGIC: u32 = 0x4145_5448;
const VERSION: u32 = 1;

/// Files above this default to offsets-only validation.
const FULL_VALIDATION_THRESHOLD_BYTES: u64 = 512 * 1024 * 1024;

/// Structural upper bound on edges, shared by every file format.
/// Nodes are bounded by the node-id width, [`MAX_NODES`].
const MAX_EDGES: u64 = 100_000_000_000;

/// Removes a staging file that was never renamed into place, on error or
/// unwind.
struct Staging(PathBuf);

impl Drop for Staging {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Write `path` atomically: the bytes go to a temporary sibling that is
/// fsynced and renamed over `path`, then the directory is fsynced.
///
/// Readers never see a partly written file, and a graph still mapped from
/// `path` keeps its now-unlinked inode instead of faulting on a truncation.
/// The sibling's name is random, so writers in other processes, containers
/// and hosts sharing the directory do not collide.
pub(crate) fn write_atomically(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
) -> Result<()> {
    let dir = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    ensure!(
        path.file_name().is_some(),
        "output path {} has no file name",
        path.display()
    );
    let tmp = dir.join(format!(".aethergraph-{:016x}.tmp", rand::random::<u64>()));
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .with_context(|| format!("failed to create {}", tmp.display()))?;
    let staging = Staging(tmp);

    let mut out = BufWriter::with_capacity(1 << 20, file);
    write(&mut out)?;
    let file = out
        .into_inner()
        .map_err(io::IntoInnerError::into_error)
        .context("failed to flush output file")?;
    file.sync_all().context("failed to sync output file")?;
    std::fs::rename(&staging.0, path)
        .with_context(|| format!("failed to move output into {}", path.display()))?;
    std::mem::forget(staging);

    // Persist the rename. Filesystems that cannot sync a directory report
    // EINVAL; there is nothing further to persist on those.
    match File::open(dir).and_then(|d| d.sync_all()) {
        Err(e) if e.kind() != io::ErrorKind::InvalidInput => {
            Err(e).with_context(|| format!("failed to sync directory {}", dir.display()))
        }
        _ => Ok(()),
    }
}

/// CRC32 (IEEE) of everything written to it, hashing large writes in
/// parallel.
#[derive(Default)]
pub(crate) struct Crc(crc32fast::Hasher);

impl Crc {
    pub(crate) fn update(&mut self, bytes: &[u8]) {
        const CHUNK: usize = 1 << 20;
        if bytes.len() <= 2 * CHUNK {
            self.0.update(bytes);
            return;
        }
        let tail = bytes
            .par_chunks(CHUNK)
            .map(|chunk| {
                let mut h = crc32fast::Hasher::new();
                h.update(chunk);
                h
            })
            .reduce(crc32fast::Hasher::new, |mut a, b| {
                a.combine(&b);
                a
            });
        self.0.combine(&tail);
    }

    pub(crate) fn finish(self) -> u32 {
        self.0.finalize()
    }
}

impl Write for Crc {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.update(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Write one array, queueing readahead piece by piece: the source may be a
/// mapping advised for random access.
pub(crate) fn write_array<T: bytemuck::Pod>(out: &mut impl Write, array: &[T]) -> io::Result<()> {
    const PIECE: usize = 64 << 20;
    for piece in cast_slice::<T, u8>(array).chunks(PIECE) {
        crate::internal::hint::prefetch_mmap_range(piece.as_ptr(), piece.len());
        out.write_all(piece)?;
    }
    Ok(())
}

/// Write `csr`'s arrays where [`CsrLayout`] places them.
pub(crate) fn write_csr(out: &mut impl Write, csr: &Csr) -> io::Result<()> {
    fn section<T: bytemuck::Pod>(out: &mut impl Write, array: &[T]) -> io::Result<()> {
        write_array(out, array)?;
        let len = size_of_val(array);
        out.write_all(&[0; 8][..len.next_multiple_of(8) - len])
    }
    section(out, csr.offsets())?;
    section(out, csr.edges())?;
    if let Some(weights) = csr.weights() {
        section(out, weights)?;
    }
    if let Some(timestamps) = csr.timestamps() {
        section(out, timestamps)?;
    }
    Ok(())
}

/// Which optional per-edge arrays are present.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct EdgeColumns {
    pub(crate) weights: bool,
    pub(crate) timestamps: bool,
}

impl EdgeColumns {
    const WEIGHTS: u32 = 1;
    const TIMESTAMPS: u32 = 2;

    pub(crate) fn of(csr: &Csr) -> Self {
        Self {
            weights: csr.weights().is_some(),
            timestamps: csr.has_timestamps(),
        }
    }

    pub(crate) fn to_bits(self) -> u32 {
        u32::from(self.weights) * Self::WEIGHTS + u32::from(self.timestamps) * Self::TIMESTAMPS
    }

    pub(crate) fn from_bits(bits: u32) -> Result<Self> {
        ensure!(
            bits & !(Self::WEIGHTS | Self::TIMESTAMPS) == 0,
            "unknown edge column flags {bits:#x}"
        );
        Ok(Self {
            weights: bits & Self::WEIGHTS != 0,
            timestamps: bits & Self::TIMESTAMPS != 0,
        })
    }
}

/// Row and edge counts within the format's limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CsrDims {
    rows: usize,
    edges: usize,
}

impl CsrDims {
    pub(crate) fn new(rows: u64, edges: u64) -> Result<Self> {
        ensure!(
            rows <= MAX_NODES as u64,
            "num_nodes {rows} exceeds maximum {MAX_NODES}"
        );
        ensure!(
            edges <= MAX_EDGES,
            "num_edges {edges} exceeds maximum {MAX_EDGES}"
        );
        Ok(Self {
            rows: rows as usize,
            edges: edges as usize,
        })
    }

    pub(crate) fn rows(self) -> usize {
        self.rows
    }

    pub(crate) fn edges(self) -> usize {
        self.edges
    }
}

/// Byte ranges of one CSR's arrays: consecutive, sized for their counts,
/// and inside the file. Each is zero-padded to 8 bytes, so `u64` and `f64`
/// arrays stay aligned after an odd number of `u32` or `f32` elements.
#[derive(Debug, Clone)]
pub(crate) struct CsrLayout {
    dims: CsrDims,
    offsets: Range<usize>,
    edges: Range<usize>,
    weights: Option<Range<usize>>,
    timestamps: Option<Range<usize>>,
    end: usize,
}

impl CsrLayout {
    /// Place the arrays from byte `start` of a `file_len`-byte file.
    pub(crate) fn at(
        start: usize,
        dims: CsrDims,
        columns: EdgeColumns,
        file_len: u64,
    ) -> Result<Self> {
        let mut pos = start;
        let mut place = |bytes: usize| {
            let range = pos..pos + bytes;
            pos = range.end.next_multiple_of(8);
            range
        };
        let offsets = place((dims.rows + 1) * size_of::<EdgeOffset>());
        let edges = place(dims.edges * size_of::<NodeId>());
        let weights = columns
            .weights
            .then(|| place(dims.edges * size_of::<f32>()));
        let timestamps = columns
            .timestamps
            .then(|| place(dims.edges * size_of::<f64>()));
        ensure!(
            pos as u64 <= file_len,
            "file truncated: expected at least {pos} bytes, got {file_len}"
        );
        Ok(Self {
            dims,
            offsets,
            edges,
            weights,
            timestamps,
            end: pos,
        })
    }

    pub(crate) fn rows(&self) -> usize {
        self.dims.rows
    }

    pub(crate) fn offsets(&self) -> Range<usize> {
        self.offsets.clone()
    }

    pub(crate) fn edges(&self) -> Range<usize> {
        self.edges.clone()
    }

    pub(crate) fn weights(&self) -> Option<Range<usize>> {
        self.weights.clone()
    }

    pub(crate) fn timestamps(&self) -> Option<Range<usize>> {
        self.timestamps.clone()
    }

    /// First byte past the arrays and their padding.
    pub(crate) fn end(&self) -> usize {
        self.end
    }
}

/// How a file's payload stores the CSR arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Format {
    /// As in memory, so the file can be mapped.
    Flat,
    /// Through the succinct codecs.
    Compressed,
}

/// Header of every graph file.
///
/// Layout (32 bytes, little-endian):
/// - magic: 4
/// - version: 4
/// - num_nodes: 8
/// - num_edges: 8
/// - flags: 4 (bit 0: weights, bit 1: timestamps, bit 2: compressed)
/// - checksum: 4, the CRC32 of every other byte of the file
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Header {
    format: Format,
    dims: CsrDims,
    columns: EdgeColumns,
    checksum: u32,
}

impl Header {
    pub(crate) const SIZE: usize = 32;
    /// Offset of the checksum field, the last one.
    const CHECKSUM_AT: usize = 28;
    /// Flag beside the [`EdgeColumns`] bits.
    const COMPRESSED: u32 = 4;

    /// The header of `graph` saved as `format`. [`Self::save`] fills in the
    /// checksum.
    pub(crate) fn describing(format: Format, graph: &Graph) -> Result<Self> {
        Ok(Self {
            format,
            dims: CsrDims::new(graph.num_nodes() as u64, graph.num_edges() as u64)?,
            columns: EdgeColumns::of(graph),
            checksum: 0,
        })
    }

    pub(crate) fn dims(&self) -> CsrDims {
        self.dims
    }

    pub(crate) fn columns(&self) -> EdgeColumns {
        self.columns
    }

    fn to_bytes(self) -> [u8; Self::SIZE] {
        let compressed = match self.format {
            Format::Flat => 0,
            Format::Compressed => Self::COMPRESSED,
        };
        let mut bytes = [0u8; Self::SIZE];
        bytes[0..4].copy_from_slice(&MAGIC.to_le_bytes());
        bytes[4..8].copy_from_slice(&VERSION.to_le_bytes());
        bytes[8..16].copy_from_slice(&(self.dims.rows as u64).to_le_bytes());
        bytes[16..24].copy_from_slice(&(self.dims.edges as u64).to_le_bytes());
        bytes[24..28].copy_from_slice(&(self.columns.to_bits() | compressed).to_le_bytes());
        bytes[28..32].copy_from_slice(&self.checksum.to_le_bytes());
        bytes
    }

    /// Parse the header at the front of a graph file.
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self> {
        let mut r = super::succinct::ByteReader::new(bytes);
        let mut fields =
            || -> Result<_> { Ok((r.u32()?, r.u32()?, r.u64()?, r.u64()?, r.u32()?, r.u32()?)) };
        let (magic, version, num_nodes, num_edges, flags, checksum) =
            fields().context("failed to read graph header")?;
        ensure!(magic == MAGIC, "invalid magic number");
        ensure!(
            version == VERSION,
            "unsupported graph file version {version}"
        );
        Ok(Self {
            format: if flags & Self::COMPRESSED == 0 {
                Format::Flat
            } else {
                Format::Compressed
            },
            dims: CsrDims::new(num_nodes, num_edges)?,
            columns: EdgeColumns::from_bits(flags & !Self::COMPRESSED)?,
            checksum,
        })
    }

    /// Hash state after the header, up to its checksum field.
    fn checksum_start(&self) -> Crc {
        let mut crc = Crc::default();
        crc.update(&self.to_bytes()[..Self::CHECKSUM_AT]);
        crc
    }

    /// Check the checksum against the file's `payload`, everything after the
    /// header.
    pub(crate) fn verify(&self, payload: &[u8]) -> Result<()> {
        let mut crc = self.checksum_start();
        crc.update(payload);
        let (expected, actual) = (self.checksum, crc.finish());
        ensure!(
            actual == expected,
            "graph integrity checksum mismatch: expected {expected:#x}, got {actual:#x}"
        );
        Ok(())
    }

    /// Where a flat file of `file_len` bytes holds its arrays, which run to
    /// its end.
    fn flat_layout(&self, file_len: u64) -> Result<CsrLayout> {
        let layout = CsrLayout::at(Self::SIZE, self.dims, self.columns, file_len)?;
        ensure!(
            layout.end as u64 == file_len,
            "graph file has bytes past its last array: expected {} bytes, got {file_len}",
            layout.end
        );
        Ok(layout)
    }

    /// Checksum what `payload` writes, then write header and payload to
    /// `path` atomically.
    pub(crate) fn save(
        mut self,
        path: &Path,
        payload: impl Fn(&mut dyn Write) -> io::Result<()>,
    ) -> Result<()> {
        let mut crc = self.checksum_start();
        payload(&mut crc)?;
        self.checksum = crc.finish();
        write_atomically(path, |file| {
            file.write_all(&self.to_bytes())?;
            payload(file).context("failed to write graph payload")
        })
    }
}

/// Saves a graph in the flat format, atomically replacing any existing file
/// at `path`. Weights and timestamps are stored when present.
pub fn save_graph(graph: &Graph, path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    debug!(
        "Saving graph to {}: {} nodes, {} edges",
        path.display(),
        graph.num_nodes(),
        graph.num_edges()
    );
    Header::describing(Format::Flat, graph)?.save(path, |mut out| write_csr(&mut out, graph))
}

/// Where a loaded graph's arrays live.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Storage {
    /// Map a flat file; decode a compressed one into memory.
    #[default]
    Auto,
    /// Map the file, so topology is paged in on access. Refuses compressed
    /// files, which have no arrays to map.
    Mapped,
    /// Read the arrays into memory.
    Owned,
}

/// How [`load_graph_with`] loads a graph file.
#[derive(Debug, Clone, Copy, Default)]
pub struct LoadOptions {
    pub storage: Storage,
    /// What to prove before returning. `None` picks `Full` for files up to
    /// 512 MiB and `OffsetsOnly` above, or whenever `storage` is `Mapped`.
    ///
    /// Reading the arrays into memory touches every byte, so an owned or
    /// decoded graph is always `Full`; this then selects only whether a flat
    /// file's checksum is verified (at `Full`).
    pub validation: Option<GraphValidationMode>,
}

/// Loads a graph from file with default [`LoadOptions`].
pub fn load_graph(path: impl AsRef<Path>) -> Result<Graph> {
    load_graph_with(path, LoadOptions::default())
}

/// Loads a graph from file, in either the flat or the compressed format.
#[tracing::instrument(skip(path), fields(path = %path.as_ref().display()))]
pub fn load_graph_with(path: impl AsRef<Path>, options: LoadOptions) -> Result<Graph> {
    let path = path.as_ref();
    let file = File::open(path).context("failed to open graph file")?;
    let header = read_header(&file)?;
    // SAFETY: the mapping is read-only and nothing in this process writes
    // to it; savers replace files by rename, leaving mapped inodes intact.
    let map = unsafe { MmapOptions::new().map(&file) }.context("failed to mmap graph file")?;
    let mode = options.validation.unwrap_or_else(|| {
        if options.storage == Storage::Mapped || map.len() as u64 > FULL_VALIDATION_THRESHOLD_BYTES
        {
            GraphValidationMode::OffsetsOnly
        } else {
            GraphValidationMode::Full
        }
    });
    debug!(?header, ?mode, "Loading graph from {}", path.display());
    match (header.format, options.storage) {
        (Format::Compressed, Storage::Mapped) => anyhow::bail!(
            "{} is a compressed graph file, which always decodes into owned \
             storage; load it with the auto or owned storage mode instead of mmap",
            path.display()
        ),
        (Format::Compressed, Storage::Auto | Storage::Owned) => {
            compressed_graph::decode(&header, &map)
        }
        (Format::Flat, Storage::Owned) => copy_flat(&header, &map, mode),
        (Format::Flat, Storage::Auto | Storage::Mapped) => map_flat(&header, Arc::new(map), mode),
    }
}

/// Counts and contents of a graph file, from its header alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphInfo {
    pub num_nodes: usize,
    pub num_edges: usize,
    pub has_weights: bool,
    pub has_timestamps: bool,
    pub compressed: bool,
}

/// Reads what a graph file holds from its 32-byte header, touching nothing
/// else.
pub fn graph_info(path: impl AsRef<Path>) -> Result<GraphInfo> {
    let header = read_header(&File::open(path).context("failed to open graph file")?)?;
    Ok(GraphInfo {
        num_nodes: header.dims.rows,
        num_edges: header.dims.edges,
        has_weights: header.columns.weights,
        has_timestamps: header.columns.timestamps,
        compressed: header.format == Format::Compressed,
    })
}

/// The header, through a file read: a first touch of the mapping would fault
/// in a whole readahead window, megabytes on a device tuned for streaming.
fn read_header(file: &File) -> Result<Header> {
    let mut bytes = Vec::with_capacity(Header::SIZE);
    file.take(Header::SIZE as u64)
        .read_to_end(&mut bytes)
        .context("failed to read graph header")?;
    Header::parse(&bytes)
}

fn map_flat(header: &Header, map: Arc<Mmap>, mode: GraphValidationMode) -> Result<Graph> {
    use crate::internal::hint;

    // Whatever this thread brings in is interleaved across NUMA nodes.
    let interleaved = |load: &dyn Fn()| {
        let ((), applied) = hint::with_interleaved_placement(load);
        if applied {
            debug!("graph pages brought in under interleaved NUMA placement");
        }
    };

    // Hints and reads come before validation, so they shape the faults it
    // takes.
    let layout = header.flat_layout(map.len() as u64)?;
    let (offsets, edges) = (&map[layout.offsets()], &map[layout.edges()]);
    let all = &map[Header::SIZE..];
    match mode {
        // Nothing past the first and last offset is read here.
        GraphValidationMode::HeaderOnly => hint::advise_mmap_random(all.as_ptr(), all.len()),
        // Every batch looks up offsets at random, so they are populated now
        // on huge pages. Edges fault one page per neighbor list: on a
        // hugepage-advised mapping each fault would read 2 MiB, random
        // access advice or not.
        GraphValidationMode::OffsetsOnly => {
            hint::advise_hugepage(offsets.as_ptr(), offsets.len());
            hint::advise_mmap_random(edges.as_ptr(), edges.len());
            interleaved(&|| {
                if !hint::populate_read(offsets.as_ptr(), offsets.len()) {
                    hint::prefetch_mmap_range(offsets.as_ptr(), offsets.len());
                }
            });
        }
        // Validation streams the whole file.
        GraphValidationMode::Full => {
            hint::advise_hugepage(all.as_ptr(), all.len());
            interleaved(&|| hint::prefetch_mmap_range(all.as_ptr(), all.len()));
            header.verify(all)?;
        }
    }
    Graph::from_mapped(&map, &layout, mode)
}

/// Copy a flat file's arrays into owned storage, proven `Full`.
fn copy_flat(header: &Header, map: &Mmap, mode: GraphValidationMode) -> Result<Graph> {
    crate::internal::hint::prefetch_mmap_range(map.as_ptr(), map.len());
    let layout = header.flat_layout(map.len() as u64)?;
    if mode == GraphValidationMode::Full {
        header.verify(&map[Header::SIZE..])?;
    }
    Graph::from_owned_parts(
        copy_section(&map[layout.offsets()]),
        copy_section(&map[layout.edges()]),
        layout.weights().map(|r| copy_section(&map[r])),
        layout.timestamps().map(|r| copy_section(&map[r])),
        GraphValidationMode::Full,
    )
}

/// Copy a little-endian on-disk section into a fresh typed array.
///
/// The destination is allocated zeroed and huge-page-hinted before the copy
/// touches it, and the copy runs in parallel chunks. Viewing the typed
/// destination as bytes keeps the source free of any alignment requirement.
pub(crate) fn copy_section<T: bytemuck::Pod>(bytes: &[u8]) -> Vec<T> {
    const CHUNK: usize = 8 << 20;
    let mut out: Vec<T> = alloc_hinted(bytes.len() / size_of::<T>());
    let dst = bytemuck::cast_slice_mut::<T, u8>(&mut out);
    if dst.len() <= CHUNK {
        dst.copy_from_slice(bytes);
    } else {
        dst.par_chunks_mut(CHUNK)
            .zip(bytes.par_chunks(CHUNK))
            .for_each(|(dst, src)| dst.copy_from_slice(src));
    }
    out
}

/// A flat graph file with its offsets in memory and its edges on disk, for
/// samplers that read neighbor lists as they need them.
///
/// The offsets are proven monotone and to end at the edge count, and the
/// file holds every edge they name. The edges themselves are not read, so
/// destinations are unchecked.
pub(crate) struct CsrFile {
    pub(crate) file: File,
    pub(crate) offsets: Vec<EdgeOffset>,
    /// Byte offset of the edges array.
    pub(crate) edges_start: u64,
}

impl CsrFile {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        const CHUNK: usize = (8 << 20) / size_of::<EdgeOffset>();

        // Not O_DIRECT: adjacency reads are variable-sized and unaligned.
        let file = File::open(path).context("failed to open graph file")?;
        let header = read_header(&file)?;
        ensure!(
            header.format == Format::Flat,
            "{} is a compressed graph file, whose neighbor lists cannot be read in place",
            path.display()
        );
        let file_len = file.metadata().context("failed to stat graph file")?.len();
        let layout = header.flat_layout(file_len)?;

        let mut offsets: Vec<EdgeOffset> = alloc_hinted(header.dims.rows + 1);
        offsets
            .par_chunks_mut(CHUNK)
            .enumerate()
            .try_for_each(|(c, chunk)| {
                let at = layout.offsets.start + c * CHUNK * size_of::<EdgeOffset>();
                file.read_exact_at(bytemuck::cast_slice_mut(chunk), at as u64)
            })
            .context("failed to read offsets")?;
        check_offsets_shape(&offsets, header.dims.edges)?;
        check_monotone(&offsets)?;
        Ok(Self {
            file,
            offsets,
            edges_start: layout.edges.start as u64,
        })
    }

    pub(crate) fn num_nodes(&self) -> usize {
        self.offsets.len() - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::EdgeList;
    use crate::internal::compressed_graph::save_graph_compressed;
    use tempfile::{NamedTempFile, tempdir};

    fn load_as(path: &Path, storage: Storage, mode: GraphValidationMode) -> Result<Graph> {
        load_graph_with(
            path,
            LoadOptions {
                storage,
                validation: Some(mode),
            },
        )
    }

    /// Load file bytes into owned storage.
    fn load_bytes(bytes: &[u8], mode: GraphValidationMode) -> Result<Graph> {
        let tmp = NamedTempFile::new().unwrap();
        std::fs::write(tmp.path(), bytes).unwrap();
        load_as(tmp.path(), Storage::Owned, mode)
    }

    fn assert_same(a: &Graph, b: &Graph) {
        assert_eq!(a.offsets(), b.offsets());
        assert_eq!(a.edges(), b.edges());
        assert_eq!(a.weights(), b.weights());
        assert_eq!(a.timestamps(), b.timestamps());
    }

    /// Five edges — an odd count — with the requested columns.
    fn graph(weights: bool, timestamps: bool) -> Graph {
        let list = EdgeList::new(
            &[2, 0, 1, 0, 2],
            &[0, 1, 2, 2, 1],
            weights.then_some(&[0.5, 1.0, 0.0, 2.5, 3.0]),
            timestamps.then_some(&[5.0, 4.0, 3.0, 2.0, 1.0]),
        )
        .unwrap();
        Graph::from_edge_list(3, &list).unwrap()
    }

    const COLUMNS: [(bool, bool); 4] = [(false, false), (true, false), (false, true), (true, true)];

    /// Every combination of columns survives both formats and every way of
    /// loading them, and `graph_info` agrees without reading the body.
    #[test]
    fn round_trips_every_column_and_storage() {
        let dir = tempdir().unwrap();
        for (weights, timestamps) in COLUMNS {
            let g = graph(weights, timestamps);
            let flat = dir.path().join("flat");
            let packed = dir.path().join("packed");
            save_graph(&g, &flat).unwrap();
            save_graph_compressed(&g, &packed).unwrap();
            for (path, compressed) in [(&flat, false), (&packed, true)] {
                let info = graph_info(path).unwrap();
                let want = GraphInfo {
                    num_nodes: 3,
                    num_edges: 5,
                    has_weights: weights,
                    has_timestamps: timestamps,
                    compressed,
                };
                assert_eq!(info, want);
                assert_same(&load_graph(path).unwrap(), &g);
                for mode in [
                    GraphValidationMode::HeaderOnly,
                    GraphValidationMode::OffsetsOnly,
                    GraphValidationMode::Full,
                ] {
                    assert_same(&load_as(path, Storage::Auto, mode).unwrap(), &g);
                    let owned = load_as(path, Storage::Owned, mode).unwrap();
                    assert_eq!(owned.validated(), GraphValidationMode::Full);
                    assert_same(&owned, &g);
                    match load_as(path, Storage::Mapped, mode) {
                        Ok(mapped) => {
                            assert!(!compressed);
                            assert_eq!(mapped.validated(), mode);
                            assert_same(&mapped, &g);
                        }
                        Err(e) => {
                            assert!(compressed, "{e}");
                            assert!(e.to_string().contains("compressed"));
                        }
                    }
                }
            }
        }
    }

    /// Flipping any bit of a file fails a full load.
    #[test]
    fn checksums_cover_every_bit() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("g");
        for (weights, timestamps) in COLUMNS {
            let g = graph(weights, timestamps);
            for compressed in [false, true] {
                if compressed {
                    save_graph_compressed(&g, &path).unwrap();
                } else {
                    save_graph(&g, &path).unwrap();
                }
                let mut bytes = std::fs::read(&path).unwrap();
                for bit in 0..bytes.len() * 8 {
                    bytes[bit / 8] ^= 1 << (bit % 8);
                    let loaded = load_bytes(&bytes, GraphValidationMode::Full);
                    assert!(loaded.is_err(), "bit {bit}, compressed: {compressed}");
                    bytes[bit / 8] ^= 1 << (bit % 8);
                }
            }
        }
    }

    #[test]
    fn rejects_malformed_headers() {
        let header = |magic: u32, version: u32, nodes: u64, edges: u64, flags: u32| {
            let mut b = Vec::new();
            b.extend_from_slice(&magic.to_le_bytes());
            b.extend_from_slice(&version.to_le_bytes());
            b.extend_from_slice(&nodes.to_le_bytes());
            b.extend_from_slice(&edges.to_le_bytes());
            b.extend_from_slice(&flags.to_le_bytes());
            b.resize(64, 0);
            b
        };
        for (bytes, want) in [
            (vec![], "header"),
            (vec![0; 16], "header"),
            (header(0xBAAD, 1, 1, 0, 0), "magic"),
            (header(MAGIC, 0, 1, 0, 0), "version"),
            (header(MAGIC, 2, 1, 0, 0), "version"),
            (header(MAGIC, 1, u64::MAX, 0, 0), "exceeds maximum"),
            (header(MAGIC, 1, 10, u64::MAX / 2, 0), "exceeds maximum"),
            (header(MAGIC, 1, 100, 50, 0), "truncated"),
            (header(MAGIC, 1, 1, 0, 8), "unknown edge column"),
            (header(MAGIC, 1, 1, 0, 0), "past its last array"),
        ] {
            for mode in [GraphValidationMode::HeaderOnly, GraphValidationMode::Full] {
                let err = format!("{:#}", load_bytes(&bytes, mode).unwrap_err());
                assert!(err.contains(want), "wanted {want:?}, got: {err}");
            }
        }
    }

    #[test]
    fn full_load_rejects_bad_weights_and_timestamps() {
        let tmp = NamedTempFile::new().unwrap();
        save_graph(&graph(true, true), tmp.path()).unwrap();
        let bytes = std::fs::read(tmp.path()).unwrap();
        let header = Header::parse(&bytes).unwrap();
        let layout = header.flat_layout(bytes.len() as u64).unwrap();
        let weights = layout.weights().unwrap().start;
        let timestamps = layout.timestamps().unwrap().start;
        for (at, value, want) in [
            (weights, f32::NAN.to_le_bytes().to_vec(), "weight"),
            (weights + 4, (-1.0f32).to_le_bytes().to_vec(), "weight"),
            (weights, f32::INFINITY.to_le_bytes().to_vec(), "weight"),
            (timestamps, f64::NAN.to_le_bytes().to_vec(), "timestamp"),
        ] {
            let mut bad = bytes.clone();
            bad[at..at + value.len()].copy_from_slice(&value);
            // Skip the checksum: owned loads validate at every mode.
            let err = load_bytes(&bad, GraphValidationMode::OffsetsOnly)
                .unwrap_err()
                .to_string();
            assert!(err.contains(want), "got: {err}");
        }
    }

    #[test]
    fn offsets_only_leaves_the_body_unread() {
        // OffsetsOnly is the default for large files precisely because it
        // must not fault the whole body in, so a corrupt destination goes
        // undetected until something asks for more.
        let tmp = NamedTempFile::new().unwrap();
        save_graph(&graph(false, false), tmp.path()).unwrap();
        let mut bytes = std::fs::read(tmp.path()).unwrap();
        let edges_start = Header::SIZE + 4 * size_of::<EdgeOffset>();
        bytes[edges_start..edges_start + 4].copy_from_slice(&9u32.to_le_bytes());
        std::fs::write(tmp.path(), &bytes).unwrap();

        let mapped = load_as(
            tmp.path(),
            Storage::Mapped,
            GraphValidationMode::OffsetsOnly,
        )
        .unwrap();
        let err = mapped.validate().unwrap_err().to_string();
        assert!(err.contains("out of range"), "got: {err}");
        assert_eq!(mapped.validated(), GraphValidationMode::OffsetsOnly);

        // The owned load copies every byte, so it checks them all.
        let err = load_bytes(&bytes, GraphValidationMode::HeaderOnly).unwrap_err();
        assert!(err.to_string().contains("out of range"), "got: {err}");
        let err = load_bytes(&bytes, GraphValidationMode::Full).unwrap_err();
        assert!(err.to_string().contains("checksum mismatch"), "got: {err}");
    }

    /// Saving over the file a live graph is mapped from replaces it by
    /// rename, so the mapping keeps reading the old contents instead of
    /// faulting on a truncated file, and no temporary is left behind.
    #[test]
    fn save_over_mapped_file_keeps_mapping_readable() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("g.bin");
        let first = Graph::from_edges(3, &[(0, 1), (1, 2), (2, 0)], None).unwrap();
        save_graph(&first, &path).unwrap();
        let mapped = load_as(&path, Storage::Mapped, GraphValidationMode::Full).unwrap();

        let second = Graph::from_edges(2, &[(1, 0)], None).unwrap();
        save_graph(&second, &path).unwrap();

        assert_eq!(mapped.neighbors(2), &[0]);
        assert_eq!(mapped.num_edges(), 3);
        assert_eq!(load_graph(&path).unwrap().num_nodes(), 2);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    /// A failed or panicking write removes its own staging file and nothing
    /// else.
    #[test]
    fn failed_write_removes_only_its_own_staging_file() {
        let dir = tempdir().unwrap();
        let other = dir.path().join(".aethergraph-0000000000000000.tmp");
        std::fs::write(&other, b"another writer's").unwrap();
        let path = dir.path().join("g.bin");
        assert!(write_atomically(&path, |_| anyhow::bail!("no space")).is_err());
        let panicked = std::panic::catch_unwind(|| write_atomically(&path, |_| panic!("bug")));
        assert!(panicked.is_err());
        let left: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(left, [other]);
    }

    /// The parallel hash equals the serial one however writes are cut.
    #[test]
    fn crc_matches_a_serial_hash() {
        let bytes: Vec<u8> = (0..5_000_003u32).map(|i| (i ^ (i >> 7)) as u8).collect();
        let want = crc32fast::hash(&bytes);
        for cut in [0, 1, 3_000_000, bytes.len()] {
            let mut crc = Crc::default();
            crc.update(&bytes[..cut]);
            crc.update(&bytes[cut..]);
            assert_eq!(crc.finish(), want, "cut at {cut}");
        }
    }

    #[test]
    fn csr_file_reads_any_flat_file_and_refuses_the_rest() {
        let tmp = NamedTempFile::new().unwrap();
        for (weights, timestamps) in COLUMNS {
            let g = graph(weights, timestamps);
            save_graph(&g, tmp.path()).unwrap();
            let f = CsrFile::open(tmp.path()).unwrap();
            assert_eq!((f.num_nodes(), &f.offsets[..]), (3, g.offsets()));
            let mut edges = vec![0u32; g.num_edges()];
            f.file
                .read_exact_at(bytemuck::cast_slice_mut(&mut edges), f.edges_start)
                .unwrap();
            assert_eq!(edges, g.edges());
        }
        let mut bytes = std::fs::read(tmp.path()).unwrap();
        bytes[40..48].copy_from_slice(&9u64.to_le_bytes());
        std::fs::write(tmp.path(), &bytes).unwrap();
        let err = CsrFile::open(tmp.path()).err().unwrap().to_string();
        assert!(err.contains("monotonic"), "got: {err}");
        save_graph_compressed(&graph(false, false), tmp.path()).unwrap();
        let err = CsrFile::open(tmp.path()).err().unwrap().to_string();
        assert!(err.contains("compressed"), "got: {err}");
    }
}
