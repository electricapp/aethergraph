//! Heterogeneous graph binary format: save/load multi-relational CSR.
//!
//! File layout (little-endian):
//! ```text
//! [Header: 64 bytes]
//!   magic:          8 bytes  "AETHHETG"
//!   version:        u32 = 1
//!   num_node_types: u32
//!   num_edge_types: u32
//!   checksum:       u32  CRC32 (IEEE) of every other byte of the file
//!   reserved:       40 bytes (zero)
//!
//! [Node types]  each: name_len u32, name (UTF-8), node_count u64
//! [Edge types]  each: src_type u32, dst_type u32, edge columns u32,
//!               rel_len u32, relation (UTF-8), num_edges u64
//! (zero-padded to an 8-byte boundary)
//!
//! [Per-edge-type incoming adjacency, concatenated]
//!   offsets:    [u64; num_dst_nodes + 1]
//!   sources:    [u32; num_edges]
//!   weights:    [f32; num_edges]   (edge columns bit 0)
//!   timestamps: [f64; num_edges]   (edge columns bit 1)
//! ```
//!
//! Each section is zero-padded to 8 bytes, which keeps every `u64` and `f64`
//! array naturally aligned in the mapping. Rows are destinations, the
//! direction sampling reads, so a loaded graph samples straight from the
//! mapping.
//!
//! The loader validates everything it reads against the file length before
//! constructing any view: a corrupt or truncated file must surface as
//! `Err`, never as a panic or a SIGBUS on first access. Each edge type is
//! then proven `Full`, so a loaded [`HeteroGraph`] upholds the same
//! invariants as one built in memory.

use super::mmap::{Crc, CsrDims, CsrLayout, EdgeColumns, write_atomically, write_csr};
use super::succinct::ByteReader;
use crate::graph::hetero::{HeteroGraph, MAX_TYPES};
use crate::graph::{Csr, GraphValidationMode, MAX_NODES};
use anyhow::{Context, Result, ensure};
use memmap2::{Mmap, MmapOptions};
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use std::sync::Arc;

const MAGIC: &[u8; 8] = b"AETHHETG";
const VERSION: u32 = 1;
const HEADER_SIZE: usize = 64;
/// Offset of the header's checksum field.
const CHECKSUM_AT: usize = 20;

/// Save a heterogeneous graph to a binary file, atomically replacing any
/// existing file at `path` (fsynced before it takes the name).
pub fn save_hetero_graph(graph: &HeteroGraph, path: impl AsRef<Path>) -> Result<()> {
    let mut header = [0u8; HEADER_SIZE];
    header[..8].copy_from_slice(MAGIC);
    header[8..12].copy_from_slice(&VERSION.to_le_bytes());
    header[12..16].copy_from_slice(&(graph.node_type_count() as u32).to_le_bytes());
    header[16..20].copy_from_slice(&(graph.edge_type_count() as u32).to_le_bytes());

    let mut crc = checksum_start(&header);
    let tables = type_tables(graph)?;
    write_payload(&mut crc, &tables, graph)?;
    header[CHECKSUM_AT..CHECKSUM_AT + 4].copy_from_slice(&crc.finish().to_le_bytes());

    write_atomically(path.as_ref(), |file| {
        file.write_all(&header)?;
        write_payload(file, &tables, graph).context("failed to write hetero graph payload")
    })
}

/// Hash state after the header, skipping its checksum field.
fn checksum_start(header: &[u8]) -> Crc {
    let mut crc = Crc::default();
    crc.update(&header[..CHECKSUM_AT]);
    crc.update(&header[CHECKSUM_AT + 4..HEADER_SIZE]);
    crc
}

fn type_tables(graph: &HeteroGraph) -> Result<Vec<u8>> {
    fn put_name(out: &mut Vec<u8>, name: &str) -> Result<()> {
        let len = u32::try_from(name.len()).context("type name is over 4 GiB")?;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        Ok(())
    }
    let mut out = Vec::new();
    for nt in 0..graph.node_type_count() as u8 {
        let meta = graph.node_type_meta(nt);
        put_name(&mut out, &meta.name)?;
        out.extend_from_slice(&(meta.count as u64).to_le_bytes());
    }
    for (et, adj) in graph.in_adjacency().iter().enumerate() {
        let meta = graph.edge_type_meta(et as u8);
        for field in [
            u32::from(meta.src_type),
            u32::from(meta.dst_type),
            EdgeColumns::of(adj.as_csr()).to_bits(),
        ] {
            out.extend_from_slice(&field.to_le_bytes());
        }
        put_name(&mut out, &meta.relation)?;
        out.extend_from_slice(&(adj.as_csr().num_edges() as u64).to_le_bytes());
    }
    out.resize(out.len().next_multiple_of(8), 0);
    Ok(out)
}

fn write_payload(out: &mut impl Write, tables: &[u8], graph: &HeteroGraph) -> io::Result<()> {
    out.write_all(tables)?;
    for adj in graph.in_adjacency() {
        write_csr(out, adj.as_csr())?;
    }
    Ok(())
}

/// Load a heterogeneous graph from a binary file via mmap.
pub fn load_hetero_graph(path: impl AsRef<Path>) -> Result<HeteroGraph> {
    let file = File::open(path).context("failed to open hetero graph file")?;
    // SAFETY: the mapping is read-only and nothing in this process writes
    // to it; savers replace files by rename, leaving mapped inodes intact.
    let map =
        unsafe { MmapOptions::new().map(&file) }.context("failed to mmap hetero graph file")?;
    let map = Arc::new(map);

    // Validation streams every section once, so the whole file is read ahead.
    crate::internal::hint::prefetch_mmap_range(map.as_ptr(), map.len());

    let mut r = ByteReader::new(&map);
    let magic: [u8; 8] = r.array().context("file too small for header")?;
    ensure!(&magic == MAGIC, "invalid magic (expected AETHHETG)");
    let version = r.u32()?;
    let num_nt = r.u32()? as usize;
    let num_et = r.u32()? as usize;
    let checksum = r.u32()?;
    r.take(HEADER_SIZE - r.consumed())?;
    ensure!(
        version == VERSION,
        "unsupported hetero graph file version {version}"
    );
    ensure!(
        num_nt <= MAX_TYPES && num_et <= MAX_TYPES,
        "type counts ({num_nt} node, {num_et} edge) exceed the format limit of {MAX_TYPES} \
         — file is corrupt"
    );
    let mut crc = checksum_start(&map);
    crc.update(&map[HEADER_SIZE..]);
    let actual = crc.finish();
    ensure!(
        actual == checksum,
        "hetero graph checksum mismatch: expected {checksum:#x}, got {actual:#x}"
    );
    parse_payload(&map, r, num_nt, num_et).context("hetero graph file is corrupt")
}

/// Everything after the header, with `r` just past it.
fn parse_payload(
    map: &Arc<Mmap>,
    mut r: ByteReader<'_>,
    num_nt: usize,
    num_et: usize,
) -> Result<HeteroGraph> {
    let name = |r: &mut ByteReader<'_>| -> Result<String> {
        let len = r.u32()? as usize;
        let bytes = r.take(len)?.to_vec();
        String::from_utf8(bytes).context("invalid UTF-8 in type name")
    };
    let mut node_types = Vec::with_capacity(num_nt);
    for _ in 0..num_nt {
        let name = name(&mut r)?;
        let count = r.u64()?;
        ensure!(
            count <= MAX_NODES as u64,
            "node type '{name}' count {count} exceeds maximum {MAX_NODES}"
        );
        node_types.push((name, count as usize));
    }
    let node_type = |id: u32| {
        node_types
            .get(id as usize)
            .with_context(|| format!("edge type names node type {id} of {num_nt}"))
    };
    let mut headers = Vec::with_capacity(num_et);
    for _ in 0..num_et {
        let (src, dst) = (node_type(r.u32()?)?, node_type(r.u32()?)?);
        let columns = EdgeColumns::from_bits(r.u32()?)?;
        let rel = name(&mut r)?;
        let dims =
            CsrDims::new(dst.1 as u64, r.u64()?).with_context(|| format!("edge type '{rel}'"))?;
        headers.push((src, rel, dst, columns, dims));
    }

    let mut pos = r.consumed().next_multiple_of(8);
    let mut edge_types = Vec::with_capacity(num_et);
    for (src, rel, dst, columns, dims) in headers {
        let csr = CsrLayout::at(pos, dims, columns, map.len() as u64)
            .and_then(|layout| {
                pos = layout.end();
                Csr::from_mapped(map, &layout, src.1, GraphValidationMode::Full)
            })
            .with_context(|| format!("edge type '{rel}'"))?;
        edge_types.push((src.0.clone(), rel, dst.0.clone(), csr));
    }
    ensure!(pos == map.len(), "bytes past the last edge type");
    HeteroGraph::from_incoming(node_types, edge_types).map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Graph;

    fn load_bytes(bytes: &[u8]) -> Result<HeteroGraph> {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(tmp.path(), bytes).unwrap();
        load_hetero_graph(tmp.path())
    }

    /// The parser's own checks, behind a checksum that matches the damage.
    #[test]
    fn damage_is_refused_even_when_checksummed() {
        use crate::graph::EdgeList;
        let list = EdgeList::new(&[0, 1, 1], &[0, 0, 2], Some(&[0.5, 1.0, 0.25]), None).unwrap();
        let g = HeteroGraph::from_edge_lists(
            vec![("u".into(), 2), ("i".into(), 3)],
            vec![("u".into(), "buys".into(), "i".into(), list)],
        )
        .unwrap();
        let tmp = tempfile::NamedTempFile::new().unwrap();
        save_hetero_graph(&g, tmp.path()).unwrap();
        let good = std::fs::read(tmp.path()).unwrap();
        let load_restamped = |mut bytes: Vec<u8>| {
            let mut crc = checksum_start(&bytes);
            crc.update(&bytes[HEADER_SIZE..]);
            bytes[CHECKSUM_AT..CHECKSUM_AT + 4].copy_from_slice(&crc.finish().to_le_bytes());
            load_bytes(&bytes).map_err(|e| format!("{e:#}"))
        };
        assert!(load_restamped(good.clone()).is_ok());

        let (u32s, u64s) = (u32::to_le_bytes, u64::to_le_bytes);
        for (at, value, want) in [
            // Node type "u": name length, name, count.
            (64, &u32s(u32::MAX)[..], "truncated"),
            (68, &[0xFF], "UTF-8"),
            (69, &u64s(u64::MAX), "exceeds maximum"),
            // The edge type: source type, columns, edge count.
            (90, &u32s(2), "node type 2"),
            (98, &u32s(8), "unknown edge column"),
            (110, &u64s(u64::MAX), "exceeds maximum"),
            (110, &u64s(100), "truncated"),
            // Its second offset, first source and first weight.
            (128, &u64s(3), "monotonic"),
            (152, &u32s(2), "out of range"),
            (168, &u32s(f32::NAN.to_bits()), "weight"),
        ] {
            let mut bad = good.clone();
            bad[at..at + value.len()].copy_from_slice(value);
            let err = load_restamped(bad).unwrap_err();
            assert!(err.contains(want), "byte {at}: wanted {want:?}, got: {err}");
        }
        let err = load_restamped(good[..good.len() - 8].to_vec()).unwrap_err();
        assert!(err.contains("truncated"), "got: {err}");
        let err = load_restamped([&good[..], &[0; 8]].concat()).unwrap_err();
        assert!(err.contains("past the last"), "got: {err}");
    }

    /// Names of any length and content, weights and timestamps all survive,
    /// and the reload lists each destination's sources in the same order.
    #[test]
    fn round_trips_names_and_columns() {
        use crate::graph::EdgeList;
        let long = "n".repeat(500);
        let (src, dst) = ([3u32, 0, 2], [1u32, 1, 0]);
        let (w, ts) = ([1.0f32, 0.0, 2.5], [9.0f64, -1.0, 0.25]);
        let list = |w, ts| EdgeList::new(&src, &dst, w, ts).unwrap();
        let g = HeteroGraph::from_edge_lists(
            vec![(long.clone(), 4), ("a\0b".into(), 2), (String::new(), 0)],
            vec![
                (
                    long.clone(),
                    "both".into(),
                    "a\0b".into(),
                    list(Some(&w), Some(&ts)),
                ),
                (
                    long.clone(),
                    "times".into(),
                    "a\0b".into(),
                    list(None, Some(&ts)),
                ),
                (long, "é".into(), "a\0b".into(), list(None, None)),
            ],
        )
        .unwrap();
        let tmp = tempfile::NamedTempFile::new().unwrap();
        save_hetero_graph(&g, tmp.path()).unwrap();
        let back = load_hetero_graph(tmp.path()).unwrap();
        assert_eq!(back.node_type_names(), g.node_type_names());
        assert_eq!(back.edge_type_names(), g.edge_type_names());
        for (a, b) in back.in_adjacency().iter().zip(g.in_adjacency()) {
            let (a, b) = (a.as_csr(), b.as_csr());
            assert_eq!((a.offsets(), a.edges()), (b.offsets(), b.edges()));
            assert_eq!((a.weights(), a.timestamps()), (b.weights(), b.timestamps()));
        }

        // The checksum covers every byte, tables and padding included.
        let bytes = std::fs::read(tmp.path()).unwrap();
        for at in 0..bytes.len() {
            let mut bad = bytes.clone();
            bad[at] ^= 1;
            assert!(load_bytes(&bad).is_err(), "byte {at}");
        }
        assert!(load_bytes(&bytes[..bytes.len() - 8]).is_err());
    }

    #[test]
    fn roundtrip_save_load() {
        let mut votes = Vec::new();
        for u in 0u32..10 {
            for p in 0u32..3 {
                votes.push((u, p));
            }
        }
        let votes_csr = Graph::from_edges(20, &votes, None).unwrap();

        let mut belongs = Vec::new();
        for p in 0u32..20 {
            belongs.push((p, p % 5));
        }
        let belongs_csr = Graph::from_edges(20, &belongs, None).unwrap();

        let graph = HeteroGraph::from_parts(
            vec![
                ("user".into(), 10),
                ("post".into(), 20),
                ("subreddit".into(), 5),
            ],
            vec![
                ("user".into(), "votes".into(), "post".into(), votes_csr),
                (
                    "post".into(),
                    "belongs_to".into(),
                    "subreddit".into(),
                    belongs_csr,
                ),
            ],
        );

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hetero.bin");

        save_hetero_graph(&graph, &path).unwrap();
        let loaded = load_hetero_graph(&path).unwrap();

        assert_eq!(loaded.node_type_count(), 3);
        assert_eq!(loaded.edge_type_count(), 2);
        assert_eq!(loaded.num_nodes(loaded.node_type_id("user").unwrap()), 10);
        assert_eq!(loaded.num_nodes(loaded.node_type_id("post").unwrap()), 20);
        assert_eq!(
            loaded.num_edges(loaded.edge_type_id("user", "votes", "post").unwrap()),
            30
        );
        assert_eq!(
            loaded.num_edges(
                loaded
                    .edge_type_id("post", "belongs_to", "subreddit")
                    .unwrap()
            ),
            20
        );
    }

    #[test]
    fn test_save_load_roundtrip() {
        // 2 node types, 2 edge types: verify full roundtrip fidelity.
        let mut author_edges = Vec::new();
        for a in 0u32..5 {
            for p in 0u32..4 {
                author_edges.push((a, p));
            }
        }
        let author_csr = Graph::from_edges(10, &author_edges, None).unwrap();

        let mut cite_edges = Vec::new();
        for p in 0u32..8 {
            cite_edges.push((p, (p + 1) % 15));
        }
        let cite_csr = Graph::from_edges(15, &cite_edges, None).unwrap();

        let graph = HeteroGraph::from_parts(
            vec![("author".into(), 10), ("paper".into(), 15)],
            vec![
                ("author".into(), "writes".into(), "paper".into(), author_csr),
                ("paper".into(), "cites".into(), "paper".into(), cite_csr),
            ],
        );

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("roundtrip.bin");

        save_hetero_graph(&graph, &path).unwrap();
        let loaded = load_hetero_graph(&path).unwrap();

        // Structural checks
        assert_eq!(loaded.node_type_count(), 2);
        assert_eq!(loaded.edge_type_count(), 2);
        assert_eq!(loaded.num_nodes(loaded.node_type_id("author").unwrap()), 10);
        assert_eq!(loaded.num_nodes(loaded.node_type_id("paper").unwrap()), 15);

        let writes_id = loaded.edge_type_id("author", "writes", "paper").unwrap();
        let cites_id = loaded.edge_type_id("paper", "cites", "paper").unwrap();
        assert_eq!(loaded.num_edges(writes_id), 20); // 5 authors * 4 papers
        assert_eq!(loaded.num_edges(cites_id), 8);

        // Verify CSR neighbor data survived
        let writes_csr = loaded.csr(writes_id);
        assert_eq!(writes_csr.neighbors(0), &[0u32, 1, 2, 3]);
        assert_eq!(writes_csr.neighbors(4), &[0u32, 1, 2, 3]);
        assert_eq!(writes_csr.degree(5), 0); // author 5 wrote nothing

        let cites_csr = loaded.csr(cites_id);
        assert_eq!(cites_csr.neighbors(0), &[1u32]);
        assert_eq!(cites_csr.neighbors(7), &[8u32]);
    }

    #[test]
    fn test_save_load_single_edge_type() {
        // Minimal: 1 node type, 1 edge type.
        let edges: Vec<(u32, u32)> = vec![(0, 1), (1, 2), (2, 0)];
        let csr = Graph::from_edges(3, &edges, None).unwrap();

        let graph = HeteroGraph::from_parts(
            vec![("node".into(), 3)],
            vec![("node".into(), "link".into(), "node".into(), csr)],
        );

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("single_edge.bin");

        save_hetero_graph(&graph, &path).unwrap();
        let loaded = load_hetero_graph(&path).unwrap();

        assert_eq!(loaded.node_type_count(), 1);
        assert_eq!(loaded.edge_type_count(), 1);
        assert_eq!(loaded.num_nodes(0), 3);

        let et = loaded.edge_type_id("node", "link", "node").unwrap();
        assert_eq!(loaded.num_edges(et), 3);

        let csr = loaded.csr(et);
        assert_eq!(csr.neighbors(0), &[1u32]);
        assert_eq!(csr.neighbors(1), &[2u32]);
        assert_eq!(csr.neighbors(2), &[0u32]);
    }

    #[test]
    fn test_save_load_empty_edge_type() {
        // Edge type with 0 edges: verify structure is preserved.
        let empty_csr = Graph::from_edges(5, &[], None).unwrap();
        let nonempty_csr = Graph::from_edges(5, &[(0, 1), (1, 2)], None).unwrap();

        let graph = HeteroGraph::from_parts(
            vec![("a".into(), 5), ("b".into(), 3)],
            vec![
                ("a".into(), "empty_rel".into(), "b".into(), empty_csr),
                ("a".into(), "has_rel".into(), "a".into(), nonempty_csr),
            ],
        );

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("empty_edge.bin");

        save_hetero_graph(&graph, &path).unwrap();
        let loaded = load_hetero_graph(&path).unwrap();

        assert_eq!(loaded.node_type_count(), 2);
        assert_eq!(loaded.edge_type_count(), 2);

        let empty_id = loaded.edge_type_id("a", "empty_rel", "b").unwrap();
        let has_id = loaded.edge_type_id("a", "has_rel", "a").unwrap();

        assert_eq!(loaded.num_edges(empty_id), 0);
        assert_eq!(loaded.num_edges(has_id), 2);

        // Empty edge type CSR should have correct num_nodes but no neighbors
        let empty_loaded = loaded.csr(empty_id);
        assert_eq!(empty_loaded.num_nodes(), 5);
        assert_eq!(empty_loaded.num_edges(), 0);
        for n in 0..5u32 {
            assert!(empty_loaded.neighbors(n).is_empty());
        }
    }

    #[test]
    fn test_save_load_with_weights() {
        let edges: Vec<(u32, u32)> = vec![(0, 1), (0, 2), (1, 2)];
        let weights: Vec<f32> = vec![0.5, 1.0, 0.25];
        let csr = Graph::from_edges(3, &edges, Some(&weights)).unwrap();

        assert!(csr.weights().is_some());
        assert_eq!(csr.neighbor_weights(0), Some(&[0.5f32, 1.0][..]));

        let graph = HeteroGraph::from_parts(
            vec![("v".into(), 3)],
            vec![("v".into(), "e".into(), "v".into(), csr)],
        );

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("weighted.bin");

        save_hetero_graph(&graph, &path).unwrap();
        let loaded = load_hetero_graph(&path).unwrap();

        let et = loaded.edge_type_id("v", "e", "v").unwrap();
        assert_eq!(loaded.num_edges(et), 3);

        let loaded_csr = loaded.csr(et);
        assert_eq!(loaded_csr.neighbors(0), &[1u32, 2]);
        assert_eq!(loaded_csr.neighbors(1), &[2u32]);

        // Weights survive roundtrip
        assert!(loaded_csr.weights().is_some());
        assert_eq!(loaded_csr.neighbor_weights(0), Some(&[0.5f32, 1.0][..]));
        assert_eq!(loaded_csr.neighbor_weights(1), Some(&[0.25f32][..]));
    }

    #[test]
    fn test_mixed_weighted_and_unweighted_edge_types() {
        // Edge type A has weights, edge type B does not.
        // Verify both survive roundtrip with correct data and no cross-contamination.
        let edges_a: Vec<(u32, u32)> = vec![(0, 1), (0, 2), (1, 2), (2, 0)];
        let weights_a: Vec<f32> = vec![1.5, 2.5, 3.5, 4.5];
        let csr_a = Graph::from_edges(3, &edges_a, Some(&weights_a)).unwrap();

        let edges_b: Vec<(u32, u32)> = vec![(0, 1), (1, 0)];
        let csr_b = Graph::from_edges(3, &edges_b, None).unwrap();

        let graph = HeteroGraph::from_parts(
            vec![("x".into(), 3), ("y".into(), 3)],
            vec![
                ("x".into(), "weighted_rel".into(), "y".into(), csr_a),
                ("y".into(), "plain_rel".into(), "x".into(), csr_b),
            ],
        );

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mixed.bin");
        save_hetero_graph(&graph, &path).unwrap();
        let loaded = load_hetero_graph(&path).unwrap();

        let w_id = loaded.edge_type_id("x", "weighted_rel", "y").unwrap();
        let p_id = loaded.edge_type_id("y", "plain_rel", "x").unwrap();

        // Weighted edge type: topology + weights preserved
        let w_csr = loaded.csr(w_id);
        assert_eq!(w_csr.num_edges(), 4);
        assert!(w_csr.weights().is_some());
        assert_eq!(w_csr.neighbor_weights(0), Some(&[1.5f32, 2.5][..]));
        assert_eq!(w_csr.neighbor_weights(1), Some(&[3.5f32][..]));
        assert_eq!(w_csr.neighbor_weights(2), Some(&[4.5f32][..]));

        // Unweighted edge type: topology preserved, no weights (no bleed from A)
        let p_csr = loaded.csr(p_id);
        assert_eq!(p_csr.num_edges(), 2);
        assert!(p_csr.weights().is_none());
        assert_eq!(p_csr.neighbors(0), &[1u32]);
        assert_eq!(p_csr.neighbors(1), &[0u32]);
    }

    #[test]
    fn test_weights_roundtrip_extreme_values() {
        // The edges of the valid range round-trip bit-exactly.
        let weights: Vec<f32> = vec![
            0.0,
            -0.0,
            f32::from_bits(1), // smallest subnormal
            f32::MIN_POSITIVE,
            1.0,
            f32::MAX,
        ];
        let edges: Vec<(u32, u32)> = (0..6).map(|i| (0, i + 1)).collect();
        let csr = Graph::from_edges(7, &edges, Some(&weights)).unwrap();

        let graph = HeteroGraph::from_parts(
            vec![("n".into(), 7)],
            vec![("n".into(), "e".into(), "n".into(), csr)],
        );

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("adversarial_weights.bin");
        save_hetero_graph(&graph, &path).unwrap();
        let loaded = load_hetero_graph(&path).unwrap();

        let et = loaded.edge_type_id("n", "e", "n").unwrap();
        let csr = loaded.csr(et);
        let bits = |w: &[f32]| w.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(csr.weights().unwrap()), bits(&weights));
    }

    #[test]
    fn test_odd_edge_count_keeps_next_section_aligned() {
        // An unweighted edge type with an odd edge count leaves the file
        // cursor 4 bytes past an 8-byte boundary; the writer must pad so
        // the NEXT edge type's u64 offsets stay aligned. Reading the
        // second type's neighbors exercises the zero-copy u64 cast.
        let odd_edges: Vec<(u32, u32)> = vec![(0, 1), (1, 2), (2, 0)]; // 3 edges (odd)
        let odd_csr = Graph::from_edges(3, &odd_edges, None).unwrap();
        let second_edges: Vec<(u32, u32)> = vec![(0, 2), (1, 0)];
        let second_csr = Graph::from_edges(3, &second_edges, None).unwrap();

        let graph = HeteroGraph::from_parts(
            vec![("n".into(), 3)],
            vec![
                ("n".into(), "odd".into(), "n".into(), odd_csr),
                ("n".into(), "second".into(), "n".into(), second_csr),
            ],
        );

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("odd.bin");
        save_hetero_graph(&graph, &path).unwrap();
        let loaded = load_hetero_graph(&path).unwrap();

        let odd_id = loaded.edge_type_id("n", "odd", "n").unwrap();
        let second_id = loaded.edge_type_id("n", "second", "n").unwrap();
        assert_eq!(loaded.csr(odd_id).neighbors(0), &[1u32]);
        assert_eq!(loaded.csr(second_id).neighbors(0), &[2u32]);
        assert_eq!(loaded.csr(second_id).neighbors(1), &[0u32]);
    }

    #[test]
    fn test_corrupt_type_counts_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("counts.bin");

        // Valid magic + version, absurd type counts. Must error without
        // attempting giant allocations.
        let mut bytes = vec![0u8; HEADER_SIZE];
        bytes[..8].copy_from_slice(MAGIC);
        bytes[8..12].copy_from_slice(&VERSION.to_le_bytes());
        bytes[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        bytes[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
        std::fs::write(&path, &bytes).unwrap();

        let msg = load_hetero_graph(&path).unwrap_err().to_string();
        assert!(msg.contains("exceed the format limit"), "got: {msg}");
    }

    #[test]
    fn test_other_versions_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("version.bin");

        let mut bytes = vec![0u8; HEADER_SIZE];
        bytes[..8].copy_from_slice(MAGIC);
        bytes[8..12].copy_from_slice(&(VERSION + 1).to_le_bytes());
        std::fs::write(&path, &bytes).unwrap();

        let msg = load_hetero_graph(&path).unwrap_err().to_string();
        assert!(msg.contains("unsupported"), "got: {msg}");
    }

    #[test]
    fn test_load_corrupted_magic() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("corrupted.bin");

        // Write garbage that is at least HEADER_SIZE (64) bytes but has wrong magic
        let garbage = vec![0xFFu8; 128];
        std::fs::write(&path, &garbage).unwrap();
        let result = load_hetero_graph(&path);
        assert!(result.is_err());
        let msg = result.unwrap_err().to_string();
        assert!(
            msg.contains("invalid magic"),
            "unexpected error message: {msg}"
        );
    }

    #[test]
    fn test_save_load_large_graph() {
        // 3 node types, 4 edge types, >10K edges total.
        //   user(500), item(1000), tag(50)
        //   user->buys->item  : 500 users buy 8 items each  = 4000
        //   user->likes->item : 500 users like 6 items each = 3000
        //   item->tagged->tag : 1000 items each tagged once  = 1000
        //   user->follows->user: 500 users follow 5 each    = 2500
        //   total = 10500

        // CSR num_nodes must cover both source and destination IDs.
        // For cross-type edges, use max(src_count, dst_count).
        let mut buys = Vec::new();
        for u in 0u32..500 {
            for i in 0u32..8 {
                buys.push((u, (u * 3 + i) % 1000));
            }
        }
        let buys_csr = Graph::from_edges(1000, &buys, None).unwrap();

        let mut likes = Vec::new();
        for u in 0u32..500 {
            for i in 0u32..6 {
                likes.push((u, (u * 7 + i) % 1000));
            }
        }
        let likes_csr = Graph::from_edges(1000, &likes, None).unwrap();

        let mut tagged = Vec::new();
        for item in 0u32..1000 {
            tagged.push((item, item % 50));
        }
        let tagged_csr = Graph::from_edges(1000, &tagged, None).unwrap();

        let mut follows = Vec::new();
        for u in 0u32..500 {
            for f in 0u32..5 {
                follows.push((u, (u + f + 1) % 500));
            }
        }
        let follows_csr = Graph::from_edges(500, &follows, None).unwrap();

        let graph = HeteroGraph::from_parts(
            vec![
                ("user".into(), 500),
                ("item".into(), 1000),
                ("tag".into(), 50),
            ],
            vec![
                ("user".into(), "buys".into(), "item".into(), buys_csr),
                ("user".into(), "likes".into(), "item".into(), likes_csr),
                ("item".into(), "tagged".into(), "tag".into(), tagged_csr),
                ("user".into(), "follows".into(), "user".into(), follows_csr),
            ],
        );

        assert_eq!(graph.total_edges(), 10500);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("large.bin");

        save_hetero_graph(&graph, &path).unwrap();
        let loaded = load_hetero_graph(&path).unwrap();

        // Verify type counts
        assert_eq!(loaded.node_type_count(), 3);
        assert_eq!(loaded.edge_type_count(), 4);

        // Verify node counts
        assert_eq!(loaded.num_nodes(loaded.node_type_id("user").unwrap()), 500);
        assert_eq!(loaded.num_nodes(loaded.node_type_id("item").unwrap()), 1000);
        assert_eq!(loaded.num_nodes(loaded.node_type_id("tag").unwrap()), 50);

        // Verify edge counts
        let buys_id = loaded.edge_type_id("user", "buys", "item").unwrap();
        let likes_id = loaded.edge_type_id("user", "likes", "item").unwrap();
        let tagged_id = loaded.edge_type_id("item", "tagged", "tag").unwrap();
        let follows_id = loaded.edge_type_id("user", "follows", "user").unwrap();

        assert_eq!(loaded.num_edges(buys_id), 4000);
        assert_eq!(loaded.num_edges(likes_id), 3000);
        assert_eq!(loaded.num_edges(tagged_id), 1000);
        assert_eq!(loaded.num_edges(follows_id), 2500);
        assert_eq!(loaded.total_edges(), 10500);

        // Spot-check CSR neighbor data
        let buys_loaded = loaded.csr(buys_id);
        assert_eq!(buys_loaded.degree(0), 8);
        // user 0 buys items: (0*3 + i) % 1000 for i in 0..8 = [0,1,2,3,4,5,6,7]
        assert_eq!(buys_loaded.neighbors(0), &[0u32, 1, 2, 3, 4, 5, 6, 7]);

        let tagged_loaded = loaded.csr(tagged_id);
        assert_eq!(tagged_loaded.degree(0), 1);
        assert_eq!(tagged_loaded.neighbors(0), &[0u32]); // item 0 -> tag 0
        assert_eq!(tagged_loaded.neighbors(49), &[49u32]); // item 49 -> tag 49
        assert_eq!(tagged_loaded.neighbors(50), &[0u32]); // item 50 -> tag 0

        let follows_loaded = loaded.csr(follows_id);
        assert_eq!(follows_loaded.degree(0), 5);
        // user 0 follows: (0+f+1)%500 for f in 0..5 = [1,2,3,4,5]
        assert_eq!(follows_loaded.neighbors(0), &[1u32, 2, 3, 4, 5]);
    }
}
