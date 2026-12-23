//! Compressed graph file: succinct-coded CSR at rest.
//!
//! The flat format stores the CSR arrays as they are (8 bytes per offset,
//! 4 per edge). This format stores the same graph through the codecs in
//! [`internal::succinct`](super::succinct): the offsets prefix-sum as
//! Elias-Fano (a few bits per node) and the edges array as StreamVByte
//! deltas, 1 to 4 bytes by how far apart consecutive neighbors are.
//! Weights and timestamps, when present, follow as raw little-endian
//! `f32` and `f64` — they don't compress through integer codecs.
//!
//! Compression is an at-rest property only: loading decodes into owned
//! flat arrays, so sampling runs at exactly the speed of an owned flat
//! load. That is why an explicit mmap-storage load of a compressed file is
//! refused rather than silently degraded — the caller asked for
//! page-cache-backed storage the format cannot provide.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use tracing::debug;

use super::mmap::{Format, Header, copy_section, write_array};
use super::succinct::{EliasFano, EliasFanoView, StreamVByte};
use crate::graph::csr::alloc_hinted;
use crate::graph::{Graph, GraphValidationMode};

/// Saves a graph in the compressed format, atomically replacing any existing
/// file at `path`. Weights and timestamps are stored when present.
pub fn save_graph_compressed(graph: &Graph, path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    // Encoding needs monotone offsets.
    graph.validate_with_mode(GraphValidationMode::OffsetsOnly)?;

    let ef = EliasFano::encode(graph.offsets());
    let svb = StreamVByte::encode_deltas(graph.edges());
    Header::describing(Format::Compressed, graph)?.save(path, |mut out| {
        ef.write_to(&mut out)?;
        svb.write_to(&mut out)?;
        if let Some(weights) = graph.weights() {
            write_array(&mut out, weights)?;
        }
        if let Some(timestamps) = graph.timestamps() {
            write_array(&mut out, timestamps)?;
        }
        Ok(())
    })?;

    debug!(
        "Compressed graph saved to {}: {} topology bytes vs {} flat",
        path.display(),
        ef.heap_bytes() + svb.heap_bytes(),
        size_of_val(graph.offsets()) + size_of_val(graph.edges()),
    );
    Ok(())
}

/// Decode a compressed graph file into owned storage.
///
/// Decoding touches every value, so the checksum is always verified and the
/// graph always proven `Full`.
pub(crate) fn decode(header: &Header, file: &[u8]) -> Result<Graph> {
    crate::internal::hint::prefetch_mmap_range(file.as_ptr(), file.len());
    let payload = &file[Header::SIZE..];
    header.verify(payload)?;

    let (rows, num_edges) = (header.dims().rows(), header.dims().edges());
    let (ef, ef_len) = EliasFanoView::read_from(payload).context("offsets section")?;
    let (svb, svb_len) = StreamVByte::read_from(&payload[ef_len..]).context("edges section")?;
    ensure!(
        ef.len() == rows + 1,
        "offsets section has {} entries for {rows} nodes",
        ef.len()
    );
    ensure!(
        svb.len() == num_edges,
        "edges section has {} entries, header says {num_edges}",
        svb.len()
    );

    let columns = header.columns();
    let weights_len = if columns.weights { num_edges * 4 } else { 0 };
    let timestamps_len = if columns.timestamps { num_edges * 8 } else { 0 };
    let raw = &payload[ef_len + svb_len..];
    ensure!(
        raw.len() == weights_len + timestamps_len,
        "weights and timestamps take {} bytes, expected {} for {num_edges} edges",
        raw.len(),
        weights_len + timestamps_len
    );
    let (weights, timestamps) = raw.split_at(weights_len);

    let mut offsets = alloc_hinted(ef.len());
    ef.decode_into(&mut offsets).context("offsets section")?;
    let mut edges = alloc_hinted(svb.len());
    svb.decode_into(&mut edges);

    Graph::from_owned_parts(
        offsets,
        edges,
        columns.weights.then(|| copy_section(weights)),
        columns.timestamps.then(|| copy_section(timestamps)),
        GraphValidationMode::Full,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::NodeId;
    use crate::internal::mmap::load_graph;
    use tempfile::NamedTempFile;

    /// A small scale-free-ish graph with sorted neighbor lists.
    fn test_graph(weighted: bool) -> Graph {
        let num_nodes = 500usize;
        let mut offsets = vec![0u64];
        let mut edges: Vec<NodeId> = Vec::new();
        for v in 0..num_nodes {
            let degree = 1 + (v * 7) % 23;
            let mut list: Vec<NodeId> = (0..degree)
                .map(|k| ((v * 31 + k * 97) % num_nodes) as NodeId)
                .collect();
            list.sort_unstable();
            list.dedup();
            edges.extend_from_slice(&list);
            offsets.push(edges.len() as u64);
        }
        let weights =
            weighted.then(|| (0..edges.len()).map(|i| i as f32 * 0.5).collect::<Vec<_>>());
        Graph::from_csr_arrays(num_nodes, offsets, edges, weights).unwrap()
    }

    fn assert_same_graph(a: &Graph, b: &Graph) {
        assert_eq!(a.num_nodes(), b.num_nodes());
        assert_eq!(a.num_edges(), b.num_edges());
        assert_eq!(a.offsets(), b.offsets());
        assert_eq!(a.edges(), b.edges());
        assert_eq!(a.weights(), b.weights());
    }

    #[test]
    fn round_trips_unweighted() {
        let graph = test_graph(false);
        let tmp = NamedTempFile::new().unwrap();
        save_graph_compressed(&graph, tmp.path()).unwrap();
        let back = load_graph(tmp.path()).unwrap();
        assert_same_graph(&graph, &back);
    }

    #[test]
    fn round_trips_weighted() {
        let graph = test_graph(true);
        let tmp = NamedTempFile::new().unwrap();
        save_graph_compressed(&graph, tmp.path()).unwrap();
        let back = load_graph(tmp.path()).unwrap();
        assert_same_graph(&graph, &back);
    }

    #[test]
    fn compresses_below_flat() {
        let graph = test_graph(false);
        let tmp = NamedTempFile::new().unwrap();
        save_graph_compressed(&graph, tmp.path()).unwrap();
        let compressed = std::fs::metadata(tmp.path()).unwrap().len() as usize;
        let flat = (graph.num_nodes() + 1) * 8 + graph.num_edges() * 4;
        assert!(
            compressed < flat / 2,
            "compressed {compressed} bytes vs flat {flat}"
        );
    }

    #[test]
    fn detects_payload_corruption() {
        let graph = test_graph(false);
        let tmp = NamedTempFile::new().unwrap();
        save_graph_compressed(&graph, tmp.path()).unwrap();
        let mut bytes = std::fs::read(tmp.path()).unwrap();
        let mid = Header::SIZE + (bytes.len() - Header::SIZE) / 2;
        bytes[mid] ^= 0xFF;
        std::fs::write(tmp.path(), &bytes).unwrap();
        let err = load_graph(tmp.path()).unwrap_err().to_string();
        assert!(err.contains("checksum"), "unexpected error: {err}");
    }

    #[test]
    fn sampler_runs_on_loaded_graph() {
        use crate::loader::{NeighborSampler, SamplingConfig, Seeds};

        let graph = test_graph(false);
        let tmp = NamedTempFile::new().unwrap();
        save_graph_compressed(&graph, tmp.path()).unwrap();
        let back = load_graph(tmp.path()).unwrap();

        let config = SamplingConfig {
            fanout: vec![5, 3],
            ..Default::default()
        };
        let mut sampler = NeighborSampler::new(&back, config).unwrap();
        let seeds = Seeds::new(vec![0, 1, 2, 3], back.num_nodes()).unwrap();
        let sub = sampler.sample(&seeds).unwrap();
        assert!(sub.num_nodes() >= 4);
    }
}
