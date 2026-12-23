//! Golden-file regression tests for the graph file formats.
//!
//! Pins the exact bytes written and read, so a silent drift (field reorder,
//! padding change, magic typo) fails CI on the first affected commit. See
//! `ARCH.md > Binary Formats`.

use aethergraph_core::{
    EdgeList, Graph, GraphValidationMode, HeteroGraph, LoadOptions, graph_info, load_graph,
    load_graph_with, load_hetero_graph, save_graph, save_graph_compressed, save_hetero_graph,
};
use std::path::Path;

// 3 nodes, edges 0->1, 0->2, 1->2; weights 0.5, 1, 0.25; timestamps 1, -2, 3.5.
const FLAT: &str = "485445410100000003000000000000000300000000000000000000006539ab71\
                    0000000000000000020000000000000003000000000000000300000000000000\
                    01000000020000000200000000000000";
const FLAT_WEIGHTED: &str = "48544541010000000300000000000000030000000000000001000000a9102321\
                             0000000000000000020000000000000003000000000000000300000000000000\
                             010000000200000002000000000000000000003f0000803f0000803e00000000";
const FLAT_TIMED: &str = "48544541010000000300000000000000030000000000000002000000d434c2c6\
                          0000000000000000020000000000000003000000000000000300000000000000\
                          01000000020000000200000000000000000000000000f03f00000000000000c0\
                          0000000000000c40";
const COMPRESSED: &str = "48544541010000000300000000000000030000000000000004000000f356e8de\
                          0400000000000000030000000000000000000000000000000000000001000000\
                          0000000069000000000000000300000000000000010000000100000000000000\
                          0002000000000000000200";
const COMPRESSED_WEIGHTED: &str = "4854454101000000030000000000000003000000000000000500000034e0cfd6\
                                   0400000000000000030000000000000000000000000000000000000001000000\
                                   0000000069000000000000000300000000000000010000000100000000000000\
                                   00020000000000000002000000003f0000803f0000803e";
const COMPRESSED_TIMED: &str = "485445410100000003000000000000000300000000000000060000008a5419f9\
                                0400000000000000030000000000000000000000000000000000000001000000\
                                0000000069000000000000000300000000000000010000000100000000000000\
                                0002000000000000000200000000000000f03f00000000000000c00000000000\
                                000c40";
const HETERO: &str = "4145544848455447010000000200000001000000be5b87c10000000000000000\
                      0000000000000000000000000000000000000000000000000000000000000000\
                      0100000075020000000000000001000000690300000000000000000000000100\
                      0000010000000400000062757973030000000000000000000000000000000000\
                      0200000000000000020000000000000003000000000000000000000001000000\
                      01000000000000000000003f0000803f0000803e00000000";

fn bytes(hex: &str) -> Vec<u8> {
    let digits: Vec<u32> = hex.chars().filter_map(|c| c.to_digit(16)).collect();
    digits.chunks(2).map(|d| (d[0] * 16 + d[1]) as u8).collect()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn small_graph(weights: bool, timestamps: bool) -> Graph {
    let list = EdgeList::new(
        &[0, 0, 1],
        &[1, 2, 2],
        weights.then_some(&[0.5, 1.0, 0.25]),
        timestamps.then_some(&[1.0, -2.0, 3.5]),
    )
    .unwrap();
    Graph::from_edge_list(3, &list).unwrap()
}

/// `save` writes exactly `golden`, and `golden` loads back as `graph` with a
/// verified checksum.
fn assert_golden(graph: &Graph, save: fn(&Graph, &Path) -> anyhow::Result<()>, golden: &str) {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    save(graph, tmp.path()).unwrap();
    assert_eq!(
        hex(&std::fs::read(tmp.path()).unwrap()),
        hex(&bytes(golden))
    );
    std::fs::write(tmp.path(), bytes(golden)).unwrap();
    let full = LoadOptions {
        validation: Some(GraphValidationMode::Full),
        ..Default::default()
    };
    let loaded = load_graph_with(tmp.path(), full).unwrap();
    assert_eq!(loaded.offsets(), graph.offsets());
    assert_eq!(loaded.edges(), graph.edges());
    assert_eq!(loaded.weights(), graph.weights());
    assert_eq!(loaded.timestamps(), graph.timestamps());
}

#[test]
fn flat_files_match_golden_bytes() {
    let save = |g: &Graph, p: &Path| save_graph(g, p);
    assert_golden(&small_graph(false, false), save, FLAT);
    assert_golden(&small_graph(true, false), save, FLAT_WEIGHTED);
    assert_golden(&small_graph(false, true), save, FLAT_TIMED);
}

#[test]
fn compressed_files_match_golden_bytes() {
    let save = |g: &Graph, p: &Path| save_graph_compressed(g, p);
    assert_golden(&small_graph(false, false), save, COMPRESSED);
    assert_golden(&small_graph(true, false), save, COMPRESSED_WEIGHTED);
    assert_golden(&small_graph(false, true), save, COMPRESSED_TIMED);
}

/// 2 "u" and 3 "i" nodes, and a weighted relation 0->0, 1->0, 1->2.
#[test]
fn hetero_files_match_golden_bytes() {
    let list = EdgeList::new(&[0, 1, 1], &[0, 0, 2], Some(&[0.5, 1.0, 0.25]), None).unwrap();
    let graph = HeteroGraph::from_edge_lists(
        vec![("u".into(), 2), ("i".into(), 3)],
        vec![("u".into(), "buys".into(), "i".into(), list)],
    )
    .unwrap();
    let tmp = tempfile::NamedTempFile::new().unwrap();
    save_hetero_graph(&graph, tmp.path()).unwrap();
    assert_eq!(
        hex(&std::fs::read(tmp.path()).unwrap()),
        hex(&bytes(HETERO))
    );
    std::fs::write(tmp.path(), bytes(HETERO)).unwrap();
    let loaded = load_hetero_graph(tmp.path()).unwrap();
    assert_eq!(loaded.edge_type_names(), [("u", "buys", "i")]);
    let buys = loaded.csr(0);
    assert_eq!(
        (buys.neighbors(0), buys.neighbors(1)),
        (&[0][..], &[0, 2][..])
    );
    assert_eq!(buys.weights(), Some(&[0.5, 1.0, 0.25][..]));
}

#[test]
fn other_versions_and_foreign_files_are_refused() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    for (at, value, want) in [
        (4, 0u32, "version"),
        (4, 2, "version"),
        (0, 0xDEAD_BEEF, "magic"),
    ] {
        let mut file = bytes(FLAT);
        file[at..at + 4].copy_from_slice(&value.to_le_bytes());
        std::fs::write(tmp.path(), &file).unwrap();
        for err in [
            load_graph(tmp.path()).unwrap_err(),
            graph_info(tmp.path()).unwrap_err(),
        ] {
            assert!(format!("{err:#}").contains(want), "got: {err:#}");
        }
    }
}
