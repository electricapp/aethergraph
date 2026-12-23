#![no_main]
//! Fuzz target: feed arbitrary bytes, behind a valid checksum, to the CSR
//! graph loader and assert it either returns a graph that upholds its
//! invariants or an `Err`. The
//! loader must NEVER panic, and a graph loaded under a weaker validation
//! mode must stay memory-safe: guarded accessors agree with each other,
//! and whole-graph rebuilds (`permute`, Rabbit Order) either prove the
//! graph first or refuse it.
//!
//! Run:  cargo +nightly fuzz run csr_loader_bytes

use libfuzzer_sys::fuzz_target;

use aethergraph_core::{
    GraphValidationMode, LoadOptions, NodeId, Storage, graph_info, load_graph_with,
};

/// Graphs above this size skip the O(V + E) rebuilds, keeping each fuzz
/// iteration cheap.
const REBUILD_LIMIT: usize = 1 << 12;

fuzz_target!(|data: &[u8]| {
    let Some(tmp) = aethergraph_fuzz::graph_file("csr", data) else {
        return;
    };

    // Drive every validation mode — each is a separate code path with its
    // own potential panic sites.
    for mode in [
        GraphValidationMode::HeaderOnly,
        GraphValidationMode::OffsetsOnly,
        GraphValidationMode::Full,
    ] {
        for storage in [Storage::Auto, Storage::Owned] {
            let options = LoadOptions {
                storage,
                validation: Some(mode),
            };
            if let Ok(graph) = load_graph_with(&tmp, options) {
                assert!(graph.validated() >= mode);
                if storage == Storage::Owned {
                    assert_eq!(graph.validated(), GraphValidationMode::Full);
                }
                let info = graph_info(&tmp).expect("a loadable file has a valid header");
                assert_eq!(info.num_nodes, graph.num_nodes());
                assert_eq!(info.num_edges, graph.num_edges());
                exercise(&graph);
            }
        }
    }
});

fn exercise(graph: &aethergraph_core::Graph) {
    let degrees = graph.degrees();
    assert_eq!(degrees.len(), graph.num_nodes());
    for v in 0..graph.num_nodes().min(64) as NodeId {
        assert_eq!(graph.degree(v), graph.neighbors(v).len());
        assert_eq!(degrees[v as usize] as usize, graph.degree(v));
    }
    let _ = graph.stats();
    if graph.num_nodes() > REBUILD_LIMIT || graph.num_edges() > REBUILD_LIMIT * 16 {
        return;
    }
    let identity: Vec<NodeId> = (0..graph.num_nodes() as NodeId).collect();
    match graph.permute(&identity) {
        Ok(permuted) => {
            // A successful permute proved the source Full.
            assert_eq!(graph.validated(), GraphValidationMode::Full);
            assert_eq!(permuted.edges(), graph.edges());
            let perm = graph.reorder_rabbit().expect("a Full graph reorders");
            assert_eq!(perm.len(), graph.num_nodes());
        }
        Err(_) => assert!(graph.validate().is_err()),
    }
}
