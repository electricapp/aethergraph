//! Commit latency of a WAL-backed graph.
//!
//! On Linux the `io-uring` feature swaps the commit's write + fdatasync for
//! one linked submission. To compare the two on one device:
//!
//! ```text
//! export AETHER_WAL_BENCH_DIR=/path/on/the/device
//! cargo bench -p aether-graph --features wal --bench wal_bench -- --save-baseline portable
//! cargo bench -p aether-graph --features "wal io-uring" --bench wal_bench -- --baseline portable
//! ```

use aether_graph::DynamicGraph;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use std::path::PathBuf;

const NV: u32 = 1 << 20;

fn bench_commit(c: &mut Criterion) {
    let base = std::env::var_os("AETHER_WAL_BENCH_DIR");
    let base = base.map_or_else(std::env::temp_dir, PathBuf::from);
    let dir = tempfile::tempdir_in(base).expect("bench directory");

    let mut group = c.benchmark_group("wal_commit");
    // Up to a full ingest interval, which fills most of the staging buffer.
    for edges in [1u32, 64, 4096, 65_536] {
        let path = dir.path().join(format!("{edges}.wal"));
        let g = DynamicGraph::open_with_wal(path, NV as usize, 1 << 30).expect("open");
        let mut i = 0u32;
        group.throughput(Throughput::Elements(edges.into()));
        group.bench_function(BenchmarkId::from_parameter(edges), |b| {
            b.iter(|| {
                let mut w = g.writer().expect("writer");
                for _ in 0..edges {
                    // Odd multipliers permute u32: every edge is new.
                    let x = i.wrapping_mul(2_654_435_761);
                    w.insert_edge(x % NV, x / NV).expect("insert");
                    i += 1;
                }
                w.commit().expect("commit")
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_commit);
criterion_main!(benches);
