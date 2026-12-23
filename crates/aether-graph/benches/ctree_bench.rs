//! Benchmarks for aether-graph C-tree dynamic graph.

use aether_graph::DynamicGraph;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use std::hint::black_box;

fn build_graph(num_vertices: usize, num_edges: usize) -> DynamicGraph {
    let mut rng = SmallRng::seed_from_u64(42);
    let arena_bytes = num_edges * 128;
    let g = DynamicGraph::new(num_vertices, arena_bytes);
    {
        let mut w = g.writer_or_panic();
        for _ in 0..num_edges {
            let src = rng.random_range(0..num_vertices as u32);
            let dst = rng.random_range(0..num_vertices as u32);
            let _ = w.insert_edge(src, dst);
        }
    }
    g
}

fn bench_insert(c: &mut Criterion) {
    let mut group = c.benchmark_group("insert_edge");
    group.warm_up_time(std::time::Duration::from_millis(500));
    group.measurement_time(std::time::Duration::from_secs(3));

    for n in [10_000, 100_000] {
        let arena_bytes = 1 << 28;
        let g = DynamicGraph::new(n, arena_bytes);
        let mut writer = g.writer_or_panic();
        let mut rng = SmallRng::seed_from_u64(99);

        group.throughput(Throughput::Elements(1));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| {
                let src = rng.random_range(0..n as u32);
                let dst = rng.random_range(0..n as u32);
                let _ = black_box(writer.insert_edge(src, dst));
            });
        });
    }
    group.finish();
}

fn bench_neighbor_read(c: &mut Criterion) {
    let mut group = c.benchmark_group("neighbors_into");
    group.warm_up_time(std::time::Duration::from_millis(500));
    group.measurement_time(std::time::Duration::from_secs(3));

    for (n, e) in [(10_000, 100_000), (100_000, 1_000_000)] {
        let g = build_graph(n, e);
        let mut rng = SmallRng::seed_from_u64(99);
        let mut buf = Vec::with_capacity(256);

        group.throughput(Throughput::Elements(1));
        group.bench_with_input(BenchmarkId::new("nodes", n), &n, |b, _| {
            b.iter(|| {
                let v = rng.random_range(0..n as u32);
                g.neighbors_into(v, &mut buf);
                black_box(buf.len());
            });
        });
    }
    group.finish();
}

fn bench_has_edge(c: &mut Criterion) {
    let mut group = c.benchmark_group("has_edge");
    group.warm_up_time(std::time::Duration::from_millis(500));
    group.measurement_time(std::time::Duration::from_secs(3));

    let g = build_graph(100_000, 1_000_000);
    let mut rng = SmallRng::seed_from_u64(99);

    group.throughput(Throughput::Elements(1));
    group.bench_function("100k_1m", |b| {
        b.iter(|| {
            let src = rng.random_range(0..100_000u32);
            let dst = rng.random_range(0..100_000u32);
            black_box(g.has_edge(src, dst));
        });
    });
    group.finish();
}

fn bench_degree(c: &mut Criterion) {
    let mut group = c.benchmark_group("degree");
    group.warm_up_time(std::time::Duration::from_millis(500));
    group.measurement_time(std::time::Duration::from_secs(3));

    let g = build_graph(100_000, 1_000_000);
    let mut rng = SmallRng::seed_from_u64(99);

    group.throughput(Throughput::Elements(1));
    group.bench_function("100k_1m", |b| {
        b.iter(|| {
            let v = rng.random_range(0..100_000u32);
            black_box(g.degree(v));
        });
    });
    group.finish();
}

/// A graph of `num_vertices` in which every root-table leaf is its own
/// allocation, as in a graph that has been ingesting for a while.
fn populated(num_vertices: u32) -> DynamicGraph {
    let g = DynamicGraph::new(num_vertices as usize, 1 << 28);
    let mut w = g.writer_or_panic();
    for v in (0..num_vertices).step_by(256) {
        w.insert_edge(v, 1).unwrap();
    }
    w.commit().unwrap();
    g
}

/// One edge per guard: what a per-event ingest loop pays.
fn bench_commit(c: &mut Criterion) {
    let mut group = c.benchmark_group("commit_one_edge");
    for n in [1u32 << 16, 1 << 23] {
        let g = populated(n);
        let mut rng = SmallRng::seed_from_u64(99);
        let mut one = || {
            let mut w = g.writer_or_panic();
            let _ = w.insert_edge(rng.random_range(0..n), rng.random_range(0..n));
            w.commit().unwrap()
        };
        group.bench_function(BenchmarkId::new("no_reader", n), |b| b.iter(&mut one));
        // The previous commit is held at every commit, so nothing can be
        // updated in place.
        let mut held = g.acquire();
        group.bench_function(BenchmarkId::new("snapshot_held", n), |b| {
            b.iter(|| {
                let epoch = one();
                held = g.acquire();
                epoch
            });
        });
    }
    group.finish();
}

fn bench_acquire(c: &mut Criterion) {
    let g = build_graph(10_000, 100_000);
    c.bench_function("acquire", |b| b.iter(|| black_box(g.acquire())));
}

/// Small batches into one large tree.
fn bench_hub_batches(c: &mut Criterion) {
    let mut group = c.benchmark_group("hub_batch");
    const N: u32 = 1 << 20;
    for k in [1usize, 16, 256] {
        let mut hub: Vec<(u32, u32)> = (0..N).step_by(8).map(|d| (0, d)).collect();
        let g = DynamicGraph::try_from_edges(N as usize, &mut hub, 1 << 28).unwrap();
        let mut rng = SmallRng::seed_from_u64(99);
        let mut w = g.writer_or_panic();
        group.throughput(Throughput::Elements(k as u64));
        group.bench_function(BenchmarkId::from_parameter(k), |b| {
            b.iter(|| {
                let mut batch: Vec<_> = (0..k).map(|_| (0, rng.random_range(0..N))).collect();
                w.insert_edges(&mut batch).unwrap()
            });
        });
    }
    group.finish();
}

fn bench_export(c: &mut Criterion) {
    let mut group = c.benchmark_group("snapshot_csr");
    group.sample_size(10);
    for (n, e) in [(10_000, 100_000), (200_000, 2_000_000)] {
        let g = build_graph(n, e);
        group.throughput(Throughput::Elements(g.num_edges()));
        group.bench_function(BenchmarkId::new("edges", e), |b| {
            b.iter(|| black_box(g.snapshot_csr()));
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_insert,
    bench_neighbor_read,
    bench_has_edge,
    bench_degree,
    bench_commit,
    bench_acquire,
    bench_hub_batches,
    bench_export
);
criterion_main!(benches);
