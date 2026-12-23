//! Snapshot semantics: commit atomicity, pin-held stability under churn,
//! epoch bookkeeping, and compact interplay.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use aether_graph::DynamicGraph;

fn insert_all(g: &DynamicGraph, edges: &[(u32, u32)]) {
    let mut w = g.writer().unwrap();
    for &(s, d) in edges {
        w.insert_edge(s, d).unwrap();
    }
}

#[test]
fn snapshot_reflects_only_committed_state() {
    let g = DynamicGraph::new(64, 1 << 20);
    let s0 = g.acquire();
    assert_eq!(s0.num_edges(), 0);
    assert_eq!(s0.degree(0), 0);

    insert_all(&g, &[(0, 1), (0, 2)]);
    // Acquired before the commit: still empty.
    assert_eq!(s0.degree(0), 0);

    let s1 = g.acquire();
    assert_eq!(s1.num_edges(), 2);
    assert_eq!(s1.degree(0), 2);
    assert!(s1.has_edge(0, 1) && s1.has_edge(0, 2));
    assert!(!s1.has_edge(0, 3));

    // Mid-guard state is invisible to a fresh acquire.
    let mut w = g.writer().unwrap();
    w.insert_edge(0, 3).unwrap();
    assert_eq!(g.acquire().degree(0), 2);
    drop(w);
    assert_eq!(g.acquire().degree(0), 3);
    // Older snapshots are unmoved.
    assert_eq!(s1.degree(0), 2);
    assert_eq!(s0.degree(0), 0);
}

#[test]
fn pinned_snapshot_survives_recycling_churn() {
    let g = DynamicGraph::new(16, 4 << 20);
    insert_all(&g, &[(1, 10), (1, 11), (1, 12)]);
    let snap = g.acquire();

    // Heavy churn on the same vertex across many commits recycles the
    // slots of every superseded tree — except those the pin holds.
    for round in 0u32..200 {
        let mut w = g.writer().unwrap();
        for i in 0..64 {
            let dst = (round * 64 + i) % 16;
            let _ = w.insert_edge(1, dst);
        }
    }

    let mut buf = Vec::new();
    snap.neighbors_into(1, &mut buf);
    assert_eq!(buf, vec![10, 11, 12]);
    assert_eq!(snap.degree(1), 3);

    // Live graph moved on.
    assert_eq!(g.degree(1), 16);
    drop(snap);
}

#[test]
fn snapshot_epoch_matches_clock() {
    let g = DynamicGraph::new(8, 1 << 20);
    assert_eq!(g.acquire().epoch(), g.current_epoch());
    insert_all(&g, &[(0, 1)]);
    assert_eq!(g.acquire().epoch(), g.current_epoch());
    insert_all(&g, &[(0, 2)]);
    let s = g.acquire();
    assert_eq!(s.epoch(), g.current_epoch());
    assert_eq!(s.epoch().as_u64(), 2);
}

#[test]
fn empty_commit_keeps_previous_snapshot() {
    let g = DynamicGraph::new(8, 1 << 20);
    insert_all(&g, &[(0, 1)]);
    let e1 = g.acquire().epoch();
    // Duplicate-only guard stores no roots: epoch advances, snapshot stays.
    insert_all(&g, &[(0, 1)]);
    assert!(g.current_epoch() > e1);
    let s = g.acquire();
    assert_eq!(s.epoch(), e1);
    assert_eq!(s.degree(0), 1);
}

#[test]
fn snapshots_stay_exact_across_many_sparse_commits() {
    // Spans several root-table subtrees; each commit touches a scattered
    // handful of leaves, so most of every snapshot is shared structure.
    const N: u32 = 300_000;
    let g = DynamicGraph::new(N as usize, 16 << 20);
    let mut snaps = Vec::new();
    let mut expected: Vec<Vec<(u32, usize)>> = Vec::new();
    let probes: Vec<u32> = (0..N).step_by(9_973).collect();
    for round in 0..12u32 {
        {
            let mut w = g.writer().unwrap();
            for (i, &v) in probes.iter().enumerate() {
                if (i as u32 + round).is_multiple_of(3) {
                    w.insert_edge(v, (v + round + 1) % N).unwrap();
                }
            }
        }
        let s = g.acquire();
        expected.push(probes.iter().map(|&v| (v, s.degree(v))).collect());
        snaps.push(s);
    }
    for (s, want) in snaps.iter().zip(&expected) {
        for &(v, deg) in want {
            assert_eq!(s.degree(v), deg, "vertex {v} moved under its snapshot");
        }
    }
    let last = snaps.last().unwrap();
    for &v in &probes {
        assert_eq!(last.degree(v), g.degree(v));
    }
}

#[test]
fn snapshot_csr_is_a_commit_cut() {
    let g = DynamicGraph::new(4, 1 << 20);
    insert_all(&g, &[(0, 1), (0, 2), (2, 3), (3, 0)]);
    let snap = g.acquire();
    insert_all(&g, &[(1, 3), (0, 3)]);

    let (offsets, edges) = snap.snapshot_csr();
    assert_eq!(offsets, vec![0, 2, 2, 3, 4]);
    assert_eq!(edges, vec![1, 2, 3, 0]);
}

#[test]
fn clones_pin_independently() {
    let g = DynamicGraph::new(8, 1 << 20);
    insert_all(&g, &[(0, 1)]);
    let a = g.acquire();
    let b = a.clone();
    drop(a);
    insert_all(&g, &[(0, 2)]);
    assert_eq!(b.degree(0), 1);
}

#[test]
fn out_of_range_vertex_reads_empty() {
    let g = DynamicGraph::new(4, 1 << 20);
    let s = g.acquire();
    assert_eq!(s.degree(99), 0);
    assert!(!s.has_edge(99, 0));
}

#[test]
fn compact_waits_for_every_owned_snapshot() {
    let mut g = Arc::new(DynamicGraph::new(8, 1 << 20));
    insert_all(&g, &[(0, 1), (0, 2)]);
    let snap = g.acquire_owned();
    // `compact` needs the graph to itself, and a snapshot shares it. (One
    // from `acquire` borrows the graph, so that case does not compile.)
    assert!(Arc::get_mut(&mut g).is_none());
    drop(snap);
    Arc::get_mut(&mut g).unwrap().compact().unwrap();
    let s = g.acquire();
    assert_eq!(s.degree(0), 2);
    assert!(s.has_edge(0, 1));
}

#[test]
fn owned_snapshot_outlives_every_other_handle() {
    let g = Arc::new(DynamicGraph::new(8, 1 << 20));
    insert_all(&g, &[(0, 1), (0, 2)]);
    let snap = g.acquire_owned();
    drop(g);
    assert_eq!(snap.degree(0), 2);
}

#[test]
fn unheld_commits_reuse_the_table_and_held_ones_do_not() {
    // The same vertices, committed over and over with and without a reader:
    // every held snapshot must keep its own state either way.
    let g = DynamicGraph::new(1 << 17, 16 << 20);
    let mut held = Vec::new();
    for round in 0..200u32 {
        insert_all(&g, &[(round % 3, round), (90_000 + round, round)]);
        if round % 5 == 0 {
            held.push((round, g.acquire()));
        }
    }
    for (round, s) in &held {
        for v in 0..3 {
            let want = (0..=*round).filter(|r| r % 3 == v).count();
            assert_eq!(s.degree(v), want, "round {round}, vertex {v}");
        }
        assert_eq!(s.degree(90_000 + round), 1);
        assert_eq!(s.degree(90_001 + round), 0);
        assert_eq!(s.num_edges(), u64::from(round + 1) * 2);
    }
}

#[test]
fn exports_during_ingest_never_split_a_commit() {
    // Every commit adds one edge at each end of the vertex range.
    const N: u32 = 20_000;
    let g = DynamicGraph::new(N as usize, 64 << 20);
    let done = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            for d in 1..5_000 {
                insert_all(&g, &[(0, d), (N - 1, d)]);
            }
            done.store(true, Ordering::Release);
        });
        while !done.load(Ordering::Acquire) {
            let (offsets, edges) = g.snapshot_csr();
            let degree = |v: usize| offsets[v + 1] - offsets[v];
            assert_eq!(degree(0), degree(N as usize - 1));
            assert_eq!(edges.len() as u64, 2 * degree(0));
        }
    });
}

#[test]
fn arena_pressure_relieved_by_dropping_snapshot() {
    // One edge per guard: each commit supersedes the previous guard's
    // tree, so its garbage is "old" and stays pinned by the snapshot
    // until the drop below lets it drain.
    let g = DynamicGraph::new(4096, 96 << 10);
    insert_all(&g, &[(0, 1)]);
    let snap = g.acquire();

    let mut full_at = None;
    for dst in 0u32..100_000 {
        let mut w = g.writer().unwrap();
        if w.insert_edge(1, dst).is_err() {
            full_at = Some(dst);
            break;
        }
    }
    let next = full_at.expect("pinned per-commit churn should exhaust a small arena");

    drop(snap);
    // With the pin gone the old batches drain; the insert's internal
    // reclaim-and-retry path finds the freed slots.
    let mut w = g.writer().unwrap();
    w.insert_edge(1, next).unwrap();
}
