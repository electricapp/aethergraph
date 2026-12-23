//! Miri smoke tests for the `unsafe` blocks in aether-graph.
//!
//! These tests exercise every `unsafe` call site behind the arena, C-tree
//! and embedding cache end-to-end. They are deliberately small so miri can
//! run them in seconds; the proptest suites provide the breadth coverage
//! but are too slow for miri's interpreter. One test runs
//! a real writer/reader race so miri checks the Release/Acquire root
//! publication, not just the single-threaded paths.
//!
//! Run with:
//!     cargo +nightly miri test -p aether-graph --test miri_smoke

use aether_graph::{CTreeSet, Chunk, DynamicGraph, EmbeddingCache};

#[test]
fn chunk_insert_split_merge_roundtrip() {
    let chunk = Chunk::from_sorted(&[1, 3, 5, 7, 9]);
    let inserted = chunk.insert(4).unwrap();
    assert_eq!(inserted.as_slice(), &[1, 3, 4, 5, 7, 9]);
    let (left, right) = inserted.split();
    let merged = Chunk::merge(&left, &right);
    assert_eq!(merged.as_slice(), inserted.as_slice());
}

#[test]
fn ctree_updates_recycling_and_exhaustion_are_clean() {
    // Small enough that slots are reused and finally run out: covers bump
    // and free-list allocation, splits, rebuilds and the refused update.
    let mut set = CTreeSet::new(4 << 10);
    let mut n = 0;
    while set.insert(n).is_ok() {
        n += 1;
    }
    assert!(n > 100, "only {n} fit");
    assert_eq!(set.to_vec(), (0..n).collect::<Vec<_>>());
    assert!((0..n).all(|v| set.contains(v)));
    assert!(set.recycle_stats().free_interiors + set.recycle_stats().pending > 0);
}

#[test]
fn compaction_and_the_embedding_index_are_clean() {
    let mut g = DynamicGraph::new(16, 1 << 16);
    {
        let mut w = g.writer_or_panic();
        for d in 0..16 {
            w.insert_edge(1, d).unwrap();
            w.insert_edge(d, 3).unwrap();
        }
    }
    g.compact().unwrap();
    assert_eq!((g.degree(1), g.degree(2)), (16, 1));
    let (dirty, snapshot) = g.drain_dirty_and_acquire();
    assert_eq!(dirty.len(), 16);
    assert_eq!(snapshot.degree(1), 16);

    let mut cache = EmbeddingCache::new(64, 3);
    cache.update(5, &[1.0, 2.0, 3.0]);
    cache.invalidate(6);
    assert_eq!(cache.get_if_computed(5), Some(&[1.0, 2.0, 3.0][..]));
    assert!(cache.get_if_computed(6).is_none());
}

#[test]
fn concurrent_writer_and_reader_publication_is_clean() {
    // One writer thread publishing roots (Release stores) racing one
    // reader thread loading them (Acquire loads). Every snapshot a reader
    // observes must be a fully-built, strictly sorted tree. Iteration
    // counts are kept small so `cargo miri test` can interpret the whole
    // interleaving space in reasonable time.
    use std::sync::Arc;
    use std::thread;

    let g = Arc::new(DynamicGraph::new(32, 1 << 16));

    let gw = Arc::clone(&g);
    let writer = thread::spawn(move || {
        let mut w = gw.writer_or_panic();
        for i in 0..100u32 {
            w.insert_edge(i % 4, i / 4).unwrap();
        }
    });

    let gr = Arc::clone(&g);
    let reader = thread::spawn(move || {
        let mut buf = Vec::new();
        for _ in 0..25 {
            for v in 0..4u32 {
                let _ = gr.degree(v);
                gr.neighbors_into(v, &mut buf);
                for w in buf.windows(2) {
                    assert!(w[0] < w[1], "reader saw an unsorted snapshot");
                }
            }
        }
    });

    writer.join().unwrap();
    reader.join().unwrap();

    // After the join, every insert is visible.
    let mut buf = Vec::new();
    for v in 0..4u32 {
        g.neighbors_into(v, &mut buf);
        assert_eq!(buf.len(), 25, "vertex {v} missing edges after join");
    }
}

#[test]
fn odd_capacity_keeps_interior_writes_aligned() {
    // 1001 bytes is not a whole interior slot; the arena rounds it down so
    // the interior region (counted from the top) stays 16-byte aligned.
    let g = DynamicGraph::new(8, 1001);
    let mut w = g.writer_or_panic();
    for dst in 0..8u32 {
        w.insert_edge(0, dst).unwrap();
        w.insert_edge(1, dst).unwrap();
    }
    drop(w);
    let mut buf = Vec::new();
    g.neighbors_into(0, &mut buf);
    assert_eq!(buf, (0..8).collect::<Vec<_>>());
}

#[test]
fn recycling_under_shared_and_nested_guards_is_race_free() {
    // A small arena forces slot reuse while two readers (sharing stripes
    // with the main thread's nested guards) traverse; a slot rewritten
    // under a live traversal is a data race miri reports.
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;

    let g = Arc::new(DynamicGraph::new(8, 16 << 10));
    let done = Arc::new(AtomicBool::new(false));
    let readers: Vec<_> = (0..2)
        .map(|_| {
            let g = Arc::clone(&g);
            let done = Arc::clone(&done);
            thread::spawn(move || {
                while !done.load(Ordering::Acquire) {
                    g.for_each_chunk(0, |chunk| {
                        if let Some(&x) = chunk.as_slice().first() {
                            assert!(g.has_edge(0, x));
                        }
                    });
                }
            })
        })
        .collect();
    for round in 0..6u32 {
        let mut w = g.writer_or_panic();
        for i in 0..20u32 {
            let _ = w.insert_edge(0, (round * 20 + i) % 8);
            let _ = w.insert_edge(1 + round % 7, i % 8);
        }
    }
    done.store(true, Ordering::Release);
    for r in readers {
        r.join().unwrap();
    }
}

#[test]
fn batch_strategies_and_snapshot_reads_are_miri_clean() {
    use aether_graph::SortedDsts;

    let g = DynamicGraph::new(512, 1 << 18);
    let wide: Vec<u32> = (0..200).collect();
    {
        let mut w = g.writer_or_panic();
        // Rebuild path.
        w.insert_edges_sorted(3, SortedDsts::new(&wide).unwrap())
            .unwrap();
    }
    let before = g.acquire();
    {
        let mut w = g.writer_or_panic();
        // Path-copy chain on the now-large tree.
        w.insert_edges_sorted(3, SortedDsts::new(&[300, 301]).unwrap())
            .unwrap();
        let mut edges = vec![(9, 1), (8, 2), (9, 0)];
        w.insert_edges(&mut edges).unwrap();
    }
    let after = g.acquire();
    assert_eq!(before.degree(3), 200);
    assert_eq!(after.degree(3), 202);
    assert_eq!(after.degree(9), 2);
    let mut buf = Vec::new();
    after.neighbors_into(3, &mut buf);
    assert_eq!(buf.len(), 202);
}

#[test]
fn dynamic_graph_writer_path_is_miri_clean() {
    let g = DynamicGraph::new(64, 1 << 16);
    let mut w = g.writer_or_panic();
    for src in 0..8u32 {
        for dst in 0..8u32 {
            if src != dst {
                let _ = w.insert_edge(src, dst);
            }
        }
    }
    drop(w);

    for src in 0..8u32 {
        let mut buf = Vec::new();
        g.neighbors_into(src, &mut buf);
        // Sorted ascending.
        for w in buf.windows(2) {
            assert!(w[0] < w[1]);
        }
    }
}
