//! End-to-end durability tests for [`DynamicGraph::open_with_wal`].

#![cfg(feature = "wal")]

use std::panic::AssertUnwindSafe;
use std::sync::Arc;

use aether_epoch::EpochClock;
use aether_graph::{DynamicGraph, WalError, replay_wal};

fn collect_neighbors(g: &DynamicGraph, v: u32) -> Vec<u32> {
    let mut buf = Vec::new();
    g.neighbors_into(v, &mut buf);
    buf.sort_unstable();
    buf
}

#[test]
fn round_trip_through_wal_recovers_full_graph() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    let path = tmp.path().to_path_buf();

    // Original run: insert a small graph, commit (which fsyncs).
    {
        let g = DynamicGraph::open_with_wal(&path, 16, 1 << 20).unwrap();
        let mut w = g.writer().unwrap();
        for (s, d) in [(0u32, 1u32), (0, 2), (1, 3), (2, 3), (3, 4)] {
            w.insert_edge(s, d).unwrap();
        }
        drop(w); // Triggers fsync.
    }

    // Recovery run: a fresh DynamicGraph reads the WAL and rebuilds the
    // exact same in-memory state.
    let g2 = DynamicGraph::open_with_wal(&path, 16, 1 << 20).unwrap();
    assert_eq!(g2.num_edges(), 5);
    assert_eq!(collect_neighbors(&g2, 0), vec![1, 2]);
    assert_eq!(collect_neighbors(&g2, 1), vec![3]);
    assert_eq!(collect_neighbors(&g2, 2), vec![3]);
    assert_eq!(collect_neighbors(&g2, 3), vec![4]);
    // Recovery is one logical commit: the epoch advances exactly once for
    // the whole replay, regardless of the record count.
    assert_eq!(g2.current_epoch().as_u64(), 1);
}

#[test]
fn recovery_works_across_multiple_writer_batches() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    let path = tmp.path().to_path_buf();

    // Batch 1 commits.
    {
        let g = DynamicGraph::open_with_wal(&path, 16, 1 << 20).unwrap();
        let mut w = g.writer().unwrap();
        w.insert_edge(0, 1).unwrap();
        w.insert_edge(2, 3).unwrap();
    }
    // Batch 2 commits.
    {
        let g = DynamicGraph::open_with_wal(&path, 16, 1 << 20).unwrap();
        // Replay should put us at edge count 2 before any new inserts.
        assert_eq!(g.num_edges(), 2);
        let mut w = g.writer().unwrap();
        w.insert_edge(4, 5).unwrap();
    }
    // Verify final state.
    let g = DynamicGraph::open_with_wal(&path, 16, 1 << 20).unwrap();
    assert_eq!(g.num_edges(), 3);
    assert_eq!(collect_neighbors(&g, 0), vec![1]);
    assert_eq!(collect_neighbors(&g, 2), vec![3]);
    assert_eq!(collect_neighbors(&g, 4), vec![5]);
}

#[test]
fn panicked_writer_leaves_no_records_in_wal() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    let path = tmp.path().to_path_buf();

    {
        let g = Arc::new(DynamicGraph::open_with_wal(&path, 16, 1 << 20).unwrap());
        let g2 = Arc::clone(&g);
        let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut w = g2.writer().unwrap();
            w.insert_edge(0, 1).unwrap();
            w.insert_edge(2, 3).unwrap();
            // Simulate a crash mid-batch — the poisoned drop discards
            // the guard's buffered records instead of flushing them.
            panic!("simulated crash mid-batch");
        }));
        assert!(g.is_poisoned(), "panicked writer must poison the graph");
        assert!(
            g.writer().is_err(),
            "poisoned graph must not hand out writers"
        );
    }

    // The guard never committed, so its records must not be in the log,
    // nor reach it when the WalWriter is dropped.
    let mut count = 0u64;
    let outcome = replay_wal(&path, |_| {
        count += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(
        outcome.applied, 0,
        "panicked guard's records must not persist"
    );
    assert_eq!(count, 0);
    assert!(outcome.truncate_to.is_none());

    let g = DynamicGraph::open_with_wal(&path, 16, 1 << 20).unwrap();
    assert_eq!(g.num_edges(), 0, "recovery must see an empty log");
}

#[test]
fn second_graph_on_same_wal_path_is_rejected_while_locked() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    let path = tmp.path().to_path_buf();

    let g1 = DynamicGraph::open_with_wal(&path, 16, 1 << 20).unwrap();
    match DynamicGraph::open_with_wal(&path, 16, 1 << 20) {
        Err(WalError::Locked) => {}
        Err(other) => panic!("expected Locked, got {other:?}"),
        Ok(_) => panic!("expected Locked, got a second live graph"),
    }

    // Dropping the graph closes the WAL file and releases the lock.
    drop(g1);
    DynamicGraph::open_with_wal(&path, 16, 1 << 20).unwrap();
}

#[test]
fn rejected_opener_leaves_a_live_writers_log_untouched() {
    use std::io::Write;

    let tmp = tempfile::NamedTempFile::new().unwrap();
    let path = tmp.path().to_path_buf();
    let live = DynamicGraph::open_with_wal(&path, 16, 1 << 20).unwrap();
    {
        let mut w = live.writer().unwrap();
        w.insert_edge(0, 1).unwrap();
    }
    // The live writer is mid-append: bytes past the last clean record,
    // exactly what a second opener's replay would read as a torn tail.
    std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(&[0xAA; 5])
        .unwrap();
    let len = std::fs::metadata(&path).unwrap().len();

    match DynamicGraph::open_with_wal(&path, 16, 1 << 20) {
        Err(WalError::Locked) => {}
        Err(other) => panic!("expected Locked, got {other:?}"),
        Ok(_) => panic!("expected Locked, got a second live graph"),
    }
    assert_eq!(
        std::fs::metadata(&path).unwrap().len(),
        len,
        "a rejected opener must not truncate the live writer's log"
    );
    drop(live);
}

#[test]
fn raw_replay_ignores_bytes_appended_after_open() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    let path = tmp.path().to_path_buf();
    {
        let g = DynamicGraph::open_with_wal(&path, 16, 1 << 20).unwrap();
        let mut w = g.writer().unwrap();
        w.insert_edge(0, 1).unwrap();
        w.insert_edge(0, 2).unwrap();
    }
    let live = DynamicGraph::open_with_wal(&path, 16, 1 << 20).unwrap();
    let mut appended = false;
    let outcome = replay_wal(&path, |_| {
        // Grow the log mid-replay, as a live writer would.
        if !appended {
            appended = true;
            let mut w = live.writer().unwrap();
            w.insert_edge(1, 2).unwrap();
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(outcome.applied, 2);
    assert!(
        outcome.truncate_to.is_none(),
        "growth past the length measured at open is not a torn tail"
    );
}

#[test]
fn corrupt_tail_is_truncated_on_recovery() {
    use std::io::Write;

    let tmp = tempfile::NamedTempFile::new().unwrap();
    let path = tmp.path().to_path_buf();

    // Insert some good records, sync.
    {
        let g = DynamicGraph::open_with_wal(&path, 16, 1 << 20).unwrap();
        let mut w = g.writer().unwrap();
        w.insert_edge(0, 1).unwrap();
        w.insert_edge(2, 3).unwrap();
    }
    let len_after_good = std::fs::metadata(&path).unwrap().len();

    // Append a torn-record-shaped chunk of garbage. CRC will not match.
    {
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        f.write_all(&[0xCC; 24]).unwrap();
        f.sync_data().unwrap();
    }
    assert!(std::fs::metadata(&path).unwrap().len() > len_after_good);

    // Recovery should detect the bad tail, replay the good records, and
    // truncate the file back to the boundary.
    let g = DynamicGraph::open_with_wal(&path, 16, 1 << 20).unwrap();
    assert_eq!(g.num_edges(), 2);
    assert_eq!(
        std::fs::metadata(&path).unwrap().len(),
        len_after_good,
        "WAL file was truncated to the last clean record"
    );
}

#[test]
fn short_torn_tail_is_truncated_and_later_appends_survive() {
    use std::io::Write;

    let tmp = tempfile::NamedTempFile::new().unwrap();
    let path = tmp.path().to_path_buf();

    {
        let g = DynamicGraph::open_with_wal(&path, 16, 1 << 20).unwrap();
        let mut w = g.writer().unwrap();
        w.insert_edge(0, 1).unwrap();
        w.insert_edge(2, 3).unwrap();
    }
    let len_after_good = std::fs::metadata(&path).unwrap().len();

    // Torn write that flushed fewer bytes than one record.
    {
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        f.write_all(&[0xAA; 7]).unwrap();
        f.sync_data().unwrap();
    }

    // First recovery must truncate the short tail before appending, so
    // the new record lands on a record boundary.
    {
        let g = DynamicGraph::open_with_wal(&path, 16, 1 << 20).unwrap();
        assert_eq!(g.num_edges(), 2);
        assert_eq!(
            std::fs::metadata(&path).unwrap().len(),
            len_after_good,
            "short tail must be truncated before new appends"
        );
        let mut w = g.writer().unwrap();
        w.insert_edge(4, 5).unwrap();
    }

    // Second recovery: the post-truncation append must survive.
    let g = DynamicGraph::open_with_wal(&path, 16, 1 << 20).unwrap();
    assert_eq!(g.num_edges(), 3);
    assert_eq!(collect_neighbors(&g, 0), vec![1]);
    assert_eq!(collect_neighbors(&g, 2), vec![3]);
    assert_eq!(collect_neighbors(&g, 4), vec![5]);
}

#[test]
fn shared_epoch_clock_is_consistent_after_recovery() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    let path = tmp.path().to_path_buf();

    {
        let g = DynamicGraph::open_with_wal(&path, 16, 1 << 20).unwrap();
        // Three writers, each inserts a UNIQUE edge — three WAL records,
        // three epoch bumps.
        for d in 1..=3u32 {
            let mut w = g.writer().unwrap();
            w.insert_edge(0, d).unwrap();
        }
        assert_eq!(g.num_edges(), 3);
        assert_eq!(g.current_epoch().as_u64(), 3);
    }

    // Recovery is one logical commit: the shared clock advances exactly
    // once for the whole replay.
    let clock = Arc::new(EpochClock::new());
    let g = DynamicGraph::open_with_wal_and_epoch(&path, 16, 1 << 20, Arc::clone(&clock)).unwrap();
    assert_eq!(g.num_edges(), 3);
    assert_eq!(clock.current().as_u64(), 1);
}

#[test]
fn replay_into_smaller_graph_fails_instead_of_dropping_records() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    let path = tmp.path().to_path_buf();

    {
        let g = DynamicGraph::open_with_wal(&path, 100, 1 << 20).unwrap();
        let mut w = g.writer().unwrap();
        w.insert_edge(0, 1).unwrap();
        w.insert_edge(50, 99).unwrap();
    }

    // Reopen with fewer vertices than the log was written against. The
    // (50, 99) record cannot be represented — recovery must error, not
    // silently produce a graph missing edges.
    match DynamicGraph::open_with_wal(&path, 10, 1 << 20) {
        Err(WalError::RecordOutOfRange {
            src,
            dst,
            num_vertices,
        }) => {
            assert_eq!((src, dst), (50, 99));
            assert_eq!(num_vertices, 10);
        }
        Err(other) => panic!("expected RecordOutOfRange, got {other:?}"),
        Ok(_) => panic!("expected RecordOutOfRange, got a recovered graph"),
    }

    // The correct num_vertices still recovers cleanly.
    let g = DynamicGraph::open_with_wal(&path, 100, 1 << 20).unwrap();
    assert_eq!(g.num_edges(), 2);
}

#[test]
fn raw_wal_replay_matches_dynamic_graph_state() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    let path = tmp.path().to_path_buf();

    let edges = [(0u32, 1u32), (1, 2), (2, 3), (0, 3), (1, 3)];
    {
        let g = DynamicGraph::open_with_wal(&path, 16, 1 << 20).unwrap();
        let mut w = g.writer().unwrap();
        for &(s, d) in &edges {
            w.insert_edge(s, d).unwrap();
        }
    }

    // Drive the raw replay API directly; the records should match the
    // edges we inserted, in order.
    let mut got = Vec::new();
    let outcome = replay_wal(&path, |rec| {
        got.push((rec.src, rec.dst));
        Ok(())
    })
    .unwrap();
    assert_eq!(outcome.applied, edges.len() as u64);
    assert!(outcome.truncate_to.is_none());
    assert_eq!(got, edges.to_vec());
}

#[test]
fn replay_builds_the_same_graph_across_its_batches() {
    // More records than one replay batch holds, with repeated sources.
    const NV: u32 = 1 << 12;
    let tmp = tempfile::NamedTempFile::new().unwrap();
    let mut edges: Vec<(u32, u32)> = (0..(1 << 20) + 50_000u32)
        .map(|i| i.wrapping_mul(2_654_435_761))
        .map(|i| (i % NV, (i >> 12) % NV))
        .collect();
    let live = DynamicGraph::open_with_wal(tmp.path(), NV as usize, 64 << 20).unwrap();
    for part in edges.chunks_mut(300_000) {
        let mut w = live.writer().unwrap();
        w.insert_edges(part).unwrap();
        w.commit().unwrap();
    }
    let want = live.snapshot_csr();
    drop(live);
    let back = DynamicGraph::open_with_wal(tmp.path(), NV as usize, 64 << 20).unwrap();
    assert_eq!(back.current_epoch().as_u64(), 1);
    assert!(back.num_edges() > 1 << 20, "all in one batch");
    assert_eq!(back.snapshot_csr(), want);
}
