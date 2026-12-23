//! Property-based and fuzz tests for Chunk, CTree, and DynamicGraph.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use aether_graph::{CTreeSet, Chunk, DynamicGraph, InsertError};
use proptest::prelude::*;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

/// Chunk capacity. Mirrors the crate-internal CHUNK_CAP constant.
const CHUNK_CAP: usize = 15;

// ── helpers ──────────────────────────────────────────────────────────────────

fn is_sorted_strict(s: &[u32]) -> bool {
    s.windows(2).all(|w| w[0] < w[1])
}

fn is_sorted_nonstrict(s: &[u32]) -> bool {
    s.windows(2).all(|w| w[0] <= w[1])
}

/// Proptest strategy: a sorted, deduplicated Vec<u32> with length in [0, max_len].
fn sorted_dedup_vec(max_len: usize) -> impl Strategy<Value = Vec<u32>> {
    prop::collection::hash_set(0..100_000u32, 0..=max_len).prop_map(|s| {
        let mut v: Vec<u32> = s.into_iter().collect();
        v.sort_unstable();
        v
    })
}

// ═══════════════════════════════════════════════════════════════════════════
// Chunk properties
// ═══════════════════════════════════════════════════════════════════════════

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2000))]

    #[test]
    fn insert_maintains_sorted(
        vals in sorted_dedup_vec(CHUNK_CAP - 1),
        val in 0..100_000u32,
    ) {
        let chunk = Chunk::from_sorted(&vals);
        if let Some(new) = chunk.insert(val) {
            let s = new.as_slice();
            prop_assert!(is_sorted_strict(s),
                "chunk not sorted after insert({}): {:?}", val, s);
        }
    }

    #[test]
    fn insert_then_contains(
        vals in sorted_dedup_vec(CHUNK_CAP - 1),
        val in 0..100_000u32,
    ) {
        let chunk = Chunk::from_sorted(&vals);
        if let Some(new) = chunk.insert(val) {
            prop_assert!(new.contains(val),
                "contains({}) false after insert", val);
        }
        if chunk.insert(val).is_none() {
            prop_assert!(chunk.contains(val),
                "insert returned None but contains({}) is false", val);
        }
    }

    #[test]
    fn split_preserves_elements(vals in sorted_dedup_vec(CHUNK_CAP)) {
        let chunk = Chunk::from_sorted(&vals);
        if chunk.is_empty() {
            return Ok(());
        }
        let (left, right) = chunk.split();
        let merged = Chunk::merge(&left, &right);
        prop_assert_eq!(merged.as_slice(), chunk.as_slice(),
            "split then merge changed elements");
    }

    #[test]
    fn merge_is_sorted(vals in sorted_dedup_vec(CHUNK_CAP)) {
        // `Chunk::merge` requires its two inputs to have disjoint key ranges
        // — it's only used in production to recombine the two halves of a
        // `split()`, which is disjoint by construction. Generate disjoint
        // halves the same way: take a sorted/deduped vec and split at the
        // midpoint.
        let mid = vals.len() / 2;
        let a = Chunk::from_sorted(&vals[..mid]);
        let b = Chunk::from_sorted(&vals[mid..]);
        let merged = Chunk::merge(&a, &b);
        prop_assert!(is_sorted_nonstrict(merged.as_slice()),
            "merged chunk not sorted: {:?}", merged.as_slice());
        prop_assert_eq!(merged.as_slice(), vals.as_slice(),
            "merge of two halves did not reconstruct the original");
    }

    #[test]
    fn no_duplicates_after_insert(vals in sorted_dedup_vec(CHUNK_CAP - 1)) {
        if vals.is_empty() {
            return Ok(());
        }
        let chunk = Chunk::from_sorted(&vals);
        let existing = vals[0];
        prop_assert!(chunk.insert(existing).is_none(),
            "insert of existing value {} should return None", existing);
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// CTree properties
// ═══════════════════════════════════════════════════════════════════════════

proptest! {
    #![proptest_config(ProptestConfig::with_cases(500))]

    #[test]
    fn insert_order_does_not_matter(vals in prop::collection::hash_set(any::<u32>(), 1..50)) {
        let order1: Vec<u32> = vals.iter().copied().collect();
        let mut sets = [CTreeSet::new(1 << 20), CTreeSet::new(1 << 20)];
        for &v in &order1 {
            sets[0].insert(v).unwrap();
        }
        for &v in order1.iter().rev() {
            sets[1].insert(v).unwrap();
        }
        prop_assert_eq!(sets[0].to_vec(), sets[1].to_vec());
    }

    #[test]
    fn single_inserts_match_a_btree_set(vals in prop::collection::vec(0..5_000u32, 0..600)) {
        let mut set = CTreeSet::new(4 << 20);
        let mut model = BTreeSet::new();
        for &v in &vals {
            prop_assert_eq!(set.insert(v).unwrap(), model.insert(v), "insert {}", v);
        }
        prop_assert_eq!(set.len(), model.len());
        prop_assert!(set.to_vec().iter().eq(model.iter()));
        for v in 0..5_000 {
            prop_assert_eq!(set.contains(v), model.contains(&v), "contains {}", v);
        }
    }

    /// In an arena too small for the input, every refused batch leaves the
    /// set as it was, and refusals never use up space.
    #[test]
    fn batches_in_a_tight_arena_match_a_btree_set(
        batches in prop::collection::vec(
            prop::collection::btree_set(0..4_000u32, 1..80), 1..60),
        kib in 1..24usize,
    ) {
        let mut set = CTreeSet::new(kib << 10);
        let mut model = BTreeSet::new();
        for batch in &batches {
            let vals: Vec<u32> = batch.iter().copied().collect();
            let new = batch.difference(&model).count();
            match set.extend_sorted(&vals) {
                Ok(added) => {
                    prop_assert_eq!(added, new);
                    model.extend(batch);
                }
                Err(e) => {
                    prop_assert_eq!(e, InsertError::ArenaFull);
                    // Refused again, for the same reason, with nothing lost.
                    let before = set.recycle_stats();
                    prop_assert!(set.extend_sorted(&vals).is_err());
                    prop_assert_eq!(set.recycle_stats(), before);
                }
            }
            prop_assert!(set.to_vec().iter().eq(model.iter()));
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// DynamicGraph properties
// ═══════════════════════════════════════════════════════════════════════════

proptest! {
    #![proptest_config(ProptestConfig::with_cases(500))]

    #[test]
    fn insert_edge_then_has_edge(src in 0..1000u32, dst in 0..1000u32) {
        let g = DynamicGraph::new(1000, 1 << 20);
        {
            let mut w = g.writer_or_panic();
            let _ = w.insert_edge(src, dst);
        }
        prop_assert!(g.has_edge(src, dst),
            "has_edge({}, {}) false after insert", src, dst);
    }

    #[test]
    fn neighbors_always_sorted(
        edges in prop::collection::vec((0..100u32, 0..10_000u32), 0..200)
    ) {
        let g = DynamicGraph::new(10_000, 4 << 20);
        {
            let mut w = g.writer_or_panic();
            for &(src, dst) in &edges {
                let _ = w.insert_edge(src, dst);
            }
        }

        let mut buf = Vec::new();
        for src in 0..100u32 {
            g.neighbors_into(src, &mut buf);
            prop_assert!(is_sorted_strict(&buf),
                "neighbors of vertex {} not sorted: {:?}",
                src, buf.windows(2).find(|w| w[0] >= w[1]));
        }
    }

    #[test]
    fn degree_equals_unique_neighbors(
        edges in prop::collection::vec((0..50u32, 0..1000u32), 0..200)
    ) {
        let g = DynamicGraph::new(1000, 4 << 20);
        let mut expected: HashMap<u32, BTreeSet<u32>> = HashMap::new();

        {
            let mut w = g.writer_or_panic();
            for &(src, dst) in &edges {
                let _ = w.insert_edge(src, dst);
                expected.entry(src).or_default().insert(dst);
            }
        }

        for (src, dsts) in &expected {
            let degree = g.degree(*src);
            let want = dsts.len();
            prop_assert_eq!(degree, want,
                "degree mismatch for vertex {}: got {}, expected {}",
                src, degree, want);
        }
    }

    #[test]
    fn duplicate_edges_idempotent(src in 0..1000u32, dst in 0..1000u32) {
        let g = DynamicGraph::new(1000, 1 << 20);
        let mut w = g.writer_or_panic();
        let _ = w.insert_edge(src, dst);
        let deg1 = g.degree(src);
        let was_new = w.insert_edge(src, dst).unwrap();
        let deg2 = g.degree(src);
        prop_assert!(!was_new,
            "second insert of ({},{}) claimed it was new", src, dst);
        prop_assert_eq!(deg1, deg2,
            "degree changed after duplicate insert: {} -> {}", deg1, deg2);
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// DynamicGraph concurrent invariant
// ═══════════════════════════════════════════════════════════════════════════

proptest! {
    #![proptest_config(ProptestConfig::with_cases(50))]

    #[test]
    fn concurrent_invariant(
        vals in prop::collection::vec(0..10_000u32, 100..=500)
    ) {
        let g = Arc::new(DynamicGraph::new(10_000, 8 << 20));

        let g_writer = Arc::clone(&g);
        let writer = std::thread::spawn(move || {
            let mut w = g_writer.writer_or_panic();
            for &dst in &vals {
                let _ = w.insert_edge(0, dst);
            }
        });

        let g_reader = Arc::clone(&g);
        let reader = std::thread::spawn(move || {
            let mut buf = Vec::new();
            for _ in 0..200 {
                g_reader.neighbors_into(0, &mut buf);
                assert!(is_sorted_strict(&buf),
                    "reader saw unsorted neighbors: first bad pair at {:?}",
                    buf.windows(2).find(|w| w[0] >= w[1]));
            }
        });

        writer.join().unwrap();
        reader.join().unwrap();
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Deterministic stress test
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn stress_10k_inserts() {
    let g = DynamicGraph::new(10_000, 8 << 20);
    let mut rng = SmallRng::seed_from_u64(0xDEAD_BEEF);
    let mut expected: HashMap<u32, BTreeSet<u32>> = HashMap::new();

    {
        let mut w = g.writer_or_panic();
        for _ in 0..10_000 {
            let src = rng.random_range(0..1000u32);
            let dst = rng.random_range(0..10_000u32);
            let _ = w.insert_edge(src, dst);
            expected.entry(src).or_default().insert(dst);
        }
    }

    for (src, dsts) in &expected {
        let mut buf = Vec::new();
        g.neighbors_into(*src, &mut buf);
        let actual: BTreeSet<u32> = buf.iter().copied().collect();
        assert_eq!(
            &actual,
            dsts,
            "mismatch for vertex {}: got {} neighbors, expected {}",
            src,
            actual.len(),
            dsts.len()
        );
        assert!(
            is_sorted_strict(&buf),
            "neighbors of vertex {src} not sorted"
        );
    }

    for (src, dsts) in &expected {
        assert_eq!(
            g.degree(*src),
            dsts.len(),
            "degree mismatch for vertex {src}"
        );
    }

    for (src, dsts) in &expected {
        for dst in dsts {
            assert!(
                g.has_edge(*src, *dst),
                "has_edge({src}, {dst}) returned false"
            );
        }
    }
}
