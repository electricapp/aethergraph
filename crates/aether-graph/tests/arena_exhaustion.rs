//! What a full arena may and may not do to the graph: an insert that does
//! not fit is refused, and every published tree reads back exactly.

use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};

use aether_graph::{DynamicGraph, InsertError, SortedDsts};

const NV: u32 = 100_000;
const HUB_DEGREE: u32 = 3000;

/// Deterministic xorshift, so a failing seed reproduces.
struct Rng(u32);

impl Rng {
    fn new(seed: u32) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9) | 1)
    }

    fn below(&mut self, n: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0 % n
    }
}

/// Does `v` read back as exactly `want`? A read that panics does not.
fn reads_back(g: &DynamicGraph, v: u32, want: &BTreeSet<u32>) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        let mut buf = Vec::new();
        g.neighbors_into(v, &mut buf);
        buf.iter().eq(want.iter())
    }))
    .unwrap_or(false)
}

/// Two hubs share a small arena, and one batch adds a few edges to both.
/// Whichever source runs out of space, every hub must hold either its old
/// neighbors or those plus the whole batch.
#[test]
fn batch_that_does_not_fit_leaves_every_hub_intact() {
    let mut refused = 0;
    for seed in 1..60 {
        let mut rng = Rng::new(seed);
        let arena = (36 << 10) + rng.below(16 << 10) as usize;
        let g = DynamicGraph::new(NV as usize, arena);
        let mut load: Vec<(u32, u32)> = (0..2)
            .flat_map(|h| (0..HUB_DEGREE).map(move |i| (h, i * 30 + h)))
            .collect();
        g.writer().unwrap().insert_edges(&mut load).unwrap();
        let mut before = [BTreeSet::new(), BTreeSet::new()];
        for &(h, d) in &load {
            before[h as usize].insert(d);
        }

        let mut batch: Vec<(u32, u32)> = (0..80).map(|i| (i % 2, rng.below(NV))).collect();
        let result = g.writer().unwrap().insert_edges(&mut batch);
        refused += u32::from(result.is_err());

        for (h, old) in before.iter().enumerate() {
            let mut with_batch = old.clone();
            with_batch.extend(batch.iter().filter(|e| e.0 == h as u32).map(|e| e.1));
            let intact = reads_back(&g, h as u32, old) || reads_back(&g, h as u32, &with_batch);
            assert!(intact, "seed {seed}: hub {h} corrupted after {result:?}");
        }
    }
    assert!(refused > 20, "only {refused} batches ran out of space");
}

/// A batch that cannot fit must not use up the space that others need.
#[test]
fn a_refused_batch_leaves_the_free_space_free() {
    let g = DynamicGraph::new(NV as usize, 1 << 20);
    let all: Vec<u32> = (0..NV).collect();
    let all = SortedDsts::new(&all).unwrap();
    let mut w = g.writer().unwrap();
    w.insert_edges_sorted(0, all).unwrap();
    let used = g.arena_used();
    for _ in 0..10 {
        let refused = w.insert_edges_sorted(1, all);
        assert_eq!(refused, Err(InsertError::ArenaFull));
    }
    assert_eq!(g.arena_used(), used);
    for v in 2..1002 {
        assert!(w.insert_edge(v, 1).unwrap(), "vertex {v}");
    }
}

/// Creating a graph must not touch its arena: the OS commits memory as the
/// graph fills.
#[cfg(target_os = "linux")]
#[test]
fn an_empty_arena_takes_no_memory() {
    let resident = || {
        let statm = std::fs::read_to_string("/proc/self/statm").unwrap();
        let pages: usize = statm.split(' ').nth(1).unwrap().parse().unwrap();
        pages * 4096
    };
    let before = resident();
    let g = DynamicGraph::new(1, 1 << 30);
    assert!(resident() - before < 256 << 20);
    drop(g);
}
