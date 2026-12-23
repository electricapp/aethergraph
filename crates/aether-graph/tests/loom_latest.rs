//! Loom check of commit publication and release, compiled from the shipped
//! `src/latest.rs`.
//!
//! A reader takes the latest commit and reads the slot it reaches through an
//! UnsafeCell. The writer publishes the next commit, then rewrites the slot
//! only once no commit that reaches it is held. Loom explores every
//! interleaving and flags any read the rewrite races.
//!
//! Run with:
//!     cargo test -p aether-graph --features loom --test loom_latest

#![cfg(feature = "loom")]

#[path = "../src/latest.rs"]
mod latest;
#[path = "loom_support/mod.rs"]
#[allow(dead_code, unused_imports)]
mod sync;

use latest::{Held, Latest};
use loom::cell::UnsafeCell;
use loom::sync::Arc;
use loom::thread;

const DEAD: u32 = 0xDEAD;

/// Commit `n` reaches slot `n`.
#[derive(Clone, Copy)]
struct Commit(usize);

struct World {
    latest: Latest<Commit>,
    slots: [UnsafeCell<u32>; 3],
}

impl World {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            latest: Latest::new(Commit(0)),
            slots: [0, 1, 2].map(UnsafeCell::new),
        })
    }

    fn read(&self, commit: Commit) {
        self.slots[commit.0].with(|p| {
            // SAFETY: the held commit keeps its slot from being rewritten.
            // Loom verifies this claim.
            let v = unsafe { *p };
            assert_eq!(v as usize, commit.0, "slot rewritten under its commit");
        });
    }

    /// Publish commit `n`, then rewrite every earlier slot nobody reaches.
    fn commit(&self, held: &mut Held<Commit>, n: usize) {
        self.latest.publish(held, |c| c.0 = n);
        let oldest = held.oldest().map_or(n, |c| c.0);
        for slot in &self.slots[..oldest] {
            slot.with_mut(|p| {
                // SAFETY: every commit that reached the slot is released.
                // Loom verifies this claim.
                unsafe { *p = DEAD };
            });
        }
    }
}

#[test]
fn a_held_commit_keeps_its_slots() {
    loom::model(|| {
        let world = World::new();
        let reader = {
            let world = Arc::clone(&world);
            thread::spawn(move || {
                let commit = world.latest.get();
                world.read(*commit);
                // Unchanged for as long as it is held, even though commits
                // are otherwise edited in place.
                let clone = commit.clone();
                drop(commit);
                world.read(*clone);
            })
        };
        let mut held = Held::new();
        world.commit(&mut held, 1);
        world.commit(&mut held, 2);
        reader.join().unwrap();
        assert!(held.oldest().is_none(), "a released commit was kept");
    });
}

#[test]
fn readers_of_different_commits_are_tracked_apart() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        let world = World::new();
        let old = world.latest.get();
        let reader = {
            let world = Arc::clone(&world);
            thread::spawn(move || world.read(*world.latest.get()))
        };
        let mut held = Held::new();
        world.commit(&mut held, 1);
        world.commit(&mut held, 2);
        // The first commit is still held, whatever the other reader did.
        world.read(*old);
        drop(old);
        reader.join().unwrap();
        assert!(held.oldest().is_none());
    });
}
