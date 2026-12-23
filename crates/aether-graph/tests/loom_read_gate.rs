//! Loom check of the arena's reader gate, compiled from the shipped
//! `src/gate.rs`.
//!
//! Readers enter the gate, load the published root and read the slot it
//! names through an UnsafeCell. The writer publishes a fresh slot, then
//! rewrites the superseded one once the gate reaches its grace phase. Loom
//! explores the interleavings and flags any read the rewrite races.
//!
//! One stripe, so every reader shares it — the case where one reader's exit
//! could be mistaken for another's.
//!
//! Run with:
//!     cargo test -p aether-graph --features loom --test loom_read_gate

#![cfg(feature = "loom")]

#[path = "../src/gate.rs"]
mod gate;
#[path = "../src/pad.rs"]
mod pad;
#[path = "loom_support/mod.rs"]
#[allow(dead_code, unused_imports)]
mod sync;

use gate::ReadGate;
use loom::cell::UnsafeCell;
use loom::sync::Arc;
use loom::sync::atomic::{AtomicU32, Ordering};
use loom::thread;

const LIVE: u32 = 7;
const DEAD: u32 = 0xDEAD;

struct World {
    gate: ReadGate<1>,
    root: AtomicU32,
    slots: [UnsafeCell<u32>; 2],
}

impl World {
    fn new() -> Self {
        Self {
            gate: ReadGate::new(),
            root: AtomicU32::new(0),
            slots: [UnsafeCell::new(LIVE), UnsafeCell::new(0)],
        }
    }

    /// Read the slot named by an already loaded root.
    fn read(&self, root: u32) {
        self.slots[root as usize].with(|p| {
            // SAFETY: the gate keeps the slot from being rewritten while
            // this reader is inside it. Loom verifies this claim.
            let v = unsafe { *p };
            assert_eq!(v, LIVE, "reader observed a recycled slot");
        });
    }

    /// Publish slot 1, retire slot 0, and rewrite it if the gate clears
    /// within a bounded number of attempts.
    fn write(&self) {
        self.slots[1].with_mut(|p| {
            // SAFETY: slot 1 is unpublished until the root store below.
            unsafe { *p = LIVE };
        });
        self.root.store(1, Ordering::Release);
        let grace = self.gate.phase().grace();
        for _ in 0..3 {
            if self.gate.advance() >= grace {
                self.slots[0].with_mut(|p| {
                    // SAFETY: the grace phase drained every reader that
                    // could have loaded the old root. Loom verifies this
                    // claim.
                    unsafe { *p = DEAD };
                });
                return;
            }
            thread::yield_now();
        }
    }
}

fn model(f: impl Fn() + Sync + Send + 'static) {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(f);
}

#[test]
fn later_reader_exit_does_not_release_earlier_reader() {
    model(|| {
        let world = Arc::new(World::new());
        let early = {
            let world = Arc::clone(&world);
            thread::spawn(move || {
                let _guard = world.gate.enter();
                world.read(world.root.load(Ordering::Acquire));
            })
        };
        let late = {
            let world = Arc::clone(&world);
            thread::spawn(move || drop(world.gate.enter()))
        };
        world.write();
        early.join().unwrap();
        late.join().unwrap();
    });
}

#[test]
fn nested_guard_exit_does_not_release_outer_guard() {
    model(|| {
        let world = Arc::new(World::new());
        let reader = {
            let world = Arc::clone(&world);
            thread::spawn(move || {
                let _outer = world.gate.enter();
                let root = world.root.load(Ordering::Acquire);
                drop(world.gate.enter());
                world.read(root);
            })
        };
        world.write();
        reader.join().unwrap();
    });
}
