#![no_main]
//! Fuzz target: feed arbitrary u32 sequences to a C-tree, one value at a
//! time and in sorted batches, against a `BTreeSet` model:
//!   - an insert reports exactly the values that were new
//!   - an insert the arena has no room for changes nothing
//!   - contents, length and membership match the model
//!
//! Run:  cargo +nightly fuzz run ctree_insert_sequences

use libfuzzer_sys::fuzz_target;
use std::collections::BTreeSet;

use aether_graph::{CTreeSet, InsertError};

/// Insert `values` in sorted batches of `size` into an arena of `bytes`.
fn check(values: &[u32], size: usize, bytes: usize) {
    let mut set = CTreeSet::new(bytes);
    let mut model: BTreeSet<u32> = BTreeSet::new();
    for batch in values.chunks(size) {
        let mut batch = batch.to_vec();
        batch.sort_unstable();
        batch.dedup();
        let new = batch.iter().filter(|v| !model.contains(v)).count();
        match set.extend_sorted(&batch) {
            Ok(added) => {
                assert_eq!(added, new, "wrong count of new values");
                model.extend(&batch);
            }
            Err(e) => assert_eq!(e, InsertError::ArenaFull),
        }
        assert_eq!(set.len(), model.len(), "length mismatch");
    }
    assert!(set.to_vec().iter().eq(&model), "contents differ");
    for v in values {
        assert_eq!(set.contains(*v), model.contains(v), "membership of {v}");
    }
}

fuzz_target!(|values: Vec<u32>| {
    // Cap to keep individual fuzz iterations under ~ms.
    if values.len() > 2048 {
        return;
    }
    check(&values, 1, 1 << 20);
    check(&values, 40, 1 << 20);
    // Too small for most inputs: slots are recycled, then run out.
    check(&values, 7, 4 << 10);
});
