//! aether-graph — Lock-free dynamic graph with C-tree neighbor lists.
//!
//! Single-writer, multi-reader. Zero allocations on the read path.
//! Designed for GNN sampling at Reddit scale (2B nodes, 100B edges).
//!
//! Each vertex's neighbor list is a small balanced tree of sorted,
//! cache-line-sized chunks. 90% of nodes (degree < 15) are a single
//! chunk — one cache line read, identical cost to static CSR.

mod arena;
mod chunk;
mod compact;
mod ctree;
mod dirty;
mod embedding_cache;
mod gate;
mod graph;
mod historical;
pub mod ingest;
mod latest;
mod node;
mod pad;
mod parallel;
mod set;
mod snapshot;
#[cfg(feature = "wal")]
pub mod wal;
mod writer;

/// What `gate` and `latest` synchronize with. The loom tests compile those
/// files against their own `sync`.
mod sync {
    pub(crate) use std::sync::atomic::{AtomicU64, Ordering, fence};
    pub(crate) use std::sync::{Arc, Mutex};
}

pub use arena::RecycleStats;
pub use chunk::Chunk;
pub use compact::CompactError;
pub use embedding_cache::EmbeddingCache;
pub use graph::DynamicGraph;
pub use historical::{HistoricalBatch, HistoricalSampler};
pub use set::CTreeSet;
pub use snapshot::Snapshot;
#[cfg(feature = "wal")]
pub use wal::{EdgeRecord, ReplayOutcome, WalError, WalWriter, replay as replay_wal};
pub use writer::{CommitError, InsertError, SortedDsts, Writer, WriterError};
