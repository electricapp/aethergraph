//! Graph storage and representation.
//!
//! This module provides the core `Graph` type - a CSR (Compressed Sparse Row)
//! representation optimized for GNN neighborhood sampling.

mod async_graph;
mod build;
pub(crate) mod csr;
mod edge_text;
pub mod hetero;
mod reorder;

pub use async_graph::AsyncCsrGraph;
pub use build::EdgeList;
pub use csr::{
    Csr, CsrView, EdgeOffset, Graph, GraphStats, GraphValidationMode, MAX_NODES, NodeId,
    TimestampError,
};
pub use edge_text::{Delimiter, EdgeTextError, EdgeTextFormat, read_edge_text};
pub use hetero::{
    EdgeTypeId, EdgeTypeMeta, HeteroBuildError, HeteroGraph, InAdjacency, NodeTypeId, NodeTypeMeta,
};
pub use reorder::partition_aligned_batches;
