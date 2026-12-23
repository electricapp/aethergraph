//! AetherGraph Core - High-performance graph storage for GNN training
//!
//! This library provides zero-copy, memory-mapped graph storage optimized for
//! neighborhood sampling in Graph Neural Networks at billion-scale.
//!
//! # Public API
//!
//! The public API is intentionally minimal:
//!
//! - [`Graph`] - Load and query graphs
//! - [`NeighborLoader`] - Sample k-hop neighborhoods with prefetching
//!
//! Everything else is internal implementation detail.

pub mod features;
pub mod graph;
pub(crate) mod internal;
pub mod loader;
pub mod metrics;

/// Re-exported epoch primitives. Lives in `aether-epoch` so both
/// `aether-graph` (dynamic writer) and this crate (feature store, samplers)
/// can share the same monotonic version clock without a circular dep.
pub use aether_epoch::{Epoch, EpochClock};

// Primary public exports
pub use graph::{
    AsyncCsrGraph, Csr, CsrView, Delimiter, EdgeList, EdgeOffset, EdgeTextError, EdgeTextFormat,
    EdgeTypeId, EdgeTypeMeta, Graph, GraphStats, GraphValidationMode, HeteroBuildError,
    HeteroGraph, InAdjacency, MAX_NODES, NodeId, NodeTypeId, NodeTypeMeta, TimestampError,
    partition_aligned_batches, read_edge_text,
};
pub use loader::{
    ALL_NEIGHBORS, BuildError, Draw, FeatureReader, HeteroFanout, HeteroNeighborLoader,
    HeteroNeighborSampler, HeteroSampledSubgraph, HeteroSamplingConfig, HopCounts, LoadedBatch,
    Loader, LoaderOptions, NeighborLoader, NeighborSampler, ParallelBatchSampler, PrefetchError,
    PrefetchStats, PrefetchWork, RaggedFanout, SampleError, SampledSubgraph, SamplerConfigError,
    SamplingConfig, SeedError, Seeds, SubgraphType, SubmitError, SyncFeatureStore,
    TemporalStrategy,
};

// Feature store exports (needed for file-backed features)
pub use features::{
    AsyncFeatureStore, FeatureData, FeatureDtype, FeatureLoadTelemetry, FeatureStore,
    NodeFeatureSource,
};
pub use features::{FeatureHeader, parse_feature_header};
#[cfg(all(target_os = "linux", feature = "gds"))]
pub use features::{GdsFeatureStore, GdsReadResult, gds_driver_close, gds_driver_open};
#[cfg(all(target_os = "linux", feature = "shm"))]
pub use features::{ShareHandle, SharedFeatureStore};
pub use features::{
    create_features, save_feature_data, save_features, save_features_bf16, save_features_f16,
    save_features_ndarray,
};

// Graph (de)serialization entry points — public API surface; the `internal`
// module path is an implementation detail.
pub use internal::compressed_graph::save_graph_compressed;
/// Fork-safe entry into rayon, for hosts that fork (Python's `multiprocessing`).
pub use internal::fork;
pub use internal::mmap::{
    GraphInfo, LoadOptions, Storage, graph_info, load_graph, load_graph_with, save_graph,
};
pub use internal::mmap_hetero::{load_hetero_graph, save_hetero_graph};
#[cfg(feature = "parquet")]
pub use internal::parquet_import::{from_parquet, from_parquet_files};
#[cfg(all(target_os = "linux", feature = "perf"))]
pub use internal::perf::{Counter, CounterReadings, CounterSet};
/// Counter-based RNG shared by CPU sampling oracles and GPU kernels.
pub use internal::philox::{philox_u32, philox4x32_10, reservoir_sample};
/// Feature-slot geometry, version rule and row stamp shared by host and device
/// readers.
pub use internal::seqlock::{
    FEATURE_SLOT_HEAD_BYTES, FEATURE_SLOT_STRIDE_ALIGN, feature_payload_sum,
    feature_slot_published, feature_slot_size, feature_slot_stride, feature_slot_tail_offset,
    feature_stamp, feature_stamp_word,
};
#[cfg(all(target_os = "linux", feature = "shm"))]
pub use internal::shm::{SharedRegion, recv_fd, send_fd, socket_pair};
/// The states of a [`SharedRegion`], to name one in a signature or a field.
#[cfg(all(target_os = "linux", feature = "shm"))]
pub mod region_state {
    pub use crate::internal::shm::{Live, Sealed, Writable};
}
// Vectorized bf16 → f32 conversion with runtime SIMD dispatch (AVX2, scalar
// fallback). The f16 path is reached through `FeatureDtype::row_decoder`,
// which resolves its dispatch once per batch rather than per call.
/// KERNELS.md Tier B / K4 device-path types (builders + loaders).
pub use internal::device::{
    BamController, CoherentAllocation, CoherentPlacementHint, CxlNumaBinding, DamonConfig,
    DamonSysfs, DevxGpuEthPlan, FdpPlacementId, FlexIoHost, IbgdaQueue, Mlx5RdmaReadWqe, NvmeRwSqe,
    P2pdmaPath, P2pdmaPolicy, SchedExtLoader, SchedExtPolicy, ZoneAppendWal, validate_p2pdma_path,
};
/// Block-scaled int8 codec for the feature payload — the per-batch term the
/// succinct topology codecs above do not touch.
pub use internal::feature_codec::{BlockScaledI8, FeatureCodecError};
pub use internal::simd::bf16_le_to_f32;
pub use internal::succinct::{EliasFano, StreamVByte};
pub use internal::telemetry::{SamplingTelemetry, TelemetrySummary};
#[cfg(all(target_os = "linux", feature = "uffd"))]
pub use internal::uffd::{
    FileSource, PageSource, PageWeights, PagedRegion, page_size as uffd_page_size,
};
