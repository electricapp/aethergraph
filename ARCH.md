# AetherGraph Architecture

## Public API

```python
from aethergraph import Graph, DynamicGraph, HeteroGraph
from aethergraph.pytorch import NeighborLoader, HeteroNeighborLoader
```

## Crates

| Crate              | Purpose                                                           |
| ------------------ | ----------------------------------------------------------------- |
| `aethergraph-core` | Static CSR graph, homo + hetero sampling, feature store, io_uring |
| `aether-graph`     | Dynamic C-tree graph, lock-free concurrent R/W, arena bump-alloc  |
| `aether-stream`    | AF_XDP ingestion, seqlock features, ibverbs RDMA, GPUDirect       |
| `aether-mem`       | Lock-free slab allocator, HugePages, RDMA/CUDA memory hooks       |
| `aether-epoch`     | `EpochClock` — monotonic version counter shared by subsystems     |
| `aethergraph-py`   | PyO3 Python bindings for all of the above                         |
| `aethergraph-cli`  | CLI tools (convert, info, stats)                                  |

## aethergraph-core — Static Graph Engine

CSR-backed graph with SIMD-accelerated sampling. Memory-mapped from NVMe,
instant startup.

**Sampling design:**

- Generation-tagged direct array for node dedup, chosen by memory budget: one
  `u64` slot per node up to 8M nodes (a 64 MiB table), FxHashMap above that. The
  table is `alloc_zeroed`, so slots a batch never touches are never faulted in.
- Per-call output buffers sized from the previous call plus an eighth of
  headroom, so a steady-state batch reallocates nothing. An exact fit would
  leave roughly half of all calls one element short, and falling short costs a
  full-array copy. Asserted at zero reallocations by
  `tests/sampler_allocations.rs`.
- Pre-allocated scratch reused across calls via `clear()` — zero hot-path
  allocations
- Local indices assigned during sampling — no post-sort, no binary search for
  edge remapping
- Floyd's O(k) sampling, with a generation-stamped table for degrees up to 256
- Double-buffered frontiers — `mem::swap` instead of allocating per hop
- One hop kernel (`loader/kernel.rs`) for every mode and for graphs in memory or
  on disk. It draws row positions first, then resolves them in blocks, so the
  edge entries and dedup slots of a block are prefetched together — or read from
  NVMe in one submission — without changing what is sampled.
- Disjoint and temporal batches give each seed its own subgraph and are laid out
  stage by stage, as in PyG: every seed, then every subgraph's hop-1 nodes, and
  so on.

**Heterogeneous sampling:**

- Multiple CSR matrices (one per edge type) with per-type local node IDs.
- Per-edge-type fanout, with the homogeneous sampler's draws, dedup and block
  prefetching.

**Cache-locality reordering (Rabbit Order, Arai et al. IPDPS 2016):**

- Parallel setup: undirected degrees and the in-edge transpose, so directed
  inputs cluster on both edge directions.
- Incremental aggregation (sequential, ascending degree): each vertex sums the
  edges of everything already merged into it, then merges into the neighbor
  community with the largest modularity gain `2m·w(u,c) − d(u)·d(c)` (aggregated
  community degrees, exact in i128) — only while that gain is positive.
  Communities therefore stop growing at the modularity optimum the greedy order
  reaches instead of collapsing into connected components.
- The merges form a dendrogram; a pre-order walk (each community, then its
  children) emits the permutation. Deterministic: the same graph always gives
  the same permutation.
- Community partitions come from the same dendrogram — `rabbit_partitions()`
  labels each vertex by its top-level community, and
  `reorder_rabbit_with_partitions()` returns both from one detection pass.
- `partition_aligned_batches` uses the partition labels to construct seed
  batches whose neighborhoods overlap, amortizing destination-array reads across
  the batch.
- Measured in `benches/graph_benchmarks.rs::reorder_sampling_speedup` — sampling
  throughput delta on the same seeds before vs. after permutation.

## Feature I/O paths

Four ways a feature row reaches a tensor, chosen at open time.
`AsyncFeatureStore` takes the first the host and the file support: passthrough,
the io_uring gather, then positional reads. The loaders map a file that fits in
half of memory, since copying a cached row beats any read; past that each worker
gathers through an io_uring of its own, and falls back to the mapping.
`FeatureStore` always maps, or pages with `load_paged`.

**NVMe passthrough** (`nvme-passthru`). `IORING_OP_URING_CMD` against `/dev/ng*`
with rows resolved to LBAs through FIEMAP, so a read skips the block layer
entirely. It issues the same coalesced runs as the io_uring gather, cut at
extent boundaries and the device's transfer limit. Probed at store-open and
refused wherever the raw blocks might not be the file's bytes: any filesystem
but ext4 and XFS, encrypted or compressed files, XFS realtime files, and
namespaces formatted with per-block metadata. A batch with an unmapped row goes
to the io_uring gather.

**io_uring gather** (always built on Linux). O_DIRECT where the layout allows
it, the page cache otherwise. Each ring is owned by one thread — work arrives as
a closure over that thread's lane — so the ring keeps a single submitter and can
run `DEFER_TASKRUN` with `SINGLE_ISSUER`; an older kernel gets the best setup it
has. The type of such a ring is not `Send`, so code that would use one off its
thread does not compile. Files and landing buffers are registered, so reads land
via `ReadFixed` and the kernel skips the per-op page pin. The real O_DIRECT
alignment comes from `statx(STATX_DIOALIGN)` rather than a hardcoded 512,
because a 4Kn device rejects a merely 512-aligned layout with `EINVAL`.

A kernel poller (SQPOLL, plus IOPOLL on O_DIRECT files) is opt-in, for every
ring at once: `AETHERGRAPH_SQPOLL=1`, or `AETHERGRAPH_SQPOLL_CPU=<cpu>` to pin
it too. It trades a spinning core for fewer syscalls, and in our measurements
loses more often than it wins; the numbers are in DEPLOYMENT.md.

**mmap** (portable). `MADV_RANDOM` so readahead does not fault 128 KiB per
useful row. A batch that runs into absent pages asks the kernel for all its rows
at once and shares the waiting among threads, rather than taking one fault at a
time. The payload takes no huge-page hint: on a file mapping that hint wins over
`MADV_RANDOM`, and each cold fault would read 2 MiB.

**userfaultfd pager** (`uffd`). Registers an anonymous region and services
faults from the file under a fixed residency budget, so the process holds a
bounded number of pages rather than whatever the kernel chose to keep. Eviction
is degree-weighted: pass node degrees and a hub's pages outlive a leaf's. A
batch first asks the kernel to read its absent pages in the background, because
one thread services the faults. Rows are always copied out, never lent, so a
page that failed to load is reported.

`SharedFeatureStore` (`shm`) is the mapped store over a sealed memfd instead of
the file: the owner copies the file in, header included, and passes the
descriptor over `SCM_RIGHTS`. Processes mapping one file already share its
page-cache pages; the memfd's pages cannot be dropped like file pages or changed
by anyone.

## aether-graph — Dynamic Graph Engine

Lock-free C-tree for live-updating graphs. Single-writer, multi-reader via
functional persistence.

```
Chunk (64 bytes = 1 cache line):
┌────────────────────────────────────────────────┐
│ count: u8 │ pad: 3B │ neighbors: [u32; 15]     │
└────────────────────────────────────────────────┘

C-tree for degree 45 node:
        [Interior]
       /          \
  [Chunk: 15]   [Interior]
               /          \
          [Chunk: 15]   [Chunk: 15]
```

**Design:**

- 90% of nodes (degree < 15) fit in a single chunk — 1 cache line read, same as
  CSR
- Edge insert, one edge or a batch: plan the update without writing, reserve
  exactly the slots it needs, build the new nodes, swap the root atomically.
  Everything that can fail comes before the first write, so a full arena refuses
  an insert without side effects
- Live reads see a consistent neighbor list via functional persistence — the
  tree reached from the root a reader loaded stays intact until the reader
  leaves the gate, which is what holds off recycling of retired slots
- C-tree balance: scapegoat scheme (α = 2/3) — an insert that pushes its path
  past the α-height bound rebuilds the highest weight-unbalanced subtree, so
  depth stays O(log degree) even for monotonically increasing neighbor IDs. A
  batch that touches most of a subtree repacks it instead
- Arena: contiguous region (max 32 GiB — u32 slot indices with a tag bit) that
  the OS commits as it fills, zero-alloc writes; superseded nodes are recycled
  once no reader or held snapshot can still observe them, so steady-state
  footprint tracks live edges rather than total inserts. `DynamicGraph::compact`
  repacks every tree into a fresh arena, optionally of another size
- Snapshots: each commit updates a radix table of roots, in place when no reader
  holds the previous commit, else copy-on-write. `acquire()` clones an `Arc` to
  it, which holds off reclamation of everything it reaches. Snapshot reads are
  gate-free — zero per-vertex synchronization while ingest keeps committing —
  and `snapshot_csr` exports exactly one commit
- 9M inserts/sec, 38M neighbor reads/sec (criterion benchmarks)

## aether-stream — Real-Time Feature Serving

Linux-only kernel-bypass engine. Compiles to empty crate on macOS/Windows.

**Seqlock slot layout (RDMA-safe):**

```
[version: u64] [features: f32 × dim] [stamp: u64]
```

Writers claim the head by CAS (even → odd; same-node writers serialize by
spinning), copy features as relaxed atomic words, store a 64-bit stamp over the
new version and payload in the tail word, then publish the head at the next even
value. Local readers re-load head after the copy. RDMA readers issue one READ
per row and accept it only when the version is even and nonzero and the stamp
matches the bytes that arrived, whatever order the NIC fetched them in; a torn
row is read again, a row never written is an error.
`aethergraph_core::feature_stamp` defines the stamp, `common.cuh` mirrors it for
the kernels, and both are tested against the same known answers.

**ibverbs FFI:** 19 extern C functions, 16 `#[repr(C)]` structs. Non-opaque
`IbvMr` (rkey/lkey fields). `IbvQp` with correct field offsets through `qp_num`.
`IbvSendWrUnion` as a real union with atomic-variant padding.

**GPU pipeline:** `GpuGatherBuffer` (VRAM via cudarc, registered with the NIC
via nvidia-peermem, falling back to dma-buf export under IOMMU-mediated VMs) →
`cuFlushGPUDirectRDMAWrites` after each completion → `SeqlockValidator` (CUDA
kernel compiled at runtime via nvrtc from standalone `.cu` file) → per-batch
owned copy of the output (returned tensors survive subsequent gathers) → DLPack
capsule → `torch.from_dlpack()`.

## Data Flow — Static Graph Training

```
Seed Nodes
    │
    ▼
NeighborLoader (worker threads, results in submission order)
    │
    ├── sample() ───────────── CSR (mmap'd from NVMe)
    │                          Floyd's O(k), zero-alloc
    │
    ├── get_batch() ────────── features (io_uring, mmap, or RDMA into VRAM)
    │
    ├── int64 conversion
    │
    └── PyO3 boundary ──────── numpy via from_vec (zero-copy)
                                │
                                ▼
                          PyG Data object
                          (x, edge_index, n_id, ...)
```

## Data Flow — Dynamic Graph Training

```
Kafka / Event Stream
    │
    ▼
DynamicGraph.insert_edge()
    │ C-tree path copy
    │ Arena bump alloc
    │ Atomic root swap
    │
    ▼
Vertex Array [AtomicU32 roots]
    │
    │  (concurrent, lock-free)
    │
    ▼
Sampler reads C-tree
    │ Iterates sorted chunks
    │ Sees consistent snapshot
    │
    ▼
PyG Data / HeteroData
```

## Data Flow — Live Features (RDMA)

```
Raw Ethernet frames (UDP)
    │
    ▼
┌──────────────────────┐
│  AF_XDP Ingestion    │  ← busy-poll, per-NIC-queue thread, pinned to core
│  (XdpSocket + Umem)  │
└──────────────────────┘
    │
    ▼
┌──────────────────────┐
│   FeatureTable       │  ← seqlock write (head CAS even→odd → write → stamp → head even)
│  (HugePage RAM)      │
└──────────────────────┘
    │                         GPU Node
    ├── TCP Control Plane ──► fetch_advertisement() → base_addr, rkey, schema
    │                         connect_with_qp() → QP endpoint exchange
    │                                │
    └── RDMA READ ◄──────────────── RdmaFeatureClient::gather(node_ids)
                                     │  (one per row, then one
                                     │   cuFlushGPUDirectRDMAWrites)
                                     ▼
                              GpuGatherBuffer (VRAM staging, nvidia-peermem
                              or dma-buf)
                                     │
                                     ▼
                              SeqlockValidator (CUDA kernel)
                              if version even, nonzero, and stamp matches
                              version + payload → compact to output
                              else → retry
                                     │
                                     ▼
                              DLPack → torch.from_dlpack()
                                     │
                                     ▼
                              batch.x on CUDA (< 5us total)
```

## Heterogeneous Sampling

```
HeteroGraph:
  node_types: [user(100K), post(500K), comment(1M), subreddit(10K)]
  edge_types:
    (user, votes, post)          → CSR [100K src × 500K dst]
    (user, writes, comment)      → CSR [100K src × 1M dst]
    (comment, reply_to, comment) → CSR [1M src × 1M dst]
    (post, belongs_to, subreddit)→ CSR [500K src × 10K dst]

HeteroNeighborSampler:
  For each hop:
    For each (node_type, local_id) in frontier:
      For each edge_type where dst_type == node_type:
        sample fanout sources from the incoming adjacency
        assign local indices during sampling (zero post-processing)
```

## Key Types

| Type                    | Crate         | Purpose                                          |
| ----------------------- | ------------- | ------------------------------------------------ |
| `Graph`                 | core          | Static CSR, mmap'd from NVMe                     |
| `HeteroGraph`           | core          | Multi-relational incoming CSR (one per relation) |
| `DynamicGraph`          | aether-graph  | Lock-free C-tree, concurrent R/W                 |
| `NeighborSampler`       | core          | Floyd's O(k) sampling, zero-alloc                |
| `reorder_rabbit`        | core          | Rabbit Order permutation (modularity merge)      |
| `rabbit_partitions`     | core          | Community labels from the same dendrogram        |
| `HeteroNeighborSampler` | core          | Typed multi-hop, pre-computed local indices      |
| `NeighborLoader`        | core          | Ordered worker pool, features read ahead         |
| `FeatureTable`          | aether-stream | Seqlock feature table for RDMA                   |
| `RdmaFeatureClient`     | aether-stream | GPUDirect RDMA gather API                        |
| `Chunk`                 | aether-graph  | 64-byte sorted neighbor chunk (1 cache line)     |
| `Snapshot`              | aether-graph  | One commit of a `DynamicGraph`, pinned           |
| `CTreeSet`              | aether-graph  | One C-tree as a standalone sorted set            |
| `SharedMemoryRing`      | aether-mem    | Lock-free slab with HugePages                    |

## Platform Support

| Platform | Static Graph | Dynamic Graph | Feature I/O    | Streaming     |
| -------- | ------------ | ------------- | -------------- | ------------- |
| Linux    | mmap         | C-tree        | io_uring       | AF_XDP + RDMA |
| macOS    | mmap         | C-tree        | mmap + madvise | N/A           |
| Windows  | mmap         | C-tree        | mmap           | N/A           |

Linux-only subsystems, each behind a cargo feature and each runtime-probed so a
build carrying it still runs where the kernel or hardware does not:

| Subsystem          | Feature         | Falls back to                  |
| ------------------ | --------------- | ------------------------------ |
| NVMe passthrough   | `nvme-passthru` | O_DIRECT io_uring gather       |
| userfaultfd pager  | `uffd`          | `FeatureStore::load` (mmap)    |
| memfd shared store | `shm`           | per-process mmap               |
| `perf_event_open`  | `perf`          | a counter set with none active |
| NUMA placement     | `numa`          | default kernel placement       |
| GPUDirect Storage  | `gds`           | io_uring gather                |

Because these compile nowhere else, `scripts/check-linux.sh` cross-compiles them
with zig from a non-Linux machine. `cargo check` on macOS builds none of them.

## Binary Formats

There is one version of each format, v1, and one reader for it. Graph files and
the WAL name it in their header and are refused if it says anything else. The
exact bytes of each graph file are pinned by
`crates/aethergraph-core/tests/golden_format.rs`.

### Graph (static CSR, `.bin`)

```
[Header: 32 bytes — see `aethergraph_core::internal::mmap::Header`]
  magic               u32  =  0x41455448 ("AETH")
  version             u32  =  1
  num_nodes           u64
  num_edges           u64
  flags               u32  bit 0 = weights, bit 1 = timestamps, bit 2 = compressed
  integrity_checksum  u32  CRC32 (IEEE) of every other byte of the file

Flat payload, each section zero-padded to 8 bytes:
[Offsets:    (num_nodes + 1) × 8 bytes, u64 LE]
[Edges:      num_edges × 4 bytes,       u32 LE]
[Weights:    num_edges × 4 bytes,       f32 LE] (if present)
[Timestamps: num_edges × 8 bytes,       f64 LE] (if present)

Compressed payload, unpadded:
[Offsets:    Elias-Fano record]
[Edges:      StreamVByte record of zigzag deltas]
[Weights, timestamps: as above]
```

Flat files can be mapped in place. Compressed ones, written with
`graph.save(path, compressed=True)`, always decode into owned arrays, so
`storage="mmap"` raises on one. An edge costs by its distance from the one
before it, so they are smallest with ascending neighbor lists.

A flat file's checksum is verified under Full validation only — large files
default to OffsetsOnly, which skips the body hash; a compressed file's always
is.

`num_nodes` is at most `u32::MAX` (node ids are `u32`, and `u32::MAX` itself is
never an id). Every loaded `Graph` records how much it has proven — `HeaderOnly`
(lengths and first/last offsets, the only parts it reads), `OffsetsOnly` (plus
monotone offsets), `Full` (plus every destination in range, weights finite and
non-negative, no NaN timestamp) — and never reports less than was asked for. An
mmap load proves exactly the requested level; owned and compressed loads read
every byte and are always `Full`. `validate_with_mode` raises the level once,
and whole-graph rebuilds (`permute`, Rabbit Order) prove `Full` before touching
the arrays. Saves write a randomly named temporary sibling, fsync it, and rename
it over the target, so a graph still mapped from that path keeps reading its old
contents.

`graph_info` (Python: `Graph.file_shape`) reads the header alone.

### Hetero graph (multi-relational CSR, `.bin`)

64-byte header (magic `"AETHHETG"`, `version` u32, type counts, CRC32 of every
other byte, reserved), node/edge type tables with length-prefixed names, then
one incoming adjacency per edge type: offsets, sources, and optional weights and
timestamps, each zero-padded to 8 bytes. Sampling reads that direction, so a
loaded graph samples straight from the mapping. See
`aethergraph_core::internal::mmap_hetero` for field-level detail. The loader
bounds-checks every section against the file length — corrupt or truncated files
fail at load, not at access.

### Features (`.bin`)

```
[Header: 32 bytes]
  magic        char[8] = "AETHFEAT"
  num_nodes    u64
  feature_dim  u64
  data_offset  u64
[dtype tag: 1 byte at offset 32 — 0 = f32, 1 = f16, 2 = bf16]
[Data: num_nodes × feature_dim × element_size bytes, LE row-major]
```

`element_size` is 4 for f32 and 2 for the half-width types, so an f16 or bf16
file is half the size. bf16 keeps f32's exponent range and loses mantissa bits;
f16 does the reverse. Readers resolve the decoder from the tag, so nothing at
the call site changes.

Decoding dispatches on CPU features once per batch rather than per row: AVX-512
or F16C on x86-64 and NEON on aarch64 for f16, AVX2 for bf16, with a scalar
fallback. `FeatureDtype::row_decoder()` resolves that choice at the batch
boundary and the per-row path is a register-held branch.

## PyG Compatibility

| Feature                 | Homogeneous  | Heterogeneous                     |
| ----------------------- | ------------ | --------------------------------- |
| `data`                  | Graph        | HeteroGraph                       |
| `num_neighbors`         | list[int]    | dict[(src, rel, dst) → list[int]] |
| `input_nodes`           | Tensor       | (node_type, Tensor)               |
| `batch_size`, `shuffle` | yes          | yes                               |
| `pin_memory`            | yes          | yes                               |
| `transform`             | yes          | yes                               |
| `weighted`              | yes          | —                                 |
| `temporal_strategy`     | uniform/last | —                                 |
| `disjoint`              | yes          | —                                 |
| `neighbor_sampler`      | callable     | —                                 |
| Returns                 | PyG Data     | PyG HeteroData                    |

## Determinism guarantees

| API                                    | Determinism                                                                                           |
| -------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `NeighborSampler::sample`              | Bit-deterministic given `seed`, in every mode, from memory or NVMe.                                   |
| `ParallelBatchSampler::sample_batches` | Bit-deterministic given `seed` at any thread count: each batch draws from its position in the stream. |
| `NeighborLoader`                       | As above, and batches arrive in submission order with or without a seed.                              |
| `Graph::reorder_rabbit`                | Bit-deterministic.                                                                                    |
| `HeteroNeighborSampler::sample`        | Bit-deterministic given `seed`.                                                                       |
| RDMA gather paths                      | Statistical only (network reordering / NIC-level interleaving).                                       |

## Epoch / version model

The `aether-epoch` crate ships a single primitive — `EpochClock`, an `AtomicU64`
wrapped in an ergonomic API. Subsystems opt in by accepting an `Arc<EpochClock>`
and bumping it on commit; readers snapshot `EpochClock::current()` to pin a
version before issuing a multi-source read.

| Subsystem                        | Role     | Contract                                                                                                                                                                                                            |
| -------------------------------- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `DynamicGraph`                   | Producer | Advances the clock once per commit. **A guard that panics or fails to commit does NOT advance it** — readers must never observe a version that claims to include partial edits.                                     |
| Future: versioned `FeatureStore` | Producer | Will advance on each batch commit, sharing the same clock with the graph.                                                                                                                                           |
| Reader code (sampler)            | Consumer | Pins `current_epoch` before fan-out; passes it to subsystems for range-checked reads. The RDMA gather path serves latest-value reads only — a seqlock slot holds one version and cannot serve historical snapshots. |

Python: `DynamicGraph.current_epoch` is a `@property` returning `int`.

## Observability

Three independent layers, each used independently.

**1. Structured logging / spans (Rust + Python)**

- Rust uses the `tracing` crate. `#[tracing::instrument]` is attached to
  coarse-grained entry points: `NeighborLoader::new` /
  `NeighborLoader::shutdown`, `FeatureStore::load`, `load_graph`, and
  `Writer::drop` (trace-level event per commit, warn-level on panic-poisoned
  drop). Hot per-sample paths are NOT instrumented — they use atomic counters
  instead.
- Python uses OpenTelemetry through `aethergraph.tracing` (install with
  `pip install aethergraph[otel]`). `NeighborLoader.__iter__` and the Ray
  datasource emit spans named `epoch`, `ray_worker`, `hetero_epoch`.
- Both layers serialize to OTLP — point them at the same collector to get a
  unified trace across the Rust and Python sides of a sampling call.

**2. Atomic counters (zero-cost when unread)**

| Subsystem            | Collector              | Exposed via                                                                              |
| -------------------- | ---------------------- | ---------------------------------------------------------------------------------------- |
| Neighborhood sampler | `SamplingTelemetry`    | `SamplingConfig::telemetry` (Rust); `SamplingTelemetry()` in `SamplingConfig` (Python)   |
| Feature store        | `FeatureLoadTelemetry` | `FeatureStore::with_telemetry` (Rust); `FeatureStore.load(..., telemetry=True)` (Python) |
| Prefetch loader      | `PrefetchStats`        | `NeighborLoader::stats` (always available)                                               |

All three are `Arc`-shared, lock-free, and have negligible overhead. Call
`summary()` / `stats()` to drain at scrape time.

**3. Prometheus exposition**

`aethergraph_core::metrics::MetricsSnapshot` rolls the three collectors into one
snapshot and serializes to Prometheus 0.0.4 text format:

```rust
use aethergraph_core::metrics::MetricsSnapshot;
let snap = MetricsSnapshot::collect(
    Some(&sampling_telemetry),
    feature_store.telemetry(),
    Some(loader.stats()),
);
let exposition: String = snap.to_prometheus();   // serve at GET /metrics
```

Metric names follow `aethergraph_<subsystem>_<event>_total` for counters and
`aethergraph_<subsystem>_<event>` for gauges. There is no embedded HTTP server —
wire `exposition` into whichever framework you host (axum, warp, hyper, etc.).

Python consumers use `prometheus_client` directly against the existing telemetry
attributes (`loader.stats.hit_rate`, `store.telemetry().summary()`, etc.) — no
separate Python-side serializer.

## Durability — WAL

`aether-graph` ships an optional append-only write-ahead log behind the `wal`
Cargo feature. Default builds get no WAL code or runtime cost; callers who need
crash durability opt in:

```rust
use aether_graph::DynamicGraph;
let g = DynamicGraph::open_with_wal("/var/lib/aethergraph/edges.wal", 1_000_000, 8 << 20)?;
```

A 16-byte header (magic, version 1) is followed by 12-byte records:

| Bytes | Field | Notes                                                       |
| ----- | ----- | ----------------------------------------------------------- |
| 0..4  | src   | u32 little-endian; `u32::MAX`, never a vertex, marks a mark |
| 4..8  | dst   | u32 little-endian; for a mark, the record's own position    |
| 8..12 | crc32 | CRC32 (IEEE) of bytes [0..8]                                |

A **mark** says that everything before it was already fsynced. One is written
first thing after a sync and one on close, which is what lets recovery tell a
torn tail from a damaged log.

**Durability contract:**

- `Writer::insert_edge` appends one record to an in-memory buffer **before**
  publishing the edge; a failed append publishes nothing and returns
  `InsertError::WalAppend`. No fsync per record.
- `Writer::commit` calls `fdatasync(2)` once per writer guard, regardless of
  edge count, and returns `Ok` only once the data is durable. With the
  `io-uring` feature on Linux, the write and the fsync are one linked
  submission.
- Dropping a guard commits too, but can only log a failure. Callers that
  acknowledge writes call `commit`; the Python `insert_edge*` methods do, and
  raise `OSError`.
- A guard that cannot commit, or that panics, **poisons the graph**: later
  `writer()` calls return `WriterError::Poisoned`, and snapshots stay at the
  last commit. The log is cut back to that commit too. Recovery means re-opening
  the WAL.
- The WAL file holds an exclusive advisory lock for its lifetime; a second
  `open_with_wal` on the same path fails with `WalError::Locked`.
- Streaming ingest (`aether_graph::ingest`) commits every 65,536 edges, once an
  edge has waited 100 ms, and when its source goes idle or ends.

**Recovery:**

`open_with_wal` replays every record, in batches of about a million, under one
writer guard. The shared `EpochClock` advances once for the whole recovery —
never compare epoch values across a restart. A record that fails its CRC means
one of two things:

- **A mark follows it.** The record was durable once, so the file is damaged.
  Recovery fails with `WalError::Corrupt`, naming the byte, and changes nothing.
- **No mark follows it.** It belongs to a commit that was being written when the
  process died. Recovery cuts the file there and fsyncs before any new append.

Damage to the very last commit of a run that crashed after syncing it looks like
the second case; the format cannot tell them apart.

A record referencing a vertex ≥ the `num_vertices` being recovered into, or an
arena too small for the log's contents, aborts recovery with an error rather
than silently dropping records.

**What is NOT in scope today:**

- Checkpoints — the WAL grows unbounded; no mechanism truncates "everything
  before epoch N" yet. Production users with high ingest rates must rotate
  manually.
- Per-batch atomicity — a single `Writer` guard's inserts are not a transaction.
  A crash mid-guard recovers a prefix, not all-or-nothing.
