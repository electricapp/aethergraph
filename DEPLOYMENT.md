# Deployment tuning

Placement and build guidance for peak throughput on real training hosts.
Everything here is optional — the defaults are correct, just not always placed
optimally on multi-socket machines.

## NUMA placement

On a 2-socket trainer the sampler threads, the io_uring threads, and the
feature/graph mappings should all live on the socket that owns the NVMe drive
and the NIC. Cross-socket traffic on the feature gather path costs 1.5-2x
latency per miss.

Find the right socket:

```bash
cat /sys/class/nvme/nvme0/device/numa_node
cat /sys/class/net/eth0/device/numa_node
```

Pin the training process (samplers inherit the mask):

```bash
numactl --cpunodebind=0 --membind=0 python train.py
```

- `--membind` places the CSR and feature `mmap` pages on the local node. If the
  feature file is larger than one node's RAM, prefer `--interleave=all` for the
  mapping-heavy process instead — remote-hit latency beats reclaim thrash.
- `NeighborLoader(num_workers=N)` sizes the Rust sampler pool. Leave at least
  one core for the feature reads free of samplers.
- Lock pages for RDMA (`ulimit -l unlimited`) before process start; GPU and NIC
  should share a PCIe root complex for GPUDirect paths (check
  `nvidia-smi topo -m`).

## io_uring polling

Reads from NVMe go through io_uring, submitted by the thread that reads. A
kernel thread can poll for submissions instead (SQPOLL, with IOPOLL on files
opened O_DIRECT):

```bash
AETHERGRAPH_SQPOLL=1        # a poller for every ring
AETHERGRAPH_SQPOLL_CPU=12   # the same, pinned to this CPU
```

Leave it off unless a measurement on your own host says otherwise. On a 4-core
VM reading 4 KiB rows from a virtio disk:

- Batches back to back: 1.9 to 16 times lower median latency without the poller.
- Batches 5 ms apart: 5.9-7.8 ms of CPU per batch with it, a full core, against
  0.1-2.2 ms without. Median latency ranged from 1.4 ms lower with it to 0.8 ms
  higher.

Real NVMe, and IOPOLL, which virtio does not support, were not measured. Each
ring gets its own poller, up to four per open store, and one spins for up to a
second after its last batch, so pin them to a core on the NVMe's socket that
nothing else uses. `AETHERGRAPH_SQPOLL=0` turns polling off whatever the other
variable says.

Recent kernels count a ring's queues against the locked-memory limit
(`ulimit -l`), as they do registered buffers. Under a low limit rings get
shallower and buffers stay unregistered, with a warning each; raise the limit if
you see one.

## Wheel variants

Baseline wheels are portable `x86-64` (SSE2), built by CI's `wheel x86-64` job
as the `aethergraph-wheel-x86-64` artifact. The `wheel x86-64-v3` job builds an
`x86-64-v3` wheel (AVX2/FMA/BMI2, `aethergraph-wheel-x86-64-v3` artifact) — use
it on any host from roughly 2015 onward:

```bash
pip install aethergraph --no-index --find-links <artifact-dir>
```

Half-precision decode dispatches at runtime in either wheel — AVX-512 then F16C
for f16, AVX2 for bf16 — so a v3 wheel is not required to get the vector path.
What v3 adds is compile-time vectorization of every other loop. Building from
source with `RUSTFLAGS="-C target-cpu=native" maturin develop --release` is the
ceiling.

A separate free-threaded `cp314t` wheel is built without abi3, since the
free-threaded ABI is not part of the stable ABI. The extension declares
`gil_used = false`, so importing it on a no-GIL build does not re-enable the
GIL: every class is `Send` and guards its state with Rust locks. On such a build
`num_workers` scales with threads rather than processes, so workers share
in-memory arrays directly, with no mapping or sealed copy needed.

## Huge pages

In-memory CSR arrays and the offsets of a mapped graph request `MADV_HUGEPAGE`
themselves; make sure transparent huge pages are at least `madvise`:

```bash
cat /sys/kernel/mm/transparent_hugepage/enabled   # want madvise or always
```

At `never` the request is silently ignored and random offset lookups stay
dTLB-bound. A mapped graph's edges are not advised: on a hugepage-advised file
mapping every page fault reads 2 MiB, whatever `MADV_RANDOM` says.

## Feature memory across workers

Workers that each read the feature matrix into their own arrays pay for it once
per process, usually the largest avoidable line in a trainer's memory budget.
`FeatureStore.load` already avoids that: it maps the file, so every process on
the host reads the same page-cache pages. So do the loaders, for a feature file
of at most half the machine's memory (or the container's cgroup v2 limit); a
larger one they read through io_uring, around the cache. Two alternatives, both
Linux, for when page-cache behaviour is not what you want:

**A sealed shared copy.** The parent copies the matrix into a memfd, seals it,
and serves the descriptor; each worker maps the same physical pages read-only.
The kernel cannot drop those pages under memory pressure the way it drops file
pages, and nothing can modify them while workers read. The price is RAM (or
swap) for the whole matrix for as long as it is shared, on top of whatever the
page cache holds of the file.

```python
owner = SharedFeatureStore.publish("features.bin")
owner.serve("/tmp/ag.sock")            # parent
store = SharedFeatureStore.attach("/tmp/ag.sock")   # each worker
```

**Bounded residency.** When the matrix exceeds RAM outright, page it in under an
explicit budget instead of letting the kernel decide what to keep.

```python
store = FeatureStore.load_paged("features.bin", budget_pages=1 << 20,
                                degrees=graph.degrees())
```

This needs userfaultfd available to an unprivileged process:

```bash
sysctl vm.unprivileged_userfaultfd    # want 1, else grant CAP_SYS_PTRACE
```

It raises rather than degrading silently, so a deployment that expects paging
finds out at open time; `FeatureStore.load` is the fallback.

The pager lives in the process that opened the store. Open it after forking — in
each DataLoader worker, not before `fork` — since a forked copy's gathers raise.
