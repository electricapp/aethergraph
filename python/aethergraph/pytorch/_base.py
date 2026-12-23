"""The epoch driver and input parsers both neighbor loaders share.

An epoch runs in three overlapping stages: Rust threads sample, one collate
thread turns finished samples into PyG batches (feature gather included), and
the consumer trains.
"""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeVar

import numpy as np
import numpy.typing as npt

try:
    import torch
    from torch.utils.data import IterableDataset, get_worker_info
except ImportError as e:
    raise ImportError(
        "PyTorch integration requires torch>=2.0. Install with: pip install aethergraph[torch]"
    ) from e

from aethergraph.pytorch.device_pipeline import DeviceTransferPipeline
from aethergraph.tracing import get_tracer

IdArray = npt.NDArray[np.int64]


class Backend(Protocol):
    """The part of a Rust prefetch pipeline the epoch driver runs itself."""

    def shutdown(self) -> None: ...


_BatchT = TypeVar("_BatchT")
_BackendT = TypeVar("_BackendT", bound=Backend)


def normalize_input_nodes(
    input_nodes: torch.Tensor | npt.NDArray[Any] | list[int],
    *,
    num_nodes: int,
    what: str = "input_nodes",
) -> IdArray:
    """Parse ``input_nodes`` into a contiguous 1D int64 array of valid IDs.

    The single choke point for seed-node input: every ID of the result is in
    ``[0, num_nodes)``, so callers use it without further checks. A boolean
    tensor or array is a PyG-style mask and becomes the indices of its
    ``True`` entries.

    Raises:
        ValueError: The input is not 1D after mask conversion, has a
            non-integer dtype, or holds IDs outside ``[0, num_nodes)``.
    """
    a = np.asarray(input_nodes.cpu() if isinstance(input_nodes, torch.Tensor) else input_nodes)
    if a.dtype == np.bool_:
        arr: IdArray = np.nonzero(a)[0].astype(np.int64)
    elif a.size == 0 or np.issubdtype(a.dtype, np.integer):
        arr = a.astype(np.int64, copy=False)
    else:
        raise ValueError(f"{what} must be integer or bool IDs, got dtype {a.dtype}")
    if arr.ndim != 1:
        raise ValueError(f"{what} must be a 1D array-like, got shape {arr.shape}")
    if arr.size > 0:
        lo = int(arr.min())
        hi = int(arr.max())
        if lo < 0:
            raise ValueError(f"{what} must contain non-negative node IDs (min {lo})")
        if hi >= num_nodes:
            raise ValueError(
                f"{what} contains out-of-range node IDs (max {hi} >= num_nodes={num_nodes})"
            )
    return np.ascontiguousarray(arr)


def parse_features(features: npt.NDArray[Any], num_nodes: int) -> torch.Tensor:
    """Parse a feature matrix into a torch view of ``[num_nodes, dim]`` float32.

    Zero-copy for contiguous input; the per-batch gather never converts dtype
    or layout.

    Raises:
        ValueError: The array is not 2D or not ``float32``, or its row count
            does not match the graph.
    """
    arr = np.asarray(features)
    if arr.dtype != np.float32:
        raise ValueError(
            f"features must be float32 (got {arr.dtype}); cast explicitly before passing"
        )
    arr = np.ascontiguousarray(arr)
    if arr.ndim != 2:
        raise ValueError(f"features must be 2D, got shape {arr.shape}")
    if arr.shape[0] != num_nodes:
        raise ValueError(
            f"features.shape[0]={arr.shape[0]} does not match graph num_nodes={num_nodes}"
        )
    return torch.from_numpy(arr)


def parse_input_time(
    input_time: torch.Tensor | npt.NDArray[Any] | Sequence[float], *, num_seeds: int
) -> npt.NDArray[np.float64]:
    """Parse per-seed time bounds into float64, one per input node.

    Raises:
        ValueError: There is not one time per input node, or one is NaN.
    """
    times = np.asarray(
        input_time.cpu() if isinstance(input_time, torch.Tensor) else input_time, dtype=np.float64
    )
    if times.shape != (num_seeds,):
        raise ValueError(
            f"input_time must hold one time per input node ({num_seeds}), got shape {times.shape}"
        )
    if np.isnan(times).any():
        raise ValueError("input_time must not contain NaN")
    return times


def _random_coprime_stride(modulus: int, rng: np.random.Generator) -> int:
    """Pick a random stride in ``[1, modulus)`` coprime with ``modulus``.

    ``(offset + pos * stride) % modulus`` then visits every index of
    ``[0, modulus)`` exactly once.
    """
    if modulus <= 1:
        return 1
    while True:
        stride = int(rng.integers(1, modulus))
        if math.gcd(stride, modulus) == 1:
            return stride


@dataclass(frozen=True)
class SeedBatch:
    """One batch of seeds and where they sit in ``input_nodes``.

    ``input_id`` is PyG's: each seed's position in the loader's
    ``input_nodes`` (the node IDs themselves when iterating all nodes).
    """

    seeds: IdArray
    input_id: IdArray


def make_batch_getter(
    input_nodes: IdArray | None,
    num_nodes: int,
    batch_size: int,
    shuffle: bool,
    rng: np.random.Generator,
) -> Callable[[int], SeedBatch]:
    """Build the per-epoch ``batch_idx -> SeedBatch`` function.

    With explicit ``input_nodes``, batches slice a (shuffled) permutation of
    their positions. With all nodes and ``shuffle``, a coprime-stride
    permutation needs O(1) memory where a shuffle array would take 8 bytes per
    node. Otherwise batches are plain ranges.
    """
    if input_nodes is not None:
        nodes = input_nodes
        order = rng.permutation(num_nodes) if shuffle else None

        def get_batch_sliced(batch_idx: int) -> SeedBatch:
            start = batch_idx * batch_size
            end = min(start + batch_size, num_nodes)
            if order is None:
                return SeedBatch(nodes[start:end], np.arange(start, end, dtype=np.int64))
            positions = order[start:end]
            return SeedBatch(nodes[positions], positions)

        return get_batch_sliced

    if shuffle and num_nodes > 0:
        offset = int(rng.integers(0, num_nodes))
        stride = _random_coprime_stride(num_nodes, rng)

        def get_batch_strided(batch_idx: int) -> SeedBatch:
            start = batch_idx * batch_size
            end = min(start + batch_size, num_nodes)
            # uint64 holds pos * stride + offset < 2**64: node counts fit u32.
            pos = np.arange(start, end, dtype=np.uint64)
            pos *= stride
            pos += offset
            pos %= num_nodes
            idx = pos.view(np.int64)
            return SeedBatch(idx, idx)

        return get_batch_strided

    def get_batch_range(batch_idx: int) -> SeedBatch:
        start = batch_idx * batch_size
        end = min(start + batch_size, num_nodes)
        idx = np.arange(start, end, dtype=np.int64)
        return SeedBatch(idx, idx)

    return get_batch_range


def _pinned_block(specs: Sequence[tuple[tuple[int, ...], torch.dtype]]) -> list[torch.Tensor]:
    """Carve one pinned host allocation into empty tensors of ``specs``.

    One page-locked allocation per batch, and every view still copies to the
    device asynchronously. Regions are 8-byte aligned.
    """
    offsets: list[int] = []
    total = 0
    for shape, dtype in specs:
        total = (total + 7) & ~7
        offsets.append(total)
        total += math.prod(shape) * dtype.itemsize
    block = torch.empty(max(total, 1), dtype=torch.uint8, pin_memory=True)
    return [
        block[offset : offset + math.prod(shape) * dtype.itemsize].view(dtype).view(shape)
        for offset, (shape, dtype) in zip(offsets, specs, strict=True)
    ]


def host_tensors(
    ints: Sequence[IdArray],
    float_shapes: Sequence[tuple[int, int]],
    *,
    pin: bool,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Host tensors for one batch: ``ints`` as they are, plus empty float32
    buffers of ``float_shapes`` to gather into.

    Pinned, both sets are views of one block; otherwise ``ints`` are wrapped
    without a copy.
    """
    if not pin:
        return (
            [torch.from_numpy(a) for a in ints],
            [torch.empty(shape, dtype=torch.float32) for shape in float_shapes],
        )
    views = _pinned_block(
        [(a.shape, torch.int64) for a in ints] + [(shape, torch.float32) for shape in float_shapes]
    )
    for view, arr in zip(views, ints, strict=False):
        view.copy_(torch.from_numpy(arr))
    return views[: len(ints)], views[len(ints) :]


@dataclass
class LoaderMetrics:
    """Pipeline metrics for one epoch of a neighbor loader.

    Attributes:
        batches_processed: Batches yielded.
        total_time_ms: Wall-clock time of the epoch in milliseconds.
        avg_batch_time_ms: Average time per batch in milliseconds.
        prefetch_hit_rate: Fraction of batches finished (sampled, features
            gathered) before the consumer asked for them. A low rate means
            the pipeline is slower than training.
        prefetch_hits: Batches that were ready when asked for.
        prefetch_misses: Batches the consumer waited for.

    Example:
        >>> for batch in loader:
        ...     train_step(batch)
        >>> print(f"Hit rate: {loader.metrics.prefetch_hit_rate:.1%}")
    """

    batches_processed: int = 0
    total_time_ms: float = 0.0
    avg_batch_time_ms: float = 0.0
    prefetch_hit_rate: float = 0.0
    prefetch_hits: int = 0
    prefetch_misses: int = 0

    def to_dict(self) -> dict[str, float | int]:
        """Metrics as a dictionary for JSON or logging."""
        return {
            "batches_processed": self.batches_processed,
            "total_time_ms": self.total_time_ms,
            "avg_batch_time_ms": self.avg_batch_time_ms,
            "prefetch_hit_rate": self.prefetch_hit_rate,
            "prefetch_hits": self.prefetch_hits,
            "prefetch_misses": self.prefetch_misses,
        }


@dataclass(frozen=True)
class EpochPlan:
    """What this process yields this epoch: which batches, their seeds, and
    the neighbor-sampling seed (None samples from OS entropy)."""

    batch_indices: range
    get_batch: Callable[[int], SeedBatch]
    sampling_seed: int | None


class PrefetchLoader(IterableDataset[_BatchT], ABC, Generic[_BatchT, _BackendT]):
    """Epoch driver over a Rust prefetch pipeline.

    Subclasses open a backend per epoch and convert what it returns; this
    class owns seeds, shuffling, the in-flight window, the collate thread,
    device transfer, metrics and tracing.

    ``num_workers`` sampler threads each hold one batch while
    ``prefetch_factor`` more wait finished, so adding workers always adds
    batches being sampled.

    Inside a torch ``DataLoader`` worker process the epoch is divided: worker
    ``i`` of ``n`` yields batches ``i, i + n, ...``, which the DataLoader
    interleaves back into order. Epochs then also depend on torch's base seed,
    so ``torch.manual_seed`` makes such a run reproducible.
    """

    batch_size: int
    shuffle: bool
    prefetch_factor: int
    transform: Callable[[_BatchT], _BatchT] | None

    def __init__(
        self,
        *,
        input_nodes: IdArray | None,
        num_nodes: int,
        batch_size: int,
        shuffle: bool,
        num_workers: int,
        prefetch_factor: int,
        pin_memory: bool,
        device: torch.device | None,
        transfer_depth: int,
        transform: Callable[[_BatchT], _BatchT] | None,
        seed: int | None,
        generator: np.random.Generator | None = None,
    ) -> None:
        super().__init__()
        for name, value, least in (
            ("batch_size", batch_size, 1),
            ("num_workers", num_workers, 0),
            ("prefetch_factor", prefetch_factor, 1),
            ("transfer_depth", transfer_depth, 1),
        ):
            if value < least:
                raise ValueError(f"{name} must be >= {least}, got {value}")
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.prefetch_factor = prefetch_factor
        self.pin_memory = pin_memory
        self.transform = transform
        self._sampler_threads = max(1, num_workers)
        self._window = prefetch_factor + self._sampler_threads - 1
        self._input_nodes = input_nodes
        self._num_input_nodes = num_nodes if input_nodes is None else len(input_nodes)

        # Device availability is fixed for the process, so this is decided
        # once. Async transfer to a CUDA device needs pinned host memory.
        to_cuda = device is not None and device.type == "cuda"
        self._pin = (pin_memory or to_cuda) and torch.cuda.is_available()
        self._device = device
        self._transfer_depth = transfer_depth

        # Each epoch spawns children of these, so epochs differ, a loader with
        # the same seed replays them, and concurrent iterators share no state.
        self._rng = generator if generator is not None else np.random.default_rng(seed)
        self._sampling_seeds = np.random.SeedSequence(seed) if seed is not None else None
        self._metrics = LoaderMetrics()

    @abstractmethod
    def _open_backend(self, sampling_seed: int | None) -> _BackendT:
        """Start the Rust pipeline for one epoch."""

    @abstractmethod
    def _submit(self, backend: _BackendT, batch_idx: int, batch: SeedBatch) -> None:
        """Queue a batch of seeds for sampling."""

    @abstractmethod
    def _receive(self, backend: _BackendT) -> Callable[[IdArray], _BatchT] | None:
        """Wait for the next sampled batch, in submission order.

        Returns the step that builds the PyG batch from its ``input_id``, or
        None when the backend has shut down.
        """

    @abstractmethod
    def _span(self) -> tuple[str, dict[str, str | int]]:
        """Tracing span name and attributes for an epoch."""

    @property
    def metrics(self) -> LoaderMetrics:
        """Metrics of the most recent epoch."""
        return self._metrics

    def __len__(self) -> int:
        """Batches per epoch, over all DataLoader workers."""
        return (self._num_input_nodes + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[_BatchT]:
        """Yield the epoch's batches, moved to ``device`` when one was given."""
        batches = self._batches()
        if self._device is None:
            return batches
        return iter(DeviceTransferPipeline(batches, self._device, depth=self._transfer_depth))

    def _plan_epoch(self) -> EpochPlan:
        rng = self._rng.spawn(1)[0]
        seeds = self._sampling_seeds.spawn(1)[0] if self._sampling_seeds is not None else None
        batch_indices = range(len(self))
        worker = get_worker_info()
        if worker is not None:
            # Workers hold identical copies of this loader, so each draws the
            # same order. The base seed is new every epoch, which the copies
            # cannot otherwise know.
            base_seed = worker.seed - worker.id
            rng = np.random.default_rng([int(rng.integers(1 << 63)), base_seed])
            if seeds is not None:
                seeds = np.random.SeedSequence(
                    [*seeds.generate_state(4).tolist(), base_seed, worker.id]
                )
            batch_indices = batch_indices[worker.id :: worker.num_workers]
            # Pinning would initialize CUDA in the worker; the DataLoader pins.
            self._pin = False
        return EpochPlan(
            batch_indices,
            make_batch_getter(
                self._input_nodes, self._num_input_nodes, self.batch_size, self.shuffle, rng
            ),
            int(seeds.generate_state(1, dtype=np.uint64)[0]) if seeds is not None else None,
        )

    def _batches(self) -> Iterator[_BatchT]:
        """Run one epoch, yielding host batches.

        One thread collates in the order the backend delivers, at most
        ``prefetch_factor`` batches ahead of the consumer. Metrics and the
        tracing span are finalized on every exit, an early ``break`` included.
        """
        plan = self._plan_epoch()
        backend = self._open_backend(plan.sampling_seed)
        num_batches = len(plan.batch_indices)
        # Of the batches in the pipeline, oldest first: they come back in order.
        input_ids: deque[IdArray] = deque()
        ready: deque[Future[_BatchT]] = deque()
        submitted = delivered = hits = 0
        epoch_start = time.perf_counter()

        def submit_next() -> None:
            nonlocal submitted
            batch_idx = plan.batch_indices[submitted]
            batch = plan.get_batch(batch_idx)
            input_ids.append(batch.input_id)
            self._submit(backend, batch_idx, batch)
            submitted += 1

        def collate_next() -> _BatchT:
            build = self._receive(backend)
            if build is None:
                raise RuntimeError(
                    f"{type(self).__name__} backend stopped early, "
                    f"with {len(input_ids)} batches outstanding"
                )
            return build(input_ids.popleft())

        tracer = get_tracer()
        span_name, attributes = self._span()
        span = tracer.start_span(span_name) if tracer else None
        if span:
            span.set_attributes(
                {
                    "num_batches": num_batches,
                    "batch_size": self.batch_size,
                    "prefetch_factor": self.prefetch_factor,
                    **attributes,
                }
            )

        collator = ThreadPoolExecutor(1, thread_name_prefix="aethergraph-collate")
        try:
            for _ in range(min(self._window, num_batches)):
                submit_next()
            for _ in range(min(self.prefetch_factor, num_batches)):
                ready.append(collator.submit(collate_next))

            while ready:
                hits += ready[0].done()
                data = ready.popleft().result()
                delivered += 1
                if submitted < num_batches:
                    submit_next()
                if delivered + len(ready) < num_batches:
                    ready.append(collator.submit(collate_next))
                if self.transform is not None:
                    data = self.transform(data)
                yield data
        finally:
            # Shutdown wakes a collate step blocked on the backend.
            backend.shutdown()
            collator.shutdown(wait=True, cancel_futures=True)
            total_time_ms = (time.perf_counter() - epoch_start) * 1000
            self._metrics = LoaderMetrics(
                batches_processed=delivered,
                total_time_ms=total_time_ms,
                avg_batch_time_ms=total_time_ms / delivered if delivered else 0.0,
                prefetch_hit_rate=hits / delivered if delivered else 0.0,
                prefetch_hits=hits,
                prefetch_misses=delivered - hits,
            )
            if span:
                span.set_attributes(
                    {
                        "batches_processed": delivered,
                        "total_time_ms": total_time_ms,
                        "prefetch_hit_rate": self._metrics.prefetch_hit_rate,
                    }
                )
                span.end()
