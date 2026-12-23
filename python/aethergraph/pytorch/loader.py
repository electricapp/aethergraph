"""PyTorch data loader for GNN training.

This module provides NeighborLoader, a drop-in replacement for PyTorch
Geometric's NeighborLoader that uses AetherGraph's Rust sampling backend.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from aethergraph.pytorch._base import (
    IdArray,
    LoaderMetrics,
    PrefetchLoader,
    SeedBatch,
    host_tensors,
    normalize_input_nodes,
    parse_features,
    parse_input_time,
)

try:
    import torch
    from torch_geometric.data import Data
except ImportError as e:
    raise ImportError(
        "NeighborLoader requires torch-geometric>=2.4. "
        "Install with: pip install aethergraph[pytorch-geometric]"
    ) from e

from aethergraph._core import NeighborLoader as RustNeighborLoader
from aethergraph._core import NeighborSampler as RustNeighborSampler
from aethergraph._core import SampledSubgraph as RustSampledSubgraph
from aethergraph._types import SubgraphType, TemporalStrategy
from aethergraph.dynamic_graph import DynamicGraph
from aethergraph.pytorch._rdma import max_batch_nodes, parse_feature_source
from aethergraph.sampler import SamplingConfig

if TYPE_CHECKING:
    from aethergraph._core import RdmaFeatures
    from aethergraph.graph import Graph

__all__ = ["LoaderMetrics", "NeighborLoader"]


class NeighborLoader(PrefetchLoader[Data, RustNeighborLoader]):
    """Sample k-hop neighborhoods from a graph for GNN training.

    Drop-in replacement for PyTorch Geometric's NeighborLoader that uses
    AetherGraph's high-performance Rust sampling backend with prefetching.

    Supports weighted sampling, temporal sampling (uniform/last), disjoint
    subgraphs, and custom sampler injection. For heterogeneous graphs, use
    :class:`HeteroNeighborLoader`. See the README for a complete comparison:
    https://github.com/electricapp/aethergraph#differences-from-pytorch-geometric

    Sampling and feature gathering run ahead of the training loop on
    background threads; see :class:`~aethergraph.pytorch._base.PrefetchLoader`
    for the pipeline and for use inside a torch ``DataLoader``.

    Attributes:
        graph: The graph to sample from.
        num_neighbors: Number of neighbors to sample at each hop.
        sampling: The :class:`~aethergraph.SamplingConfig` in effect.
        replace: Whether neighbors are drawn with replacement.
        weighted: Whether draws follow edge weights.
        batch_size: Number of seed nodes per batch.
        shuffle: Whether to shuffle nodes between epochs.
        prefetch_factor: Finished batches to keep ahead of the consumer.
        pin_memory: Whether host tensors were asked to be page-locked.
        feature_source: RDMA feature server address, if any.
        gpu_id: CUDA device ordinal for RDMA features.
        transform: Optional transform to apply to each batch.

    Batches are PyG ``Data`` objects with:
        - x: Node features [num_nodes, feature_dim] if available
        - edge_index: Edge connectivity [2, num_edges], local IDs
        - e_id: Each edge's position in the graph [num_edges]. Input-order
          edge data reads as ``edge_attr[order[e_id]]``, with ``order`` from
          :meth:`Graph.from_edges_with_order`
        - n_id: Global node IDs [num_nodes], seeds first
        - batch_size: Number of seeds, duplicates included
        - input_id: Each seed's position in ``input_nodes``
        - seed_index: Each seed's local index into ``n_id``; duplicate seeds
          share one
        - num_nodes: Total nodes in the subgraph
        - num_sampled_nodes, num_sampled_edges: Counts per hop, as PyG's
          ``trim_to_layer`` takes them; absent for induced and bidirectional
          subgraphs, whose edges belong to no hop
        - batch: (disjoint and temporal only) Each node's seed position
          [num_nodes]
        - seed_time: (with ``input_time``) Each seed's time bound

    Example:
        >>> from aethergraph import Graph
        >>> from aethergraph.pytorch import NeighborLoader
        >>>
        >>> graph = Graph.load("graph.bin")
        >>> loader = NeighborLoader(
        ...     graph,
        ...     num_neighbors=[15, 10],
        ...     batch_size=128,
        ...     shuffle=True,
        ...     feature_path="features.bin",
        ... )
        >>>
        >>> for batch in loader:
        ...     out = model(batch.x, batch.edge_index)
    """

    graph: Graph
    num_neighbors: list[int]
    sampling: SamplingConfig

    def __init__(
        self,
        data: Graph | DynamicGraph,
        num_neighbors: list[int],
        input_nodes: torch.Tensor | npt.NDArray[Any] | list[int] | None = None,
        batch_size: int = 128,
        shuffle: bool = True,
        replace: bool = False,
        weighted: bool = False,
        num_workers: int = 0,
        prefetch_factor: int = 3,
        pin_memory: bool = False,
        device: str | None = None,
        transfer_depth: int = 2,
        transform: Callable[[Data], Data] | None = None,
        feature_source: str | None = None,
        gpu_id: int = 0,
        input_time: torch.Tensor | npt.NDArray[Any] | Sequence[float] | None = None,
        temporal_strategy: TemporalStrategy | None = None,
        disjoint: bool = False,
        seed: int | None = None,
        generator: np.random.Generator | None = None,
        max_degree: int | None = None,
        cumulative: bool = False,
        subgraph_type: SubgraphType = "directional",
        track_edge_ids: bool = True,
        neighbor_sampler: Callable[..., Data] | None = None,
        features: npt.NDArray[Any] | None = None,
        feature_path: str | Path | None = None,
        gid_index: int = 1,
    ) -> None:
        """Initialize the neighbor loader.

        Args:
            data: Graph to sample from. A :class:`DynamicGraph` with commits
                since the last epoch is snapshotted to CSR again (O(V + E)) at
                the start of the next one.
            num_neighbors: Number of neighbors per hop. For example, [15, 10]
                samples 15 neighbors at hop 1 and 10 at hop 2.
            input_nodes: Node IDs to sample from. If None, uses all nodes in
                the graph. Can be a torch.Tensor, numpy array, or list. A
                boolean tensor/array is treated as a PyG-style mask and
                converted to the indices of its ``True`` entries.
            batch_size: Number of seed nodes per batch.
            shuffle: Whether to shuffle nodes between epochs.
            replace: Whether to sample neighbors with replacement.
            weighted: Sample neighbors in proportion to edge weight. The
                graph must carry weights.
            num_workers: Rust sampler threads feeding the pipeline. 0 and 1
                both mean one; more scale throughput when sampling is the
                bottleneck.
            prefetch_factor: Finished batches (features included) kept ahead
                of the consumer, on top of the one each sampler thread is
                working on. Higher values absorb more jitter and hold more
                memory.
            pin_memory: If True, tensors are allocated in pinned (page-locked)
                memory, enabling faster async GPU transfers with non_blocking=True.
            device: Optional CUDA device (e.g. ``"cuda"`` or ``"cuda:1"``).
                When set, each batch is moved to it on a dedicated copy
                stream, double-buffered so batch N+1's transfer overlaps
                batch N's training. Implies pinning the host tensors. A
                non-CUDA device or a machine without CUDA makes this a no-op
                passthrough (batches stay on the host).
            transfer_depth: Batches kept in flight on the copy stream when
                ``device`` is set (default 2 = classic double buffering).
            transform: Optional callable to apply to each batch after sampling.
                Receives a PyG Data object and should return a Data object.
                Runs on the consumer's thread.
            feature_source: RDMA feature server address as "rdma://host:port".
                Features are gathered via GPUDirect RDMA directly into VRAM,
                and batches arrive on ``device`` (default: GPU ``gpu_id``).
                The connection lives as long as the loader. Requires Linux,
                libibverbs, CUDA, and nvidia-peermem.
            gpu_id: CUDA device ordinal for RDMA features (default: 0).
            input_time: Time bound of each input node, one per entry of
                ``input_nodes`` (per node when that is None): a seed only
                draws edges older than its time. Needs ``temporal_strategy``.
                None leaves every seed unbounded.
            temporal_strategy: ``"uniform"`` draws among the edges older than
                a node's time, ``"last"`` takes the most recent of them.
                Every seed then gets its own subgraph, as with ``disjoint``.
                The graph must carry timestamps
                (``Graph.from_edges(timestamps=...)``).
            disjoint: If True, each seed gets an isolated subgraph with no
                node dedup across seeds. Output includes a ``batch`` tensor
                mapping each node to its seed's position in the batch.
            seed: Random seed for shuffling and neighbor selection. Each epoch
                draws fresh streams from it, so neighborhoods are resampled
                every epoch while the run replays exactly, at any
                ``num_workers``. None uses OS entropy.
            generator: Explicit numpy ``Generator`` for seed-node shuffling.
                Takes precedence over ``seed`` for shuffling; neighbor
                selection still uses ``seed``.
            max_degree: Degree above which a node counts as a hub. Uniform
                draws never cap; weighted and uniform-temporal sampling draw
                from ``max_degree`` random positions of a hub's row. None
                never caps.
            cumulative: When False (the default, PyG semantics), each hop
                expands only the previous hop's new nodes. When True, each
                hop re-expands every node seen so far, adding only edges no
                earlier hop emitted.
            subgraph_type: One of ``"directional"``, ``"induced"``,
                ``"bidirectional"``. Controls which edges are kept in the
                output subgraph.
            track_edge_ids: Whether to track original edge IDs (``e_id``).
            neighbor_sampler: Custom sampling callable. If provided, bypasses
                the Rust backend entirely. Signature:
                ``(graph, seeds: np.ndarray) -> Data``.
            features: In-memory node features as a 2D ``float32`` array of
                shape ``[num_nodes, feature_dim]``. Rows are gathered on a
                background thread, so do not write to the array while
                iterating. Mutually exclusive with ``feature_path``.
            feature_path: Path to an AETHFEAT file for lazy feature loading.
                Read from the mapped file, or through io_uring on Linux when
                the file is larger than half of memory.
                Mutually exclusive with ``features``.
            gid_index: Entry of the NIC's GID table to connect from for RDMA
                features. Must be a routable RoCE v2 GID: usually 1 on
                SoftRoCE and 3 on ConnectX (see ``show_gids``).

        Raises:
            ValueError: A count is out of range, the graph lacks the weights
                or timestamps the config asks for, both ``features`` and
                ``feature_path`` are set, ``features`` does not match the
                graph, ``input_time`` does not match the input nodes or comes
                without a ``temporal_strategy``, or ``gid_index`` names no
                routable GID.
        """
        self._dynamic_graph: DynamicGraph | None
        match data:
            case DynamicGraph() as dg:
                self._dynamic_graph = dg
                self._export_graph(dg)
            case _:
                self._dynamic_graph = None
                self.graph = data
        num_nodes = self.graph.num_nodes

        if features is not None and feature_path is not None:
            raise ValueError("pass either `features` or `feature_path`, not both")

        self._rdma = parse_feature_source(feature_source, gpu_id=gpu_id, gid_index=gid_index)
        if self._rdma is not None and device is None:
            device = f"cuda:{gpu_id}"

        super().__init__(
            input_nodes=(
                normalize_input_nodes(input_nodes, num_nodes=num_nodes)
                if input_nodes is not None
                else None
            ),
            num_nodes=num_nodes,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            pin_memory=pin_memory,
            device=torch.device(device) if device is not None else None,
            transfer_depth=transfer_depth,
            transform=transform,
            seed=seed,
            generator=generator,
        )

        self.num_neighbors = num_neighbors
        self.replace = replace
        self.weighted = weighted
        self.feature_source = feature_source
        self.gpu_id = gpu_id
        self.sampling = SamplingConfig(
            num_neighbors=num_neighbors,
            replace=replace,
            seed=seed,
            max_degree=max_degree,
            cumulative=cumulative,
            weighted=weighted,
            subgraph_type=subgraph_type,
            track_edge_ids=track_edge_ids,
            temporal_strategy=temporal_strategy,
            disjoint=disjoint,
        )
        # Rejects a config the graph has no weights or timestamps for.
        RustNeighborSampler(self.graph, self.sampling._to_rust())

        if input_time is not None and (temporal_strategy is None or neighbor_sampler is not None):
            raise ValueError(
                "input_time needs a temporal_strategy, and does not reach a custom neighbor_sampler"
            )
        self._input_time = (
            parse_input_time(input_time, num_seeds=self._num_input_nodes)
            if input_time is not None
            else None
        )
        self._neighbor_sampler = neighbor_sampler
        self._feature_path = Path(feature_path) if feature_path is not None else None
        self._feat_torch = parse_features(features, num_nodes) if features is not None else None
        # Kept between epochs: connecting registers VRAM and compiles a kernel.
        self._connection: RdmaFeatures | None = None

    def _export_graph(self, dynamic: DynamicGraph) -> None:
        # Read before the export, which may already hold later commits: that
        # costs an extra export next time, never a stale graph.
        self._graph_epoch = dynamic.current_epoch
        self.graph = dynamic.snapshot()

    def _batches(self) -> Iterator[Data]:
        dynamic = self._dynamic_graph
        if dynamic is not None and dynamic.current_epoch != self._graph_epoch:
            self._export_graph(dynamic)
        if self._neighbor_sampler is None:
            yield from super()._batches()
            return
        plan = self._plan_epoch()
        for batch_idx in plan.batch_indices:
            data = self._neighbor_sampler(self.graph, plan.get_batch(batch_idx).seeds)
            yield data if self.transform is None else self.transform(data)

    def _open_backend(self, sampling_seed: int | None) -> RustNeighborLoader:
        config = dataclasses.replace(self.sampling, seed=sampling_seed)._to_rust()
        if self._rdma is not None:
            if self._connection is None:
                self._connection = self._rdma.connect(
                    max_batch_nodes(
                        self.batch_size,
                        self.num_neighbors,
                        self.graph.num_nodes,
                        disjoint=config.disjoint,
                    )
                )
            return RustNeighborLoader.with_rdma(
                self.graph, config, self._connection, self._window, self._sampler_threads
            )
        if self._feature_path is not None:
            return RustNeighborLoader.with_features(
                self.graph, config, self._feature_path, self._window, self._sampler_threads
            )
        return RustNeighborLoader(self.graph, config, self._window, self._sampler_threads)

    def _submit(self, backend: RustNeighborLoader, batch_idx: int, batch: SeedBatch) -> None:
        times = self._input_time[batch.input_id] if self._input_time is not None else None
        backend.submit(batch_idx, batch.seeds, times)

    def _receive(self, backend: RustNeighborLoader) -> Callable[[IdArray], Data] | None:
        if self._rdma is not None:
            try:
                on_gpu = backend.next_batch_gpu()
            except RuntimeError:
                # The queue pair may be dead with the gather; connect afresh.
                self._connection = None
                raise
            if on_gpu is None:
                return None
            _, subgraph, capsule = on_gpu
            # torch re-exports from_dlpack without an explicit re-export.
            x = torch.from_dlpack(capsule)  # type: ignore[attr-defined]
            return partial(self._to_data, subgraph, x)
        got = backend.next_batch()
        if got is None:
            return None
        _, subgraph, rows = got
        host_x = torch.from_numpy(rows) if rows is not None else None
        return partial(self._to_data, subgraph, host_x)

    def _to_data(
        self, subgraph: RustSampledSubgraph, x: torch.Tensor | None, input_id: IdArray
    ) -> Data:
        """Build the PyG batch around ``x``, the rows the backend delivered.

        Without any, rows are gathered from the in-memory matrix if there is
        one. ``x`` from RDMA is already in VRAM and stays there.
        """
        arrays = {
            "n_id": subgraph.nodes,
            "edge_index": subgraph.edge_index_local,
            "seed_index": subgraph.seed_indices,
            "input_id": input_id,
        }
        if self.sampling.track_edge_ids:
            arrays["e_id"] = subgraph.edge_ids
        batch = subgraph.batch
        if batch is not None:
            arrays["batch"] = batch

        # Delivered host rows are used where they are unless they need pinning.
        rows = x if x is not None else self._feat_torch
        in_place = x is not None and (x.is_cuda or not self._pin)
        ints, buffers = host_tensors(
            list(arrays.values()),
            [] if rows is None or in_place else [(subgraph.num_nodes, rows.shape[1])],
            pin=self._pin,
        )
        tensors = dict(zip(arrays, ints, strict=True))
        if rows is not None and buffers:
            if x is None:
                x = torch.index_select(rows, 0, tensors["n_id"], out=buffers[0])
            else:
                x = buffers[0].copy_(rows)

        seed_index = tensors["seed_index"]
        data = Data(
            x=x,
            edge_index=tensors["edge_index"],
            e_id=tensors.get("e_id"),
            n_id=tensors["n_id"],
            batch_size=seed_index.shape[0],
            input_id=tensors["input_id"],
            seed_index=seed_index,
            num_nodes=subgraph.num_nodes,
            num_sampled_nodes=subgraph.num_sampled_nodes_per_hop,
            num_sampled_edges=subgraph.num_sampled_edges_per_hop,
        )
        if "batch" in tensors:
            data.batch = tensors["batch"]
        if self._input_time is not None:
            data.seed_time = torch.from_numpy(self._input_time[input_id])
        return data

    def _span(self) -> tuple[str, dict[str, str | int]]:
        name = "epoch" if self._rdma is None else "epoch_rdma"
        return name, {"num_neighbors": str(self.num_neighbors)}

    def __repr__(self) -> str:
        return (
            f"NeighborLoader(num_nodes={self._num_input_nodes}, "
            f"num_neighbors={self.num_neighbors}, batch_size={self.batch_size})"
        )
