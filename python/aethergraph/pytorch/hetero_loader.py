"""PyTorch data loader for heterogeneous GNN training.

This module provides HeteroNeighborLoader, a drop-in replacement for PyTorch
Geometric's NeighborLoader with HeteroData that uses AetherGraph's Rust
sampling backend.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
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
)

try:
    import torch
    from torch_geometric.data import HeteroData
except ImportError as e:
    raise ImportError(
        "HeteroNeighborLoader requires torch-geometric>=2.4. "
        "Install with: pip install aethergraph[pytorch-geometric]"
    ) from e

from aethergraph._core import HeteroNeighborLoader as RustHeteroLoader
from aethergraph._core import HeteroNeighborSampler as RustHeteroSampler
from aethergraph._core import HeteroSampledSubgraph as RustHeteroSubgraph
from aethergraph._core import HeteroSamplingConfig as RustHeteroSamplingConfig

if TYPE_CHECKING:
    from aethergraph.hetero_graph import HeteroGraph

__all__ = ["HeteroLoaderMetrics", "HeteroNeighborLoader"]

EdgeType = tuple[str, str, str]

HeteroLoaderMetrics = LoaderMetrics


class HeteroNeighborLoader(PrefetchLoader[HeteroData, RustHeteroLoader]):
    """Heterogeneous neighbor sampling for GNN training.

    Drop-in replacement for PyG's NeighborLoader with HeteroData.
    Uses AetherGraph's Rust sampling backend for multi-relational graphs.

    Sampling and feature gathering run ahead of the training loop on
    background threads; see :class:`~aethergraph.pytorch._base.PrefetchLoader`
    for the pipeline and for use inside a torch ``DataLoader``.

    Attributes:
        graph: The heterogeneous graph to sample from.
        num_neighbors: Per-edge-type neighbor counts per hop.
        replace: Whether neighbors are drawn with replacement.
        batch_size: Number of seed nodes per batch.
        shuffle: Whether to shuffle nodes between epochs.
        prefetch_factor: Finished batches to keep ahead of the consumer.
        transform: Optional transform to apply to each batch.

    Sampling matches PyG: a node of type ``T`` is expanded along the edge
    types that point into ``T``, and each ``edge_index`` keeps its stored
    direction with the expanded node as destination, so messages flow
    toward the seeds. Seed types need incoming relations — add reverse
    edge types as PyG's ``ToUndirected`` does.

    Batches are PyG ``HeteroData`` objects with:
        - data[node_type].n_id: Global node IDs, seeds first for the seed type
        - data[node_type].num_nodes: Number of nodes of this type
        - data[node_type].x: Node features (if available)
        - data[node_type].num_sampled_nodes: Seeds, then nodes each hop added
        - data[src, rel, dst].edge_index: Edge connectivity, local IDs
        - data[src, rel, dst].e_id: Position of each edge among the edge
          type's edges grouped by destination. Input-order edge data reads as
          ``edge_attr[order[e_id]]`` with
          ``order = np.argsort(dst, kind="stable")``
        - data[src, rel, dst].num_sampled_edges: Edges each hop sampled
        - data[seed_type].batch_size: Number of seeds, duplicates included
        - data[seed_type].input_id: Each seed's position in the loader's
          ``input_nodes`` (PyG convention)
        - data[seed_type].seed_index: Each seed's local index into ``n_id``

    Example:
        >>> loader = HeteroNeighborLoader(
        ...     hetero_graph,  # (user, votes, post) plus (post, rev_votes, user)
        ...     num_neighbors={
        ...         ("post", "rev_votes", "user"): [15, 10],
        ...         ("user", "votes", "post"): [10, 5],
        ...     },
        ...     input_nodes=("user", train_user_ids),
        ...     batch_size=128,
        ... )
        >>> for batch in loader:
        ...     user_x = batch["user"].x
        ...     ei = batch["post", "rev_votes", "user"].edge_index
    """

    graph: HeteroGraph
    num_neighbors: dict[EdgeType, list[int]]
    replace: bool

    def __init__(
        self,
        data: HeteroGraph,
        num_neighbors: dict[EdgeType, list[int]],
        input_nodes: tuple[str, torch.Tensor | npt.NDArray[Any] | list[int] | None] | None = None,
        batch_size: int = 128,
        shuffle: bool = True,
        replace: bool = False,
        num_workers: int = 0,
        pin_memory: bool = False,
        device: str | None = None,
        transfer_depth: int = 2,
        prefetch_factor: int = 2,
        seed: int | None = None,
        max_degree: int | None = None,
        transform: Callable[[HeteroData], HeteroData] | None = None,
        features: dict[str, npt.NDArray[np.float32]] | None = None,
    ) -> None:
        """Initialize the heterogeneous neighbor loader.

        Args:
            data: HeteroGraph to sample from.
            num_neighbors: Dict mapping (src_type, rel, dst_type) to per-hop
                counts of ``src_type`` nodes to draw into each expanded
                ``dst_type`` node, as in PyG: a node is expanded along the
                edge types that point into its type. Example:
                {("post", "rev_votes", "user"): [15, 10]}
            input_nodes: Tuple of (node_type, node_ids) specifying which nodes
                to iterate over as seeds. Required. node_ids can be a Tensor,
                numpy array, or list; a boolean tensor/array is treated as a
                PyG-style mask and converted to the indices of its ``True``
                entries. If node_ids is None, all nodes of that type are used.
            batch_size: Number of seed nodes per batch.
            shuffle: Whether to shuffle seed nodes between epochs.
            replace: Whether to sample neighbors with replacement.
            num_workers: Rust sampler threads feeding the pipeline. 0 and 1
                both mean one; more scale throughput when sampling is the
                bottleneck.
            pin_memory: If True, tensors are allocated in pinned memory for
                faster async GPU transfers.
            device: Optional CUDA device (e.g. ``"cuda"``). When set, each
                batch is moved to it on a dedicated copy stream, double-
                buffered so batch N+1's transfer overlaps batch N's
                training; implies pinning. A no-op passthrough without CUDA.
            transfer_depth: Batches kept in flight on the copy stream when
                ``device`` is set (default 2 = double buffering).
            prefetch_factor: Finished batches (features included) kept ahead
                of the consumer, on top of the one each sampler thread is
                working on.
            seed: Random seed for shuffling and neighbor selection. Each epoch
                draws fresh streams from it, so neighborhoods are resampled
                every epoch while the run replays exactly.
            max_degree: Accepted for parity with ``NeighborLoader``; every
                heterogeneous draw is uniform over the whole in-neighborhood,
                so no cap applies.
            transform: Optional callable to apply to each batch after sampling.
                Runs on the consumer's thread.
            features: Per-node-type in-memory ``float32`` features. Rows are
                gathered on a background thread, so do not write to the arrays
                while iterating.

        Raises:
            ValueError: A count is out of range, ``input_nodes`` is missing or
                malformed, the hop lists are empty or differ in length, or no
                sampled edge type points at the seed type.
            SamplingError: ``num_neighbors`` names an edge type the graph
                does not have.
        """
        if input_nodes is None:
            raise ValueError(
                "input_nodes is required for HeteroNeighborLoader. "
                "Pass a (node_type, node_ids) tuple."
            )
        try:
            seed_type, node_ids = input_nodes
        except (TypeError, ValueError) as e:
            raise ValueError(
                "input_nodes must be a (node_type, node_ids) tuple, "
                f"got {type(input_nodes).__name__}"
            ) from e

        num_nodes = data.num_nodes(seed_type)
        super().__init__(
            input_nodes=(
                normalize_input_nodes(
                    node_ids,
                    num_nodes=num_nodes,
                    what=f"input_nodes for node type '{seed_type}'",
                )
                if node_ids is not None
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
        )

        self.graph = data
        self.num_neighbors = num_neighbors
        self.replace = replace
        self._max_degree = max_degree
        self._seed_type = seed_type
        # Rejects malformed hop lists and edge types the graph lacks.
        RustHeteroSampler(data.csr, self._rust_config(None))
        if not any(dst == seed_type and hops[0] for (_, _, dst), hops in num_neighbors.items()):
            into = [et for et in data.edge_types if et[2] == seed_type]
            raise ValueError(
                f"no edge type in num_neighbors points at the seed type '{seed_type}', so seeds "
                "would have no neighbors. "
                + (
                    f"Give one of these a non-zero first hop: {into}"
                    if into
                    else "The graph has none either; add reverse edges, as PyG's ToUndirected does"
                )
            )

        self._feat_torch = {
            nt: parse_features(rows, data.num_nodes(nt)) for nt, rows in (features or {}).items()
        }
        # Fixed for the graph, so batches never ask Rust for the name lists.
        self._node_types = data.node_types
        self._edge_types = data.edge_types

    def _rust_config(self, sampling_seed: int | None) -> RustHeteroSamplingConfig:
        return RustHeteroSamplingConfig(
            num_neighbors=self.num_neighbors,
            replace=self.replace,
            seed=sampling_seed,
            max_degree=self._max_degree,
        )

    def _open_backend(self, sampling_seed: int | None) -> RustHeteroLoader:
        return RustHeteroLoader(
            self.graph.csr,
            self._rust_config(sampling_seed),
            self._seed_type,
            prefetch_depth=self._window,
            sampler_threads=self._sampler_threads,
        )

    def _submit(self, backend: RustHeteroLoader, batch_idx: int, batch: SeedBatch) -> None:
        backend.submit(batch_idx, batch.seeds)

    def _receive(self, backend: RustHeteroLoader) -> Callable[[IdArray], HeteroData] | None:
        subgraph = backend.next()
        return partial(self._to_data, subgraph) if subgraph is not None else None

    def _to_data(self, subgraph: RustHeteroSubgraph, input_id: IdArray) -> HeteroData:
        """Build the PyG batch, gathering each type's rows from memory."""
        node_ids = [subgraph.nodes(nt) for nt in self._node_types]
        rows = dict(zip(self._node_types, map(len, node_ids), strict=True))
        ints, buffers = host_tensors(
            [
                *node_ids,
                *(
                    ids
                    for et in self._edge_types
                    for ids in (subgraph.edge_index_local(*et), subgraph.edge_ids(*et))
                ),
                subgraph.seed_indices,
                input_id,
            ],
            [(rows[nt], feat.shape[1]) for nt, feat in self._feat_torch.items()],
            pin=self._pin,
        )
        x_out = dict(zip(self._feat_torch, buffers, strict=True))
        tensors = iter(ints)

        data = HeteroData()
        for nt in self._node_types:
            n_id = next(tensors)
            store = data[nt]
            store.n_id = n_id
            store.num_nodes = n_id.shape[0]
            store.num_sampled_nodes = subgraph.num_sampled_nodes_per_hop(nt)
            if nt in x_out:
                store.x = torch.index_select(self._feat_torch[nt], 0, n_id, out=x_out[nt])

        for src, rel, dst in self._edge_types:
            edges = data[src, rel, dst]
            edges.edge_index = next(tensors)
            edges.e_id = next(tensors)
            edges.num_sampled_edges = subgraph.num_sampled_edges_per_hop(src, rel, dst)

        seed_index = next(tensors)
        seed_store = data[self._seed_type]
        # Counts every input seed, duplicates included.
        seed_store.batch_size = seed_index.shape[0]
        seed_store.seed_index = seed_index
        seed_store.input_id = next(tensors)
        return data

    def _span(self) -> tuple[str, dict[str, str | int]]:
        return "hetero_epoch", {"seed_type": self._seed_type}

    def __repr__(self) -> str:
        return (
            f"HeteroNeighborLoader(seed_type='{self._seed_type}', "
            f"num_input_nodes={self._num_input_nodes}, "
            f"num_neighbors=<{len(self.num_neighbors)} edge types>, "
            f"batch_size={self.batch_size})"
        )
