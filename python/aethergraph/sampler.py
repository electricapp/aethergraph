"""Sampling configuration and the samplers that take it.

The samplers hold a Rust sampler built from a :class:`SamplingConfig`; the
subgraphs they return are the Rust :class:`SampledSubgraph` itself.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from aethergraph import _core
from aethergraph._core import SampledSubgraph, SamplingError, SamplingTelemetry
from aethergraph._types import SubgraphType, TemporalStrategy
from aethergraph.graph import Graph

__all__ = [
    "NeighborSampler",  # PyG-compatible alias
    "ParallelBatchSampler",
    "SampledSubgraph",
    "Sampler",
    "SamplingConfig",
    "SamplingError",
    "SamplingTelemetry",
]

SeedInput = Sequence[int] | npt.NDArray[np.int64] | npt.NDArray[np.uint32]


@dataclass
class SamplingConfig:
    """Configuration for neighborhood sampling.

    Attributes:
        num_neighbors: Number of neighbors to sample per node at each hop.
            For example, [25, 10] samples 25 neighbors at hop 1 and 10 at hop 2;
            -1 takes every neighbor once.
        replace: Whether to sample with replacement.
        seed: Random seed for reproducibility. None uses random seed.
        max_degree: Degree above which a node counts as a hub. Uniform draws
            never cap. Weighted draws, and uniform-temporal draws from rows
            not stored in time order, consider ``max_degree`` random
            positions of a hub's row. None never caps.
        cumulative: When ``False`` (the default, PyG semantics), each hop
            expands only the nodes the previous hop discovered. When
            ``True``, each hop re-expands every node seen so far, adding only
            edges no earlier hop emitted.
        weighted: Whether to use edge weights for weighted sampling.
        subgraph_type: ``"directional"`` keeps the sampled edges,
            ``"induced"`` every graph edge between sampled nodes, and
            ``"bidirectional"`` the sampled edges plus their reverses, each
            ordered pair once.
        track_edge_ids: Whether to track original edge IDs in sampled subgraph.
        temporal_strategy: ``"uniform"`` or ``"last"`` to enable temporal
            sampling; ``None`` disables it. Requires `Graph.set_timestamps`.
            As in PyG, temporal sampling is always disjoint.
        disjoint: When ``True``, each seed produces its own isolated subgraph
            (no node dedup across seeds). The returned subgraph carries a
            ``batch`` vector mapping each node to its seed index.
        deterministic: Has no effect: a fixed ``seed`` already gives
            bit-identical output across runs and thread counts.
        telemetry: Optional :class:`SamplingTelemetry` collector. When set,
            per-sample metrics are recorded into it; ``None`` disables
            collection.

    Example:
        >>> config = SamplingConfig(num_neighbors=[25, 10], replace=False)
        >>> config = SamplingConfig(num_neighbors=[15, 10, 5], replace=True, seed=42)
        >>> config = SamplingConfig(num_neighbors=[25, 10], max_degree=10000)
        >>> config = SamplingConfig(num_neighbors=[25, 10], cumulative=True)
        >>> config = SamplingConfig(num_neighbors=[25, 10], disjoint=True)
    """

    num_neighbors: list[int]
    replace: bool = False
    seed: int | None = None
    max_degree: int | None = None
    cumulative: bool = False
    weighted: bool = False
    subgraph_type: SubgraphType = "directional"
    track_edge_ids: bool = True
    temporal_strategy: TemporalStrategy | None = None
    disjoint: bool = False
    deterministic: bool = False
    telemetry: SamplingTelemetry | None = None

    def __post_init__(self) -> None:
        """Validate every field through the Rust constructor.

        Raises:
            ValueError: If num_neighbors is empty or has a value below -1,
                max_degree is non-positive, subgraph_type /
                temporal_strategy is not a known value, or temporal_strategy
                is combined with weighted, or ``"last"`` with replace.
        """
        self._to_rust()

    def _to_rust(self) -> _core.SamplingConfig:
        """Convert to Rust SamplingConfig.

        Returns:
            Rust SamplingConfig instance with equivalent settings.
        """
        return _core.SamplingConfig(
            num_neighbors=self.num_neighbors,
            replace=self.replace,
            seed=self.seed,
            max_degree=self.max_degree,
            cumulative=self.cumulative,
            weighted=self.weighted,
            subgraph_type=self.subgraph_type,
            track_edge_ids=self.track_edge_ids,
            temporal_strategy=self.temporal_strategy,
            disjoint=self.disjoint,
            deterministic=self.deterministic,
            telemetry=self.telemetry,
        )


class Sampler:
    """High-level neighborhood sampler for GNN training.

    This sampler implements the neighborhood sampling strategy used in GraphSAGE
    and similar GNN architectures. It wraps the high-performance Rust
    implementation.

    Attributes:
        graph: The graph to sample from.
        config: The sampling configuration passed at construction. This is a
            snapshot kept for inspection only — the Rust sampler holds its own
            copy, so mutating this attribute after construction has no effect
            on sampling. Build a new Sampler to change parameters.

    Example:
        >>> from aethergraph import Graph, Sampler, SamplingConfig
        >>> graph = Graph.load("graph.bin")
        >>> config = SamplingConfig(num_neighbors=[25, 10], replace=False, seed=42)
        >>> sampler = Sampler(graph, config)
        >>> subgraph = sampler.sample([0, 100, 200, 300])
        >>> print(f"Sampled {subgraph.num_nodes} nodes")
        >>> edge_index = subgraph.edge_index
    """

    graph: Graph
    config: SamplingConfig

    def __init__(self, graph: Graph, config: SamplingConfig) -> None:
        """Initialize a neighborhood sampler.

        Args:
            graph: Graph to sample from.
            config: Sampling configuration specifying num_neighbors, replace,
                and seed parameters.

        Example:
            >>> graph = Graph.load("graph.bin")
            >>> sampler = Sampler(graph, SamplingConfig(num_neighbors=[10, 5]))
        """
        self.graph = graph
        self.config = config
        self._inner = _core.NeighborSampler(graph, config._to_rust())

    def sample(
        self,
        seeds: SeedInput,
        input_times: npt.NDArray[np.float64] | None = None,
    ) -> SampledSubgraph:
        """Sample k-hop neighborhoods for a batch of seed nodes.

        Args:
            seeds: Seed node IDs: an integer numpy array, a CPU tensor, or a
                sequence of ints, each below the graph's node count.
            input_times: Per-seed time bounds (`float64`, one per seed) under
                temporal sampling. ``None`` leaves every seed unbounded.

        Returns:
            SampledSubgraph containing the sampled nodes and edges.

        Raises:
            SamplingError: A seed is outside the graph, `input_times` is
                given without a temporal strategy, with the wrong length or a
                NaN, or a visited node's edge weights cannot be sampled from.

        Example:
            >>> sampler = Sampler(graph, SamplingConfig(num_neighbors=[25, 10]))
            >>> subgraph = sampler.sample([0, 1, 2, 3])
            >>> print(f"Sampled {subgraph.num_nodes} nodes from 4 seeds")
        """
        return self._inner.sample(seeds, input_times=input_times)

    def __repr__(self) -> str:
        """Return string representation of the sampler."""
        return f"Sampler(num_neighbors={self.config.num_neighbors}, replace={self.config.replace})"


# PyG-compatible alias
NeighborSampler = Sampler


class ParallelBatchSampler:
    """Parallel batch sampler for high-throughput GNN training.

    This sampler uses Rayon (Rust's parallel iterator library) to sample
    multiple subgraphs in parallel, maximizing CPU utilization during data
    loading.

    Attributes:
        graph: The graph to sample from.
        config: The sampling configuration passed at construction. This is a
            snapshot kept for inspection only — the Rust sampler holds its own
            copy, so mutating this attribute after construction has no effect
            on sampling. Build a new ParallelBatchSampler to change parameters.

    Example:
        >>> graph = Graph.load("graph.bin")
        >>> config = SamplingConfig(num_neighbors=[25, 10])
        >>> sampler = ParallelBatchSampler(graph, config)
        >>> batches = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
        >>> subgraphs = sampler.sample_batches(batches)
        >>> print(f"Sampled {len(subgraphs)} subgraphs in parallel")
    """

    graph: Graph
    config: SamplingConfig

    def __init__(self, graph: Graph, config: SamplingConfig) -> None:
        """Initialize a parallel batch sampler.

        Args:
            graph: Graph to sample from.
            config: Sampling configuration specifying num_neighbors, replace,
                and seed parameters.
        """
        self.graph = graph
        self.config = config
        self._inner = _core.ParallelBatchSampler(graph, config._to_rust())

    def sample_batches(
        self,
        batches: list[SeedInput],
        input_times: list[npt.NDArray[np.float64]] | None = None,
    ) -> list[SampledSubgraph]:
        """Sample neighborhoods for multiple batches in parallel.

        Args:
            batches: One seed collection per batch. Prefer numpy ``uint32``
                or ``int64`` arrays — they cross the FFI boundary as a single
                bulk slice copy. Python ``list[int]`` also works but pays a
                per-element unboxing cost.
            input_times: One array of per-seed time bounds per batch, under
                temporal sampling. ``None`` leaves every seed unbounded.

        Returns:
            List of SampledSubgraphs, one per input batch.

        Example:
            >>> sampler = ParallelBatchSampler(graph, config)
            >>> batches = [[0, 1], [2, 3], [4, 5]]
            >>> subgraphs = sampler.sample_batches(batches)
            >>> for i, subgraph in enumerate(subgraphs):
            ...     print(f"Batch {i}: {subgraph.num_nodes} nodes")
        """
        return self._inner.sample_batches(batches, input_times=input_times)

    def __repr__(self) -> str:
        """Return string representation of the sampler."""
        return (
            f"ParallelBatchSampler(num_neighbors={self.config.num_neighbors}, "
            f"replace={self.config.replace})"
        )
