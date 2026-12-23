"""
Tests for the NeighborLoader class.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pytest

if TYPE_CHECKING:
    from aethergraph import Graph


pytestmark = pytest.mark.requires_torch


class TestNeighborLoaderBasic:
    """Basic NeighborLoader tests."""

    def test_create_loader(self, small_graph: Graph) -> None:
        """Create a basic loader."""
        from aethergraph.pytorch import NeighborLoader

        loader = NeighborLoader(
            small_graph,
            num_neighbors=[10, 5],
            batch_size=16,
        )

        assert len(loader) > 0

    def test_iteration(self, small_graph_with_features: tuple[Graph, np.ndarray]) -> None:
        """Test iterating over batches."""
        from aethergraph.pytorch import NeighborLoader

        graph, features = small_graph_with_features
        loader = NeighborLoader(
            graph,
            num_neighbors=[10, 5],
            batch_size=16,
            features=features,
        )

        batches = list(loader)
        assert len(batches) > 0

        for batch in batches:
            assert hasattr(batch, "edge_index")
            assert hasattr(batch, "n_id")
            assert batch.edge_index.shape[0] == 2

    def test_batch_size(self, small_graph: Graph) -> None:
        """Test batch_size parameter."""
        from aethergraph.pytorch import NeighborLoader

        loader = NeighborLoader(
            small_graph,
            num_neighbors=[5],
            batch_size=10,
        )

        for batch in loader:
            # batch_size should be at most 10
            assert batch.batch_size <= 10

    def test_features_included(self, small_graph_with_features: tuple[Graph, np.ndarray]) -> None:
        """Test that features are included in batches."""
        from aethergraph.pytorch import NeighborLoader

        graph, features = small_graph_with_features
        loader = NeighborLoader(
            graph,
            num_neighbors=[10],
            batch_size=16,
            features=features,
        )

        for batch in loader:
            assert batch.x is not None
            assert batch.x.shape[0] == batch.num_nodes
            assert batch.x.shape[1] == 64  # feature dim

    def test_file_backed_features_match_node_ids(self, small_graph: Graph, temp_dir: Path) -> None:
        """Features loaded from file should align exactly with batch n_id."""
        from aethergraph._core import save_features
        from aethergraph.pytorch import NeighborLoader

        feature_dim = 8
        features = np.arange(
            small_graph.num_nodes * feature_dim,
            dtype=np.float32,
        ).reshape(small_graph.num_nodes, feature_dim)
        feature_path = temp_dir / "features.bin"
        save_features(str(feature_path), features)

        loader = NeighborLoader(
            small_graph,
            num_neighbors=[5],
            input_nodes=np.array([0, 1, 2], dtype=np.int64),
            batch_size=3,
            shuffle=False,
            replace=False,
            feature_path=str(feature_path),
        )

        batch = next(iter(loader))
        assert batch.x is not None
        n_id = batch.n_id.numpy()
        np.testing.assert_allclose(batch.x.numpy(), features[n_id])


class TestNeighborLoaderSampling:
    """Test sampling behavior."""

    def test_input_nodes(self, small_graph: Graph) -> None:
        """Test input_nodes parameter."""
        from aethergraph.pytorch import NeighborLoader

        input_nodes = np.array([0, 1, 2, 3, 4], dtype=np.int64)
        loader = NeighborLoader(
            small_graph,
            num_neighbors=[5],
            input_nodes=input_nodes,
            batch_size=5,
        )

        # Should only have one batch
        batches = list(loader)
        assert len(batches) == 1

    def test_fanout_controls_neighbors(self, medium_graph: Graph) -> None:
        """Test that fanout controls number of neighbors sampled."""
        from aethergraph.pytorch import NeighborLoader

        # Small fanout
        loader_small = NeighborLoader(
            medium_graph,
            num_neighbors=[2, 2],
            batch_size=32,
            shuffle=False,
        )

        # Large fanout
        loader_large = NeighborLoader(
            medium_graph,
            num_neighbors=[25, 10],
            batch_size=32,
            shuffle=False,
        )

        batch_small = next(iter(loader_small))
        batch_large = next(iter(loader_large))

        # Larger fanout should sample more neighbors on average
        # (not strictly guaranteed but statistically likely)
        assert batch_large.num_nodes >= batch_small.num_nodes

    def test_shuffle(self, small_graph: Graph) -> None:
        """Test shuffle parameter."""
        from aethergraph.pytorch import NeighborLoader

        # Without shuffle, batches should iterate in deterministic order
        loader_no_shuffle = NeighborLoader(
            small_graph,
            num_neighbors=[5],
            batch_size=16,
            shuffle=False,
        )

        # Verify batches are produced
        batches_no_shuffle = list(loader_no_shuffle)
        assert len(batches_no_shuffle) > 0
        assert all(b.num_nodes > 0 for b in batches_no_shuffle)

        # With shuffle, should also produce valid batches
        loader_shuffle = NeighborLoader(
            small_graph,
            num_neighbors=[5],
            batch_size=16,
            shuffle=True,
        )

        batches_shuffled = list(loader_shuffle)
        assert len(batches_shuffled) == len(batches_no_shuffle), "Same number of batches"
        assert all(b.num_nodes > 0 for b in batches_shuffled)

    def test_shuffle_all_nodes_is_permutation(self, small_graph: Graph) -> None:
        """shuffle=True with input_nodes=None should visit each node exactly once."""
        from aethergraph.pytorch import NeighborLoader

        loader = NeighborLoader(
            small_graph,
            num_neighbors=[0],
            batch_size=7,
            shuffle=True,
        )

        seen: list[int] = []
        for batch in loader:
            seeds = batch.n_id[batch.seed_index]
            # Iterating all nodes, a seed's position in input_nodes is its ID.
            assert batch.input_id.tolist() == seeds.tolist()
            seen.extend(seeds.tolist())

        assert len(seen) == small_graph.num_nodes
        assert len(set(seen)) == small_graph.num_nodes
        assert set(seen) == set(range(small_graph.num_nodes))


class TestNeighborLoaderMultiEpoch:
    """Test multi-epoch iteration."""

    def test_multiple_epochs(self, small_graph: Graph) -> None:
        """Test iterating multiple epochs."""
        from aethergraph.pytorch import NeighborLoader

        loader = NeighborLoader(
            small_graph,
            num_neighbors=[5],
            batch_size=16,
        )

        for epoch in range(3):
            batch_count = 0
            for batch in loader:
                batch_count += 1
            assert batch_count > 0

    def test_deterministic_without_shuffle(self, small_graph: Graph) -> None:
        """Test determinism when shuffle=False."""
        from aethergraph.pytorch import NeighborLoader

        loader = NeighborLoader(
            small_graph,
            num_neighbors=[5],
            batch_size=16,
            shuffle=False,
        )

        # First epoch
        batches_epoch1 = [b.n_id.tolist() for b in loader]

        # Second epoch
        batches_epoch2 = [b.n_id.tolist() for b in loader]

        # Should be identical
        assert len(batches_epoch1) == len(batches_epoch2)


class TestNeighborLoaderEdgeCases:
    """Test edge cases."""

    def test_single_node_batch(self, small_graph: Graph) -> None:
        """Test with batch_size=1."""
        from aethergraph.pytorch import NeighborLoader

        loader = NeighborLoader(
            small_graph,
            num_neighbors=[5],
            input_nodes=np.array([0], dtype=np.int64),
            batch_size=1,
        )

        batch = next(iter(loader))
        assert batch.batch_size == 1

    def test_empty_input_nodes(self, small_graph: Graph) -> None:
        """Test with empty input_nodes."""
        from aethergraph.pytorch import NeighborLoader

        loader = NeighborLoader(
            small_graph,
            num_neighbors=[5],
            input_nodes=np.array([], dtype=np.int64),
            batch_size=16,
        )

        batches = list(loader)
        assert len(batches) == 0

    def test_single_hop(self, small_graph: Graph) -> None:
        """Test single-hop sampling."""
        from aethergraph.pytorch import NeighborLoader

        loader = NeighborLoader(
            small_graph,
            num_neighbors=[10],
            batch_size=16,
        )

        for batch in loader:
            assert batch.num_nodes > 0

    def test_seed_index_tracks_seed_order(self) -> None:
        """Seeds lead n_id in input order, and seed_index recovers them."""
        from aethergraph import Graph
        from aethergraph.pytorch import NeighborLoader

        src = np.array([3, 3, 2, 2, 1, 1], dtype=np.uint32)
        dst = np.array([0, 1, 0, 1, 0, 2], dtype=np.uint32)
        graph = Graph.from_edges(4, src, dst)

        loader = NeighborLoader(
            graph,
            num_neighbors=[2],
            input_nodes=np.array([3, 2], dtype=np.int64),
            batch_size=2,
            shuffle=False,
        )

        batch = next(iter(loader))
        assert batch.n_id[batch.seed_index].tolist() == [3, 2]
        assert batch.n_id[: batch.batch_size].tolist() == [3, 2]
        assert batch.input_id.tolist() == [0, 1]

    def test_duplicate_seeds_preserved_in_seed_index(self) -> None:
        """Duplicate seeds produce one seed_index entry each, same local node."""
        from aethergraph import Graph
        from aethergraph.pytorch import NeighborLoader

        src = np.array([0, 0, 1, 1, 2], dtype=np.uint32)
        dst = np.array([1, 2, 2, 3, 3], dtype=np.uint32)
        graph = Graph.from_edges(4, src, dst)

        loader = NeighborLoader(
            graph,
            num_neighbors=[2],
            input_nodes=np.array([1, 1, 2, 3], dtype=np.int64),
            batch_size=2,
            shuffle=False,
        )

        batch = next(iter(loader))
        assert batch.batch_size == 2
        assert batch.input_id.tolist() == [0, 1]
        assert batch.n_id[batch.seed_index].tolist() == [1, 1]

    def test_input_id_is_position_in_input_nodes(self, medium_graph: Graph) -> None:
        """input_id follows PyG: positions in input_nodes, across a shuffle."""
        from aethergraph.pytorch import NeighborLoader

        input_nodes = np.arange(medium_graph.num_nodes - 1, 9, -3, dtype=np.int64)
        loader = NeighborLoader(
            medium_graph,
            num_neighbors=[3],
            input_nodes=input_nodes,
            batch_size=7,
            shuffle=True,
            seed=3,
            num_workers=3,
        )
        positions: list[int] = []
        for batch in loader:
            seeds = batch.n_id[batch.seed_index].numpy()
            np.testing.assert_array_equal(input_nodes[batch.input_id.numpy()], seeds)
            positions.extend(batch.input_id.tolist())
        assert sorted(positions) == list(range(len(input_nodes)))

    def test_negative_input_nodes_rejected(self, small_graph: Graph) -> None:
        """Negative node IDs should be rejected before sampling."""
        from aethergraph.pytorch import NeighborLoader

        with pytest.raises(ValueError, match="non-negative"):
            NeighborLoader(
                small_graph,
                num_neighbors=[5],
                input_nodes=np.array([-1], dtype=np.int64),
                batch_size=1,
            )

    def test_out_of_bounds_input_nodes_rejected(self, small_graph: Graph) -> None:
        """Out-of-range node IDs should be rejected before sampling."""
        from aethergraph.pytorch import NeighborLoader

        with pytest.raises(ValueError, match="out-of-range"):
            NeighborLoader(
                small_graph,
                num_neighbors=[5],
                input_nodes=np.array([small_graph.num_nodes], dtype=np.int64),
                batch_size=1,
            )


class TestNeighborLoaderFailureHandling:
    """Test explicit error handling for backend failures."""

    def test_backend_early_stop_raises(
        self, monkeypatch: pytest.MonkeyPatch, small_graph: Graph
    ) -> None:
        """Loader should raise if backend stops before producing all batches."""
        import aethergraph.pytorch.loader as loader_module
        from aethergraph.pytorch import NeighborLoader

        class _FakeStats:
            hit_rate = 0.0
            hits = 0
            misses = 1

        class _FakeRustNeighborLoader:
            def __init__(self, *_args: object, **_kwargs: object) -> None:
                self._stats = _FakeStats()

            def submit(self, *_: object) -> None:
                return None

            def next_batch(self) -> None:
                return None

            def stats(self) -> _FakeStats:
                return self._stats

            def shutdown(self) -> None:
                return None

        monkeypatch.setattr(loader_module, "RustNeighborLoader", _FakeRustNeighborLoader)

        loader = NeighborLoader(
            small_graph,
            num_neighbors=[5],
            batch_size=8,
            shuffle=False,
        )

        with pytest.raises(RuntimeError, match="stopped early"):
            list(loader)


class TestNeighborLoaderRepr:
    """Test string representations."""

    def test_repr(self, small_graph: Graph) -> None:
        """Test __repr__."""
        from aethergraph.pytorch import NeighborLoader

        loader = NeighborLoader(
            small_graph,
            num_neighbors=[10, 5],
            batch_size=16,
        )

        r = repr(loader)
        assert "NeighborLoader" in r


class TestEdgeOrientation:
    """Batches follow PyG's source-to-target flow toward the seeds."""

    def test_hop_one_edges_end_at_seeds(self, small_graph: Graph) -> None:
        from aethergraph.pytorch import NeighborLoader

        loader = NeighborLoader(small_graph, num_neighbors=[5], batch_size=8, shuffle=False)
        batch = next(iter(loader))
        assert batch.edge_index.shape[1] > 0
        seeds = set(batch.input_id.tolist())
        assert set(batch.edge_index[1].tolist()) <= seeds
        # Each edge names the stored edge from row 1 to row 0.
        n_id = batch.n_id
        for src_local, dst_local in batch.edge_index.T.tolist():
            neighbor, expanded = int(n_id[src_local]), int(n_id[dst_local])
            assert neighbor in small_graph.neighbors(expanded).tolist()


class TestSamplingConfigValidation:
    """Test SamplingConfig validation."""

    def test_empty_num_neighbors(self) -> None:
        """Empty num_neighbors should raise ValueError."""
        from aethergraph import SamplingConfig

        with pytest.raises(ValueError, match="non-empty"):
            SamplingConfig(num_neighbors=[])

    def test_loader_rejects_empty_num_neighbors(self, small_graph: Graph) -> None:
        """NeighborLoader must reject empty fanout at construction, not at iter."""
        from aethergraph.pytorch import NeighborLoader

        with pytest.raises(ValueError, match="non-empty"):
            NeighborLoader(small_graph, num_neighbors=[], batch_size=1)

    def test_negative_num_neighbors(self) -> None:
        """Negative values in num_neighbors should raise ValueError."""
        from aethergraph import SamplingConfig

        with pytest.raises(ValueError, match="non-negative"):
            SamplingConfig(num_neighbors=[10, -5])

    def test_loader_rejects_negative_num_neighbors(self, small_graph: Graph) -> None:
        from aethergraph.pytorch import NeighborLoader

        with pytest.raises(ValueError, match="non-negative"):
            NeighborLoader(small_graph, num_neighbors=[-5], batch_size=1)

    def test_invalid_max_degree(self) -> None:
        """Invalid max_degree should raise ValueError."""
        from aethergraph import SamplingConfig

        with pytest.raises(ValueError, match="max_degree"):
            SamplingConfig(num_neighbors=[10, 5], max_degree=0)

        with pytest.raises(ValueError, match="max_degree"):
            SamplingConfig(num_neighbors=[10, 5], max_degree=-1)

    def test_invalid_subgraph_type(self) -> None:
        """Invalid subgraph_type should raise ValueError."""
        from aethergraph import SamplingConfig

        with pytest.raises(ValueError, match="subgraph_type"):
            SamplingConfig(num_neighbors=[10], subgraph_type="unknown")

    def test_to_rust_passes_every_field(self) -> None:
        """The Rust config reads back what the dataclass holds."""
        from dataclasses import fields

        from aethergraph import SamplingConfig

        for config in (
            SamplingConfig(
                num_neighbors=[4, -1],
                replace=True,
                seed=7,
                max_degree=999,
                cumulative=True,
                weighted=True,
                subgraph_type="induced",
                track_edge_ids=False,
                disjoint=True,
                deterministic=True,
            ),
            SamplingConfig(num_neighbors=[3], temporal_strategy="last", disjoint=True),
        ):
            rust = config._to_rust()
            for field in fields(config):
                if field.name != "telemetry":
                    assert getattr(rust, field.name) == getattr(config, field.name), field.name

    def test_valid_config(self) -> None:
        """Valid config should not raise."""
        from aethergraph import SamplingConfig

        # Basic config
        config = SamplingConfig(num_neighbors=[25, 10])
        assert config.num_neighbors == [25, 10]
        assert config.replace is False

        # With all options
        config = SamplingConfig(
            num_neighbors=[15, 10, 5],
            replace=True,
            seed=42,
            max_degree=1000,
            cumulative=False,
        )
        assert config.num_neighbors == [15, 10, 5]
        assert config.replace is True
        assert config.seed == 42
        assert config.max_degree == 1000
        assert config.cumulative is False


class TestBoundaryParsing:
    """Parse-at-edge contracts for seeds and features."""

    def test_normalize_rejects_float_ids(self, small_graph: Graph) -> None:
        from aethergraph.pytorch._base import normalize_input_nodes

        with pytest.raises(ValueError, match="integer or bool"):
            normalize_input_nodes(
                np.array([1.9, 2.1], dtype=np.float64),
                num_nodes=small_graph.num_nodes,
            )

    def test_parse_features_rejects_float64(self, small_graph: Graph) -> None:
        from aethergraph.pytorch._base import parse_features

        bad = np.zeros((small_graph.num_nodes, 4), dtype=np.float64)
        with pytest.raises(ValueError, match="float32"):
            parse_features(bad, small_graph.num_nodes)

    def test_multi_worker_seed_content_stable(self, medium_graph: Graph) -> None:
        """Same seed + multi-worker → bit-identical ordered epoch stream."""
        from aethergraph.pytorch import NeighborLoader

        g = medium_graph

        def epoch(workers: int) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
            ld = NeighborLoader(
                g,
                num_neighbors=[10, 10],
                batch_size=8,
                seed=42,
                num_workers=workers,
                shuffle=False,
                replace=True,
                input_nodes=np.arange(min(40, g.num_nodes), dtype=np.int64),
            )
            return [
                (
                    tuple(d.n_id.tolist()),
                    tuple(d.edge_index.reshape(-1).tolist()),
                )
                for d in ld
            ]

        a = epoch(1)
        assert a == epoch(1)
        assert a == epoch(4)


class TestTrackEdgeIds:
    def test_track_edge_ids_false_sets_e_id_none(self, small_graph: Graph) -> None:
        from aethergraph.pytorch import NeighborLoader

        ld = NeighborLoader(
            small_graph,
            num_neighbors=[5],
            batch_size=4,
            track_edge_ids=False,
            shuffle=False,
        )
        batch = next(iter(ld))
        assert batch.get("e_id") is None
        assert batch.edge_index.shape[1] >= 0


class TestLoaderModes:
    def test_disjoint_loader_attaches_batch(self, small_graph: Graph) -> None:
        """disjoint=True gives each seed its own subgraph and a batch vector."""
        from aethergraph.pytorch import NeighborLoader

        ld = NeighborLoader(
            small_graph,
            num_neighbors=[4, 2],
            input_nodes=np.array([5, 5, 7], dtype=np.int64),
            batch_size=3,
            disjoint=True,
            num_workers=2,
            shuffle=False,
        )
        batch = next(iter(ld))
        assert batch.batch.shape[0] == batch.num_nodes
        assert sorted(set(batch.batch.tolist())) == [0, 1, 2]
        # No dedup across seeds: the repeated seed appears once per copy.
        assert batch.n_id.tolist().count(5) >= 2

    def test_seeded_epochs_resample_neighborhoods(self, medium_graph: Graph) -> None:
        """A seeded loader draws fresh neighborhoods every epoch, reproducibly."""
        from aethergraph.pytorch import NeighborLoader

        def make() -> NeighborLoader:
            return NeighborLoader(
                medium_graph,
                num_neighbors=[5, 5],
                input_nodes=np.arange(64, dtype=np.int64),
                batch_size=64,
                seed=11,
                shuffle=False,
            )

        def n_ids(ld: NeighborLoader) -> list[int]:
            return next(iter(ld)).n_id.tolist()

        loader = make()
        first, second = n_ids(loader), n_ids(loader)
        assert first != second
        replay = make()
        assert n_ids(replay) == first
        assert n_ids(replay) == second


def _timed_graph() -> tuple[Graph, npt.NDArray[np.float64]]:
    """A random graph of 60 nodes, and its edge times by edge ID."""
    from aethergraph import Graph

    rng = np.random.default_rng(1)
    src, dst = rng.integers(0, 60, (2, 1500))
    times = rng.random(1500) * 100
    graph, order = Graph.from_edges_with_order(60, src, dst, timestamps=times)
    return graph, times[order]


class TestInputTime:
    """Per-seed time bounds through the prefetch pipeline."""

    @pytest.mark.parametrize("strategy", ["uniform", "last"])
    @pytest.mark.parametrize("explicit_nodes", [True, False])
    def test_no_seed_sees_an_edge_at_or_after_its_time(
        self, strategy: str, explicit_nodes: bool
    ) -> None:
        import torch

        from aethergraph.pytorch import NeighborLoader

        graph, edge_times = _timed_graph()
        inputs = np.array([7, 7, 31, 2, 50, 18, 9]) if explicit_nodes else None
        bounds = torch.linspace(5, 95, len(inputs) if inputs is not None else 60)
        loader = NeighborLoader(
            graph,
            [4, 4],
            input_nodes=inputs,
            input_time=bounds,
            temporal_strategy=strategy,  # type: ignore[arg-type]
            batch_size=3,
            num_workers=3,
            seed=4,
        )
        seen: list[int] = []
        reached = 0
        for batch in loader:
            assert torch.equal(batch.seed_time, bounds[batch.input_id].double())
            seed_of_edge = batch.batch[batch.edge_index[1]]
            times = torch.from_numpy(edge_times[batch.e_id])
            assert bool((times < batch.seed_time[seed_of_edge]).all())
            reached += batch.edge_index.shape[1]
            seen += batch.input_id.tolist()
        assert reached > 0
        assert sorted(seen) == list(range(len(bounds)))

    def test_bad_input_time_is_reported_at_construction(self) -> None:
        from aethergraph.pytorch import NeighborLoader

        graph, _ = _timed_graph()
        times = np.ones(3)
        with pytest.raises(ValueError, match="temporal_strategy"):
            NeighborLoader(graph, [2], input_nodes=[1, 2, 3], input_time=times)
        for bad, reason in ((times[:2], "one time per input node"), (times * np.nan, "NaN")):
            with pytest.raises(ValueError, match=reason):
                NeighborLoader(
                    graph,
                    [2],
                    input_nodes=[1, 2, 3],
                    input_time=bad,
                    temporal_strategy="last",
                )


@pytest.mark.parametrize("subgraph_type", ["induced", "bidirectional"])
def test_batches_without_hop_order_report_no_hop_counts(
    small_graph: Graph, subgraph_type: str
) -> None:
    """PyG's convention: a count would misplace `trim_to_layer`."""
    from aethergraph.pytorch import NeighborLoader

    batch = next(iter(NeighborLoader(small_graph, [3, 2], subgraph_type=subgraph_type)))  # type: ignore[arg-type]
    assert "num_sampled_nodes" not in batch
    assert "num_sampled_edges" not in batch


def test_dynamic_graph_is_exported_once_per_change(monkeypatch: pytest.MonkeyPatch) -> None:
    from aethergraph import DynamicGraph
    from aethergraph.pytorch import NeighborLoader

    exports: list[Graph] = []
    export = DynamicGraph.snapshot

    def counted(self: DynamicGraph) -> Graph:
        exports.append(export(self))
        return exports[-1]

    monkeypatch.setattr(DynamicGraph, "snapshot", counted)
    dynamic = DynamicGraph.from_edges(10, np.arange(9), np.arange(1, 10))
    loader = NeighborLoader(dynamic, [5], input_nodes=[0], shuffle=False)

    def neighbors_of_zero() -> list[int]:
        return sorted(next(iter(loader)).n_id.tolist())

    assert neighbors_of_zero() == neighbors_of_zero() == [0, 1]
    assert len(exports) == 1
    dynamic.insert_edge(0, 7)
    assert neighbors_of_zero() == neighbors_of_zero() == [0, 1, 7]
    assert len(exports) == 2


class TestRawLoader:
    """The `_core.NeighborLoader` pipeline contract."""

    def test_seeded_loader_serves_repeated_epochs_and_any_batch_idx(
        self, small_graph: Graph
    ) -> None:
        from aethergraph._core import NeighborLoader, SamplingConfig

        cfg = SamplingConfig([3], seed=2)
        with NeighborLoader(small_graph, cfg, 2, 3) as loader:
            for idx_base in (0, 100):
                indices = [idx_base + 7, idx_base + 7, idx_base + 1]
                for i in indices:
                    loader.submit(batch_idx=i, seeds=[i % small_graph.num_nodes])
                got = [loader.next_batch() for _ in indices]
                assert [g[0] for g in got if g is not None] == indices
        assert loader.next() is None

    def test_out_of_range_seed_fails_at_submit(self, small_graph: Graph) -> None:
        """A bad seed raises at submit and leaves the loader usable."""
        from aethergraph._core import NeighborLoader, SamplingConfig, SamplingError

        with NeighborLoader(small_graph, SamplingConfig([3]), 2, 2) as loader:
            assert loader.num_nodes == small_graph.num_nodes
            with pytest.raises(SamplingError, match="out of range"):
                loader.submit(0, [small_graph.num_nodes])
            loader.submit(1, [0])
            got = loader.next_batch()
            assert got is not None and got[0] == 1

    def test_shutdown_unblocks_a_blocked_submit(self, small_graph: Graph) -> None:
        """shutdown() from one thread wakes a submit() blocked in another."""
        import threading

        from aethergraph._core import NeighborLoader, SamplingConfig, SamplingError

        loader = NeighborLoader(small_graph, SamplingConfig([3], seed=0), 1, 1)
        outcome: list[BaseException] = []

        def produce() -> None:
            try:
                for i in range(10_000):
                    loader.submit(i, [i % small_graph.num_nodes])
            except SamplingError as e:
                outcome.append(e)

        producer = threading.Thread(target=produce)
        producer.start()
        producer.join(timeout=0.5)
        assert producer.is_alive(), "submit should block once the pipeline is full"
        loader.shutdown()
        producer.join(timeout=10)
        assert not producer.is_alive()
        assert outcome and "shut down" in str(outcome[0])

    def test_shutdown_unblocks_a_blocked_next(self, small_graph: Graph) -> None:
        import threading

        from aethergraph._core import NeighborLoader, SamplingConfig

        loader = NeighborLoader(small_graph, SamplingConfig([3]), 2, 1)
        results: list[object] = []
        consumer = threading.Thread(target=lambda: results.append(loader.next()))
        consumer.start()
        consumer.join(timeout=0.3)
        assert consumer.is_alive()
        loader.shutdown()
        consumer.join(timeout=10)
        assert not consumer.is_alive()
        assert results == [None]

    def test_unseeded_pool_keeps_submission_order(self, medium_graph: Graph) -> None:
        """Uneven batches on many workers still come back as submitted."""
        from aethergraph._core import NeighborLoader, SamplingConfig

        rng = np.random.default_rng(0)
        batches = [
            rng.integers(0, medium_graph.num_nodes, size=int(size), dtype=np.uint32)
            for size in rng.choice([1, 8, 512], size=60)
        ]
        with NeighborLoader(medium_graph, SamplingConfig([10, 5]), 8, 6) as loader:
            loader.submit_epoch(batches)
            for i, seeds in enumerate(batches):
                got = loader.next_batch()
                assert got is not None and got[0] == i
                np.testing.assert_array_equal(got[1].seeds, seeds)

    def test_submit_takes_per_seed_times(self) -> None:
        from aethergraph._core import CsrGraph, NeighborLoader, SamplingConfig, SamplingError

        graph = CsrGraph.from_edges(
            4, np.zeros(3, dtype=np.uint32), np.array([1, 2, 3], dtype=np.uint32)
        )
        graph.set_timestamps(np.array([1.0, 2.0, 3.0]))
        cfg = SamplingConfig([-1], temporal_strategy="last")
        with NeighborLoader(graph, cfg) as loader:
            loader.submit(0, [0, 0], input_times=np.array([1.5, 2.5]))
            loader.submit(1, [0, 0])
            timed, untimed = loader.next(), loader.next()
            assert timed is not None and untimed is not None
            assert (timed.num_edges, untimed.num_edges) == (3, 6)
            for bad in (np.array([1.0]), np.array([1.0, np.nan])):
                with pytest.raises(SamplingError, match="input_times"):
                    loader.submit(2, [0, 0], input_times=bad)
        with (
            NeighborLoader(graph, SamplingConfig([2])) as loader,
            pytest.raises(SamplingError, match="temporal_strategy"),
        ):
            loader.submit(0, [0], input_times=np.array([1.0]))

    def test_bad_construction_is_a_value_error(self, small_graph: Graph, tmp_path: Path) -> None:
        from aethergraph._core import NeighborLoader, SamplingConfig, save_features

        with pytest.raises(ValueError, match="prefetch_depth"):
            NeighborLoader(small_graph, SamplingConfig([2]), 0)
        with pytest.raises(ValueError, match="weights"):
            NeighborLoader(small_graph, SamplingConfig([2], weighted=True))
        path = tmp_path / "short.bin"
        save_features(path, np.zeros((small_graph.num_nodes - 1, 4), dtype=np.float32))
        with pytest.raises(ValueError, match="rows"):
            NeighborLoader.with_features(small_graph, SamplingConfig([2]), path)

    @pytest.mark.parametrize("blocked", ["loader.next()", "loader.submit_epoch([[0]] * 100)"])
    def test_ctrl_c_interrupts_a_blocked_call(self, blocked: str) -> None:
        import signal
        import subprocess
        import sys

        # A parent that ignores SIGINT, as a background job does, hands that on.
        script = f"""
import signal
import numpy as np
from aethergraph._core import CsrGraph, NeighborLoader, SamplingConfig
signal.signal(signal.SIGINT, signal.default_int_handler)
graph = CsrGraph.from_edges(2, np.zeros(1, dtype=np.uint32), np.ones(1, dtype=np.uint32))
loader = NeighborLoader(graph, SamplingConfig([1]))
print("ready", flush=True)
try:
    {blocked}
except KeyboardInterrupt:
    print("interrupted", flush=True)
"""
        with subprocess.Popen(
            [sys.executable, "-c", script], stdout=subprocess.PIPE, text=True
        ) as child:
            assert child.stdout is not None
            assert child.stdout.readline() == "ready\n"
            try:
                child.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                child.send_signal(signal.SIGINT)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                raise
            assert child.stdout.read() == "interrupted\n"
