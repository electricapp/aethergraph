"""Sampling semantics at the Python boundary: PyG edge orientation, seed and
config validation, per-hop counts, and the parallel sampler's RNG stream."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

from aethergraph import Graph, ParallelBatchSampler, Sampler, SamplingConfig
from aethergraph._core import ArrowConversionError, SamplingError
from aethergraph._core import SamplingConfig as CoreSamplingConfig
from aethergraph._types import SubgraphType, TemporalStrategy


@pytest.fixture
def ring() -> Graph:
    """200 nodes, each with 6 distinct out-neighbors."""
    n = 200
    src = np.repeat(np.arange(n, dtype=np.int64), 6)
    step = np.tile(np.arange(1, 7, dtype=np.int64) * 7, n)
    dst = (src + step) % n
    return Graph.from_edges(n, src.astype(np.uint32), dst.astype(np.uint32))


def test_edge_index_runs_from_neighbor_to_expanded_node(ring: Graph) -> None:
    """Row 1 holds the node that sampled row 0, so hop-1 messages reach the
    seeds, and each edge id names the stored edge row 1 -> row 0."""
    sub = Sampler(ring, SamplingConfig(num_neighbors=[3], seed=1)).sample([0, 50, 100])
    ei = sub.edge_index_local
    assert ei.shape == (2, 9)
    assert set(ei[1].tolist()) <= set(sub.seed_indices.tolist())

    nodes = sub.nodes
    np.testing.assert_array_equal(sub.edge_index, nodes[ei])
    row_start = np.concatenate([[0], np.cumsum(ring.degrees(), dtype=np.int64)])
    for (neighbor, expanded), eid in zip(ei.T.tolist(), sub.edge_ids.tolist(), strict=True):
        src, dst = int(nodes[expanded]), int(nodes[neighbor])
        assert row_start[src] <= eid < row_start[src + 1]
        assert int(ring.neighbors(src)[eid - row_start[src]]) == dst


def test_num_sampled_counts_follow_pyg_layout(ring: Graph) -> None:
    sub = Sampler(ring, SamplingConfig(num_neighbors=[3, 2], seed=2)).sample([0, 0, 5])
    nodes, edges = sub.num_sampled_nodes_per_hop, sub.num_sampled_edges_per_hop
    assert nodes is not None and edges is not None
    assert len(nodes) == 3
    assert nodes[0] == 2  # unique seed nodes
    assert sum(nodes) == sub.num_nodes
    assert len(edges) == 2
    assert sum(edges) == sub.num_edges


@pytest.mark.parametrize("mode", ["induced", "bidirectional"])
def test_rewritten_edges_have_no_per_hop_counts(ring: Graph, mode: SubgraphType) -> None:
    cfg = SamplingConfig(num_neighbors=[3, 2], subgraph_type=mode)
    sub = Sampler(ring, cfg).sample([0, 5])
    assert sub.num_sampled_nodes_per_hop is None
    assert sub.num_sampled_edges_per_hop is None


def test_out_of_range_seed_raises(ring: Graph) -> None:
    cfg = SamplingConfig(num_neighbors=[2])
    with pytest.raises(SamplingError, match="out of range"):
        Sampler(ring, cfg).sample([0, 200])
    with pytest.raises(SamplingError, match="out of range"):
        ParallelBatchSampler(ring, cfg).sample_batches([[1], np.array([999], dtype=np.int64)])


def test_input_times_need_a_temporal_strategy(ring: Graph) -> None:
    sampler = Sampler(ring, SamplingConfig(num_neighbors=[2]))
    with pytest.raises(SamplingError, match="temporal_strategy"):
        sampler.sample([0], input_times=np.array([1.0]))


def test_config_graph_mismatch_fails_at_construction(ring: Graph) -> None:
    with pytest.raises(ValueError, match="timestamps"):
        Sampler(ring, SamplingConfig(num_neighbors=[2], temporal_strategy="uniform"))
    with pytest.raises(ValueError, match="weights"):
        ParallelBatchSampler(ring, SamplingConfig(num_neighbors=[2], weighted=True))


def test_temporal_without_times_leaves_every_seed_unbounded() -> None:
    """Seed 1's recent edges stay eligible however seed 0's old edges look."""
    g = Graph.from_edges(
        6, np.array([0, 0, 1, 1], dtype=np.uint32), np.array([2, 3, 4, 5], dtype=np.uint32)
    )
    g.set_timestamps(np.array([1.0, 2.0, 100.0, 200.0]))
    cfg = SamplingConfig(num_neighbors=[10], temporal_strategy="uniform", seed=1)
    sub = Sampler(g, cfg).sample([0, 1])
    assert sorted(sub.nodes.tolist()) == [0, 1, 2, 3, 4, 5]

    timed = Sampler(g, cfg).sample([0, 1], input_times=np.array([1.5, 150.0]))
    assert sorted(timed.nodes.tolist()) == [0, 1, 2, 4]
    with pytest.raises(SamplingError, match="input_times"):
        Sampler(g, cfg).sample([0, 1], input_times=np.array([1.5]))


def test_disjoint_sampler_returns_batch_vector(ring: Graph) -> None:
    cfg = SamplingConfig(num_neighbors=[2], disjoint=True, seed=4)
    sub = Sampler(ring, cfg).sample([0, 1])
    assert sub.batch is not None
    assert len(sub.batch) == sub.num_nodes
    subs = ParallelBatchSampler(ring, cfg).sample_batches([[0, 1], [2]])
    assert all(s.batch is not None for s in subs)


def test_parallel_sampler_stream_is_reproducible_and_advances(ring: Graph) -> None:
    cfg = SamplingConfig(num_neighbors=[3, 2], seed=9)
    batches = [np.arange(i, i + 4, dtype=np.uint32) for i in range(0, 64, 4)]
    a = ParallelBatchSampler(ring, cfg)
    b = ParallelBatchSampler(ring, cfg)

    first = [s.edge_ids.tolist() for s in a.sample_batches(batches)]
    assert first == [s.edge_ids.tolist() for s in b.sample_batches(batches)]
    second = [s.edge_ids.tolist() for s in a.sample_batches(batches)]
    assert first != second, "a second call replayed the first"
    # Equal batches in one call draw independently.
    same = a.sample_batches([batches[0]] * 8)
    assert len({tuple(s.edge_ids.tolist()) for s in same}) > 1


def test_bidirectional_lists_each_ordered_pair_once(ring: Graph) -> None:
    cfg = SamplingConfig(num_neighbors=[4, 3], subgraph_type="bidirectional", seed=6)
    sub = Sampler(ring, cfg).sample([0, 1, 2])
    pairs = set(map(tuple, sub.edge_index_local.T.tolist()))
    assert len(pairs) == sub.num_edges
    assert all((v, u) in pairs for u, v in pairs)


def test_induced_holds_every_edge_between_sampled_nodes(ring: Graph) -> None:
    cfg = SamplingConfig(num_neighbors=[4, 3], subgraph_type="induced", seed=6)
    sub = Sampler(ring, cfg).sample([0, 1, 2])
    members = set(sub.nodes.tolist())
    expected = {
        (int(v), u) for u in members for v in ring.neighbors(u).tolist() if int(v) in members
    }
    got = set(map(tuple, sub.edge_index.T.tolist()))
    assert got == expected


def test_core_config_is_the_single_validator() -> None:
    with pytest.raises(ValueError, match="max_degree"):
        CoreSamplingConfig([2], max_degree=0)
    with pytest.raises(ValueError, match="non-negative"):
        CoreSamplingConfig([2, -2])
    with pytest.raises(ValueError, match="temporal_strategy"):
        SamplingConfig(num_neighbors=[2], temporal_strategy="latest")  # type: ignore[arg-type]
    assert SamplingConfig(num_neighbors=[2]).cumulative is False


def test_to_arrow_follows_edge_index_with_uint64_ids(ring: Graph) -> None:
    pa = pytest.importorskip("pyarrow")
    sub = Sampler(ring, SamplingConfig(num_neighbors=[3], seed=5)).sample([0])
    edges = sub.to_arrow()["edges"]
    assert edges.schema.field("edge_id").type == pa.uint64()
    np.testing.assert_array_equal(edges.column("edge_src").to_numpy(), sub.edge_index[0])
    np.testing.assert_array_equal(edges.column("edge_dst").to_numpy(), sub.edge_index[1])
    np.testing.assert_array_equal(edges.column("edge_id").to_numpy(), sub.edge_ids)


def test_to_arrow_needs_tracked_edge_ids(ring: Graph) -> None:
    pytest.importorskip("pyarrow")
    cfg = SamplingConfig(num_neighbors=[3], track_edge_ids=False)
    with pytest.raises(ArrowConversionError, match="track_edge_ids"):
        Sampler(ring, cfg).sample([0]).to_arrow()


def test_to_arrow_node_columns(ring: Graph) -> None:
    pa = pytest.importorskip("pyarrow")
    sub = Sampler(ring, SamplingConfig(num_neighbors=[3], seed=5)).sample([7, 7, 0])
    batches = sub.to_arrow()
    assert set(batches) == {"edges", "nodes", "seeds"}
    for name, expected in (("nodes", sub.nodes), ("seeds", sub.seeds)):
        assert batches[name].schema == pa.schema([(name, pa.uint32())])
        np.testing.assert_array_equal(batches[name].column(name).to_numpy(), expected)


def test_minus_one_takes_every_neighbor(ring: Graph) -> None:
    for replace in (False, True):
        cfg = SamplingConfig(num_neighbors=[-1, 2], replace=replace)
        sub = Sampler(ring, cfg).sample([3])
        edges = sub.num_sampled_edges_per_hop
        assert edges == [6, 12]
    assert CoreSamplingConfig([-1, 4]).num_neighbors == [-1, 4]


def test_combinations_no_draw_can_honor_are_refused() -> None:
    with pytest.raises(ValueError, match="weighted"):
        SamplingConfig(num_neighbors=[2], weighted=True, temporal_strategy="uniform")
    with pytest.raises(ValueError, match="replacement"):
        SamplingConfig(num_neighbors=[2], replace=True, temporal_strategy="last")
    assert CoreSamplingConfig([2], replace=True, temporal_strategy="uniform").replace


def test_disjoint_batches_are_laid_out_stage_by_stage(ring: Graph) -> None:
    """The first ``num_seeds`` nodes are the seeds, and trimming the last hop
    as PyG's ``trim_to_layer`` does leaves no dangling edge."""
    cfg = SamplingConfig(num_neighbors=[3, 2], disjoint=True, seed=4)
    seeds = [10, 20, 10, 40]
    sub = Sampler(ring, cfg).sample(seeds)
    assert sub.nodes[: len(seeds)].tolist() == seeds
    assert sub.seed_indices.tolist() == [0, 1, 2, 3]
    nodes, edges = sub.num_sampled_nodes_per_hop, sub.num_sampled_edges_per_hop
    assert nodes is not None and edges is not None
    assert nodes[0] == len(seeds)
    assert sum(nodes) == sub.num_nodes
    assert sum(edges) == sub.num_edges
    kept = sub.edge_index_local[:, : edges[0]]
    assert kept[0].max() < nodes[0] + nodes[1]
    assert kept[1].max() < nodes[0]


@pytest.mark.parametrize("strategy", ["uniform", "last"])
@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
def test_no_seed_sees_the_future_of_another(strategy: TemporalStrategy, order: list[int]) -> None:
    """A=0 (time 5) and B=1 (time 10) both reach X=3, whose edge to Y=4 is
    dated 8: B may use it, A may not, in either order."""
    g = Graph.from_edges(
        5, np.array([0, 1, 2, 3], dtype=np.uint32), np.array([2, 3, 3, 4], dtype=np.uint32)
    )
    dates = np.array([4.0, 9.0, 3.0, 8.0])
    g.set_timestamps(dates)
    times = np.array([5.0, 10.0])
    cfg = SamplingConfig(num_neighbors=[4, 4, 4], temporal_strategy=strategy)
    sub = Sampler(g, cfg).sample(order, input_times=times[order])
    assert sub.batch is not None
    seed_of_edge = np.asarray(order)[sub.batch[sub.edge_index_local[1]]]
    assert (dates[sub.edge_ids] < times[seed_of_edge]).all()
    assert 8.0 in dates[sub.edge_ids[seed_of_edge == 1]]


def test_parallel_batches_take_their_own_times() -> None:
    g = Graph.from_edges(4, np.zeros(3, dtype=np.uint32), np.array([1, 2, 3], dtype=np.uint32))
    g.set_timestamps(np.array([1.0, 2.0, 3.0]))
    sampler = ParallelBatchSampler(g, SamplingConfig(num_neighbors=[-1], temporal_strategy="last"))
    subs = sampler.sample_batches([[0], [0]], input_times=[np.array([1.5]), np.array([3.5])])
    assert [s.num_edges for s in subs] == [1, 3]
    with pytest.raises(SamplingError, match="input_times"):
        sampler.sample_batches([[0], [0]], input_times=[np.array([1.5])])


def test_unusable_weights_name_the_node() -> None:
    g = Graph.from_edges(
        3,
        np.zeros(2, dtype=np.uint32),
        np.array([1, 2], dtype=np.uint32),
        weights=np.zeros(2, dtype=np.float32),
    )
    sampler = Sampler(g, SamplingConfig(num_neighbors=[1], weighted=True))
    with pytest.raises(SamplingError, match="node 0"):
        sampler.sample([0])


FORKED_CHILD = """
import os, sys, warnings
import numpy as np
from aethergraph import Graph, HeteroGraph, ParallelBatchSampler, SamplingConfig
from aethergraph._core import NeighborLoader
from aethergraph._core import SamplingConfig as Config

warnings.simplefilter("ignore")
n = 200_000
ids = np.arange(n, dtype=np.uint32)

def use(g):
    sampler = ParallelBatchSampler(g, SamplingConfig(num_neighbors=[-1]))
    assert len(sampler.sample_batches([[1], [2], [3]])) == 3
    Graph.from_edges(n, np.tile(ids, 12), np.tile(ids[::-1], 12)).stats()
    HeteroGraph.from_edge_arrays({"a": n}, [("a", "r", "a", ids, np.roll(ids, 1))])

g = Graph.from_edges(n, ids, np.roll(ids, 1))
use(g)
loader = NeighborLoader(g, Config([2]))
loader.submit(0, [1])
pid = os.fork()
if pid == 0:
    try:
        use(g)
        try:
            loader.next()
        except RuntimeError as e:
            assert "fork" in str(e)
        else:
            raise AssertionError("an inherited loader must refuse")
        with NeighborLoader(g, Config([2])) as own:
            own.submit(0, [1])
            assert own.next() is not None
    except BaseException as e:
        print(repr(e), file=sys.stderr)
        os._exit(1)
    os._exit(0)
_, status = os.waitpid(pid, 0)
assert loader.next() is not None
sys.exit(os.waitstatus_to_exitcode(status))
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_forked_children_can_sample_in_parallel() -> None:
    """Everything that enters rayon works in a child forked after the parent
    used it; a loader built in the parent says it cannot."""
    done = subprocess.run(
        [sys.executable, "-c", FORKED_CHILD],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
