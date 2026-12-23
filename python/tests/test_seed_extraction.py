"""
Tests for the shared seed-coercion path used by NeighborSampler,
HeteroNeighborSampler, and NeighborLoader.submit.

Any integer array or sequence is accepted, whatever its width or stride; every
ID must fit uint32 and the graph. Floats and bools are refused.
"""

from __future__ import annotations

import numpy as np
import pytest

from aethergraph import DynamicGraph, Graph, HeteroGraph, NeighborSampler, SamplingConfig
from aethergraph._core import SamplingError


@pytest.fixture
def chain_graph() -> Graph:
    """A 100-node directed chain 0→1→2→...→99."""
    src = np.arange(0, 99, dtype=np.uint32)
    dst = np.arange(1, 100, dtype=np.uint32)
    return Graph.from_edges(100, src, dst)


@pytest.fixture
def sampler(chain_graph: Graph) -> NeighborSampler:
    cfg = SamplingConfig(num_neighbors=[2], seed=42)
    return NeighborSampler(chain_graph, cfg)


def test_seeds_uint32_array(sampler: NeighborSampler) -> None:
    seeds = np.array([0, 5, 10], dtype=np.uint32)
    sub = sampler.sample(seeds)
    assert sub.num_seeds == 3


def test_seeds_int64_array(sampler: NeighborSampler) -> None:
    seeds = np.array([0, 5, 10], dtype=np.int64)
    sub = sampler.sample(seeds)
    assert sub.num_seeds == 3


def test_seeds_python_list(sampler: NeighborSampler) -> None:
    sub = sampler.sample([0, 5, 10])
    assert sub.num_seeds == 3


def test_seeds_empty(sampler: NeighborSampler) -> None:
    seeds = np.array([], dtype=np.uint32)
    sub = sampler.sample(seeds)
    assert sub.num_seeds == 0
    assert sub.num_nodes == 0


def test_seeds_negative_i64_raises(sampler: NeighborSampler) -> None:
    seeds = np.array([0, -1, 5], dtype=np.int64)
    with pytest.raises(SamplingError, match="out of u32 range"):
        sampler.sample(seeds)


def test_seeds_overflow_i64_raises(sampler: NeighborSampler) -> None:
    seeds = np.array([0, int(np.iinfo(np.uint32).max) + 1], dtype=np.int64)
    with pytest.raises(SamplingError, match="out of u32 range"):
        sampler.sample(seeds)


IDS = [0, 5, 10]


@pytest.mark.parametrize("dtype", ["i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8"])
@pytest.mark.parametrize("step", [1, 2, -1])
def test_every_integer_width_and_stride(sampler: NeighborSampler, dtype: str, step: int) -> None:
    padded = np.zeros(len(IDS) * abs(step), dtype=dtype)
    padded[::step] = IDS
    assert sampler.sample(padded[::step]).seeds.tolist() == IDS


def test_cpu_tensor_seeds(sampler: NeighborSampler) -> None:
    torch = pytest.importorskip("torch")
    assert sampler.sample(torch.tensor(IDS)).seeds.tolist() == IDS


def test_misaligned_seeds(sampler: NeighborSampler) -> None:
    raw = np.zeros(8 * len(IDS) + 1, dtype=np.uint8)
    seeds = raw[1:].view(np.int64)
    seeds[:] = IDS
    assert sampler.sample(seeds).seeds.tolist() == IDS


@pytest.mark.parametrize("seeds", [[0, -1], [2**32], np.array([2**63], dtype=np.uint64)])
def test_out_of_u32_range_raises_the_same_way_for_every_input(
    sampler: NeighborSampler, seeds: list[int] | np.ndarray
) -> None:
    with pytest.raises(SamplingError, match="out of u32 range"):
        sampler.sample(seeds)


@pytest.mark.parametrize(
    ("seeds", "reason"),
    [
        ([0.0, 1.0], "integers, got dtype float64"),
        (np.array([True, False]), "integers, got dtype bool"),
        (np.zeros((2, 2), dtype=np.int64), "one-dimensional"),
    ],
)
def test_input_that_is_not_an_id_list_raises(
    sampler: NeighborSampler, seeds: list[float] | np.ndarray, reason: str
) -> None:
    with pytest.raises(ValueError, match=reason):
        sampler.sample(seeds)


@pytest.mark.parametrize("bad", [np.array([0.9, 1.9]), np.array([True, False])])
def test_edge_arrays_must_be_integers(bad: np.ndarray) -> None:
    good = np.array([1, 2])
    graph = DynamicGraph(4)
    with pytest.raises(ValueError, match="node ids must be integers"):
        graph.insert_edges(bad, good)
    with pytest.raises(ValueError, match="node ids must be integers"):
        DynamicGraph.from_edges(4, good, bad)
    with pytest.raises(ValueError, match="node ids must be integers"):
        HeteroGraph.from_edge_arrays({"v": 4}, [("v", "to", "v", bad, good)])
    assert graph.num_edges == 0


def test_edge_arrays_may_be_columns_of_a_uint32_matrix() -> None:
    edges = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.uint32)
    graph = DynamicGraph.from_edges(4, edges[:, 0], edges[:, 1])
    assert graph.num_edges == 3 and graph.has_edge(2, 3)
