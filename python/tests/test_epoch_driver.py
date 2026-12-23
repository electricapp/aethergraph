"""The epoch driver both neighbor loaders share: collate thread, in-flight
window, DataLoader workers, argument parsing, and the RDMA pipeline's lifetime.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from aethergraph import DynamicGraph, Graph, HeteroGraph, _core
from aethergraph._core import NeighborLoader as CoreLoader

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from aethergraph.pytorch import HeteroNeighborLoader, NeighborLoader
from aethergraph.pytorch import _rdma as rdma
from aethergraph.pytorch import loader as loader_module
from aethergraph.pytorch._base import make_batch_getter

NODES = 500


@pytest.fixture(scope="module")
def graph() -> Graph:
    rng = np.random.default_rng(3)
    src, dst = rng.integers(0, NODES, (2, 6000)).astype(np.uint32)
    return Graph.from_edges(NODES, src, dst)


@pytest.fixture(scope="module")
def hetero_graph() -> HeteroGraph:
    rng = np.random.default_rng(3)
    votes = rng.integers(0, NODES, (2, 3000))
    return HeteroGraph.from_edge_arrays(
        {"user": NODES, "post": NODES},
        [("user", "votes", "post", *votes), ("post", "rev_votes", "user", votes[1], votes[0])],
    )


# -- Collate thread ----------------------------------------------------------


def test_features_are_gathered_ahead_of_the_consumer(
    graph: Graph, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gather runs on the collate thread, before the batch is asked for."""
    features = np.random.default_rng(0).random((NODES, 8), dtype=np.float32)
    gathered_on: list[str] = []
    gather = torch.index_select

    def spy(*args: Any, **kwargs: Any) -> torch.Tensor:
        gathered_on.append(threading.current_thread().name)
        return gather(*args, **kwargs)

    monkeypatch.setattr(torch, "index_select", spy)
    loader = NeighborLoader(
        graph, [4, 2], input_nodes=np.arange(320), batch_size=32, features=features, seed=1
    )
    batches = iter(loader)
    first = next(batches)
    deadline = time.monotonic() + 10
    while len(gathered_on) < 1 + loader.prefetch_factor and time.monotonic() < deadline:
        time.sleep(0.005)
    assert len(gathered_on) == 1 + loader.prefetch_factor
    assert all(name.startswith("aethergraph-collate") for name in gathered_on)
    for batch in (first, *batches):
        assert torch.equal(batch.x, torch.from_numpy(features)[batch.n_id])
    assert loader.metrics.batches_processed == 10


def test_transform_runs_on_the_consumer_thread(graph: Graph) -> None:
    seen: set[int] = set()

    def transform(data: Any) -> Any:
        seen.add(threading.get_ident())
        return data

    list(NeighborLoader(graph, [2], batch_size=100, transform=transform))
    assert seen == {threading.get_ident()}


def test_breaking_out_stops_the_collate_thread(graph: Graph) -> None:
    batches = iter(NeighborLoader(graph, [4, 2], batch_size=8, num_workers=4))
    next(batches)
    batches.close()  # type: ignore[attr-defined]
    assert not [t for t in threading.enumerate() if t.name.startswith("aethergraph-collate")]


def test_collate_errors_reach_the_consumer(graph: Graph, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: Any) -> Any:
        raise MemoryError("no room for the batch")

    loader = NeighborLoader(graph, [2], batch_size=50)
    monkeypatch.setattr(loader, "_to_data", broken)
    with pytest.raises(MemoryError, match="no room"):
        list(loader)


class _IdleBackend:
    """Accepts submissions and delivers nothing until shut down."""

    def __init__(self, *_: Any, **__: Any) -> None:
        self.submitted = 0
        self.stopped = threading.Event()

    def submit(self, *_: Any) -> None:
        self.submitted += 1

    def next_batch(self) -> None:
        self.stopped.wait(10)

    def shutdown(self) -> None:
        self.stopped.set()


@pytest.mark.parametrize(("workers", "expected"), [(0, 3), (1, 3), (4, 6), (16, 18)])
def test_window_gives_every_sampler_thread_a_batch(
    graph: Graph, monkeypatch: pytest.MonkeyPatch, workers: int, expected: int
) -> None:
    opened: list[_IdleBackend] = []

    def open_backend(*args: Any) -> _IdleBackend:
        opened.append(_IdleBackend(*args))
        return opened[-1]

    monkeypatch.setattr(loader_module, "RustNeighborLoader", open_backend)
    loader = NeighborLoader(graph, [2], batch_size=4, num_workers=workers, prefetch_factor=3)
    stopper = threading.Timer(0.2, lambda: opened[0].shutdown())
    stopper.start()
    with pytest.raises(RuntimeError, match="stopped early"):
        next(iter(loader))
    assert opened[0].submitted == expected


# -- torch DataLoader workers ------------------------------------------------


# The graph cannot be pickled, so the workers have to be forked.
@pytest.mark.filterwarnings("ignore:.*multi-threaded.*:DeprecationWarning")
@pytest.mark.parametrize("shuffle", [False, True])
def test_dataloader_workers_split_the_epoch(graph: Graph, shuffle: bool) -> None:
    """Every input row appears once, and unshuffled batches stay in order."""
    from torch.utils.data import DataLoader

    inputs = np.arange(100, 300)
    loader = NeighborLoader(graph, [3], input_nodes=inputs, batch_size=16, shuffle=shuffle, seed=5)
    data_loader = DataLoader(loader, batch_size=None, num_workers=3, multiprocessing_context="fork")
    torch.manual_seed(0)
    epochs = [[i for b in data_loader for i in b.input_id.tolist()] for _ in range(2)]
    for epoch in epochs:
        assert sorted(epoch) == list(range(200))
    if shuffle:
        assert epochs[0] != epochs[1]
        torch.manual_seed(0)
        assert [i for b in data_loader for i in b.input_id.tolist()] == epochs[0]
    else:
        assert epochs[0] == list(range(200))


# -- Argument parsing --------------------------------------------------------


@pytest.mark.parametrize(
    ("argument", "value"),
    [("batch_size", 0), ("batch_size", -8), ("prefetch_factor", 0), ("num_workers", -1)],
)
def test_counts_are_checked_at_construction(
    graph: Graph, hetero_graph: HeteroGraph, argument: str, value: int
) -> None:
    options: dict[str, Any] = {argument: value}
    with pytest.raises(ValueError, match=argument):
        NeighborLoader(graph, [2], **options)
    with pytest.raises(ValueError, match=argument):
        HeteroNeighborLoader(
            hetero_graph, {("post", "rev_votes", "user"): [2]}, ("user", None), **options
        )


def test_missing_edge_data_is_reported_at_construction(graph: Graph) -> None:
    with pytest.raises(ValueError, match="weights"):
        NeighborLoader(graph, [2], weighted=True)
    with pytest.raises(ValueError, match="timestamps"):
        NeighborLoader(graph, [2], temporal_strategy="last")


def test_hetero_seed_type_needs_a_sampled_incoming_edge_type(hetero_graph: HeteroGraph) -> None:
    out_only = {("user", "votes", "post"): [5, 5]}
    with pytest.raises(ValueError, match=r"seed type 'user'.*rev_votes"):
        HeteroNeighborLoader(hetero_graph, out_only, ("user", None))
    with pytest.raises(ValueError, match="seed type 'user'"):
        HeteroNeighborLoader(
            hetero_graph, {**out_only, ("post", "rev_votes", "user"): [0, 5]}, ("user", None)
        )


def test_hetero_unknown_edge_type_is_reported_at_construction(hetero_graph: HeteroGraph) -> None:
    from aethergraph import SamplingError

    with pytest.raises(SamplingError, match="unknown edge type"):
        HeteroNeighborLoader(hetero_graph, {("post", "nope", "user"): [2]}, ("user", None))


@pytest.mark.parametrize("num_nodes", [1, 97, 3_037_000_507, 2**32 - 5])
def test_strided_shuffle_is_exact_at_any_node_count(num_nodes: int) -> None:
    """Positions match arbitrary-precision arithmetic up to the u32 ID limit."""
    batch = 64
    get = make_batch_getter(None, num_nodes, batch, True, np.random.default_rng(1))
    probe = np.random.default_rng(1)
    offset = int(probe.integers(0, num_nodes))
    first, second = (get(0).seeds[:2].tolist() + [offset, offset])[:2]
    stride = (second - first) % num_nodes
    last = (num_nodes - 1) // batch
    for idx in {0, last // 2, last}:
        start = idx * batch
        end = min(start + batch, num_nodes)
        want = [(offset + pos * stride) % num_nodes for pos in range(start, end)]
        assert get(idx).seeds.tolist() == want
        assert get(idx).seeds.dtype == np.int64


# -- RDMA feature source -----------------------------------------------------


def _fake_nic(root: Path, name: str, link_layer: str, gids: dict[int, str]) -> None:
    port = root / name / "ports" / "1"
    (port / "gids").mkdir(parents=True)
    (port / "link_layer").write_text(link_layer + "\n")
    for index in range(4):
        gid = gids.get(index, "0000:0000:0000:0000:0000:0000:0000:0000")
        (port / "gids" / str(index)).write_text(gid + "\n")


LINK_LOCAL = "fe80:0000:0000:0000:0e42:a1ff:fe00:0001"
IPV4 = "0000:0000:0000:0000:0000:ffff:0a00:0001"


def test_gid_index_must_be_routable_on_roce(tmp_path: Path) -> None:
    _fake_nic(tmp_path, "mlx5_0", "Ethernet", {0: LINK_LOCAL, 1: LINK_LOCAL, 2: IPV4, 3: IPV4})
    rdma.check_gid_index(3, tmp_path)
    with pytest.raises(ValueError, match=r"gid_index=1 is not a routable GID.*mlx5_0: 3"):
        rdma.check_gid_index(1, tmp_path)
    with pytest.raises(ValueError, match="0..=255"):
        rdma.check_gid_index(256, tmp_path)


def test_gid_index_is_not_checked_on_infiniband(tmp_path: Path) -> None:
    _fake_nic(tmp_path, "ib0", "InfiniBand", {0: LINK_LOCAL})
    rdma.check_gid_index(0, tmp_path)
    rdma.check_gid_index(1, tmp_path / "absent")


@pytest.mark.parametrize("fanout", [[15, 1], [1, 1], [10, 1, 1], [15, 0], [4, 4]])
def test_rdma_buffer_bound_holds_and_stops_at_the_graph(graph: Graph, fanout: list[int]) -> None:
    from aethergraph import Sampler, SamplingConfig

    sampler = Sampler(graph, SamplingConfig(num_neighbors=fanout, seed=0))
    bound = rdma.max_batch_nodes(16, fanout, NODES, disjoint=False)
    assert bound <= NODES
    isolated = Sampler(graph, SamplingConfig(num_neighbors=fanout, seed=0, disjoint=True))
    isolated_bound = rdma.max_batch_nodes(16, fanout, NODES, disjoint=True)
    for start in range(0, NODES - 16, 16):
        seeds = np.arange(start, start + 16)
        assert sampler.sample(seeds).num_nodes <= bound
        assert isolated.sample(seeds).num_nodes <= isolated_bound
    assert rdma.max_batch_nodes(1024, [-1], NODES, disjoint=False) == NODES


class _FakeConnection:
    """Stands in for `_core.RdmaFeatures`: each node's row is its own ID."""

    opened: ClassVar[list[_FakeConnection]] = []

    def __init__(
        self, server_addr: str, gpu_id: int, *, max_batch_nodes: int, gid_index: int
    ) -> None:
        self.arguments = (server_addr, gpu_id, max_batch_nodes, gid_index)
        self.broken = False
        self.opened.append(self)


class _FakeRdmaLoader:
    """The real CPU pipeline behind the RDMA entry points, delivering rows as
    a DLPack capsule and refusing the host-memory calls as they do."""

    def __init__(
        self,
        graph: Graph,
        config: Any,
        features: _FakeConnection,
        prefetch_depth: int,
        sampler_threads: int,
    ) -> None:
        self.features = features
        self.inner = CoreLoader(graph, config, prefetch_depth, sampler_threads)
        self.submit = self.inner.submit
        self.shutdown = self.inner.shutdown

    def next_batch(self) -> Any:
        raise RuntimeError("this loader's features are in VRAM; use next_batch_gpu()")

    def next_batch_gpu(self) -> Any:
        if self.features.broken:
            raise RuntimeError("RDMA gather failed")
        got = self.inner.next_batch()
        if got is None:
            return None
        rows = torch.from_numpy(got[1].nodes).float().unsqueeze(1)
        return got[0], got[1], torch.utils.dlpack.to_dlpack(rows)


@pytest.fixture
def connections(monkeypatch: pytest.MonkeyPatch) -> list[_FakeConnection]:
    class _Entry:
        with_rdma = _FakeRdmaLoader

    monkeypatch.setattr(rdma, "HAS_GPUDIRECT", True)
    monkeypatch.setattr(rdma, "check_gid_index", lambda _index: None)
    monkeypatch.setattr(_core, "RdmaFeatures", _FakeConnection, raising=False)
    monkeypatch.setattr(loader_module, "RustNeighborLoader", _Entry)
    monkeypatch.setattr(_FakeConnection, "opened", [])
    return _FakeConnection.opened


def _rdma_epoch(loader: NeighborLoader, limit: int | None = None) -> list[int]:
    seen: list[int] = []
    for i, batch in enumerate(loader):
        assert torch.equal(batch.x[:, 0], batch.n_id.float())
        seen += batch.input_id.tolist()
        if i + 1 == limit:
            break
    return seen


def test_rdma_connection_outlives_the_epoch(
    graph: Graph, connections: list[_FakeConnection]
) -> None:
    loader = NeighborLoader(
        graph,
        [3],
        input_nodes=np.arange(96),
        batch_size=16,
        shuffle=False,
        seed=2,
        feature_source="rdma://10.0.0.1:9999",
        gpu_id=1,
        gid_index=3,
    )
    assert _rdma_epoch(loader) == list(range(96))
    assert _rdma_epoch(loader, limit=2) == list(range(32))
    assert _rdma_epoch(loader) == list(range(96))
    (connection,) = connections
    assert connection.arguments == ("10.0.0.1:9999", 1, 16 * 4, 3)


def test_rdma_connection_serves_every_snapshot_of_a_dynamic_graph(
    connections: list[_FakeConnection],
) -> None:
    dynamic = DynamicGraph.from_edges(NODES, np.arange(9), np.arange(1, 10))
    loader = NeighborLoader(dynamic, [3], batch_size=100, feature_source="rdma://10.0.0.1:9999")
    assert len(_rdma_epoch(loader)) == NODES
    dynamic.insert_edge(0, 40)
    assert len(_rdma_epoch(loader)) == NODES
    assert loader.graph.num_edges == 10
    assert len(connections) == 1


def test_rdma_buffers_for_temporal_batches_count_every_seed_apart(
    connections: list[_FakeConnection],
) -> None:
    src, dst = np.random.default_rng(0).integers(0, 50, (2, 400))
    graph = Graph.from_edges(50, src, dst, timestamps=np.arange(400.0))
    loader = NeighborLoader(
        graph,
        [3, 2],
        batch_size=25,
        temporal_strategy="last",
        feature_source="rdma://10.0.0.1:9999",
    )
    largest = max(batch.num_nodes for batch in loader)
    assert 50 < largest <= connections[0].arguments[2] == 25 * 12


def test_a_failed_rdma_connection_is_replaced(
    graph: Graph, connections: list[_FakeConnection]
) -> None:
    loader = NeighborLoader(
        graph, [3], batch_size=20, feature_source="rdma://10.0.0.1:9999", seed=1
    )
    batches = iter(loader)
    next(batches)
    connections[0].broken = True
    with pytest.raises(RuntimeError, match="gather failed"):
        list(batches)
    assert len(list(loader)) == len(loader)
    assert len(connections) == 2
