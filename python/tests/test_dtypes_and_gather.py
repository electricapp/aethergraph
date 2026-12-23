"""Half-width feature dtypes and the batched degree gather."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from aethergraph import Graph
from aethergraph._core import AsyncFeatureStore, FeatureData, FeatureStore, save_features


class TestFeatureDtypes:
    @pytest.mark.parametrize("dtype", ["f32", "f16", "bf16"])
    def test_round_trip(self, dtype: str, temp_dir: Path) -> None:
        features = np.linspace(-8.0, 8.0, 64 * 16, dtype=np.float32).reshape(64, 16)
        path = temp_dir / f"features-{dtype}.bin"
        save_features(path, features, dtype)

        store = FeatureStore.load(path)
        assert store.num_nodes == 64
        assert store.feature_dim == 16

        got = store.get_batch(np.array([0, 31, 63], dtype=np.int64))
        # f32 is exact; the half-width formats keep ~3 decimal digits.
        tol = 0.0 if dtype == "f32" else 0.1
        np.testing.assert_allclose(got, features[[0, 31, 63]], atol=tol)

    def test_half_width_files_are_smaller(self, temp_dir: Path) -> None:
        features = np.zeros((1000, 32), dtype=np.float32)
        sizes = {}
        for dtype in ("f32", "f16", "bf16"):
            path = temp_dir / f"features-{dtype}.bin"
            save_features(path, features, dtype)
            sizes[dtype] = path.stat().st_size

        assert sizes["f16"] == sizes["bf16"]
        assert sizes["f16"] < sizes["f32"]

    def test_bf16_keeps_f32_exponent_range(self, temp_dir: Path) -> None:
        """The reason to pick bf16 over f16: no flush-to-zero, no saturation."""
        features = np.array([[1e-30, 1e30, -1e-30, -1e30]], dtype=np.float32)

        bf16_path = temp_dir / "bf16.bin"
        save_features(bf16_path, features, "bf16")
        bf16_row = FeatureStore.load(bf16_path).get_batch(np.array([0], dtype=np.int64))
        assert np.all(np.isfinite(bf16_row)), f"bf16 lost range: {bf16_row}"
        np.testing.assert_allclose(bf16_row, features, rtol=0.01)

        f16_path = temp_dir / "f16.bin"
        save_features(f16_path, features, "f16")
        f16_row = FeatureStore.load(f16_path).get_batch(np.array([0], dtype=np.int64))
        assert f16_row[0, 0] == 0.0, "f16 should flush 1e-30 to zero"
        assert np.isinf(f16_row[0, 1]), "f16 should saturate 1e30"

    def test_unknown_dtype_raises(self, temp_dir: Path) -> None:
        features = np.zeros((4, 4), dtype=np.float32)
        with pytest.raises(ValueError, match="unknown dtype"):
            save_features(temp_dir / "bad.bin", features, "float8")


class TestDegreesOf:
    def test_matches_full_degrees(self) -> None:
        rng = np.random.default_rng(0)
        num_nodes = 2000
        src = rng.integers(0, num_nodes, size=20_000, dtype=np.uint32)
        dst = rng.integers(0, num_nodes, size=20_000, dtype=np.uint32)
        graph = Graph.from_edges(num_nodes, src, dst)

        all_degrees = graph.degrees()
        # A scattered batch, plus lengths that exercise the vector tail.
        for count in (0, 1, 3, 4, 5, 17, 512):
            nodes = rng.integers(0, num_nodes, size=count, dtype=np.uint32)
            got = graph.degrees_of(nodes)
            assert got.dtype == np.uint32
            np.testing.assert_array_equal(got, all_degrees[nodes])

    def test_out_of_range_is_zero(self) -> None:
        src = np.array([0, 1, 2], dtype=np.uint32)
        dst = np.array([1, 2, 0], dtype=np.uint32)
        graph = Graph.from_edges(3, src, dst)

        nodes = np.array([0, 3, 99, 2], dtype=np.uint32)
        got = graph.degrees_of(nodes)
        assert got[1] == 0 and got[2] == 0
        assert got[0] == graph.degree(0)
        assert got[3] == graph.degree(2)


IDS = [3, 0, 3, 17]


@pytest.mark.parametrize(
    "nodes",
    [
        IDS,
        np.array(IDS, dtype=np.uint32),
        np.array(IDS, dtype=np.int64),
        np.repeat(np.array(IDS, dtype=np.int32), 2)[::2],
    ],
    ids=["list", "uint32", "int64", "strided int32"],
)
def test_get_batch_takes_any_integer_ids(tmp_path: Path, nodes: object) -> None:
    rows = np.random.default_rng(0).random((20, 5), dtype=np.float32)
    path = tmp_path / "f.bin"
    save_features(path, rows)
    store = FeatureStore.load(path)
    np.testing.assert_array_equal(store.get_batch(nodes), rows[IDS])  # type: ignore[arg-type]

    async def from_async_store() -> np.ndarray:
        return await (await AsyncFeatureStore.load(path)).get_batch(nodes)  # type: ignore[arg-type]

    np.testing.assert_array_equal(asyncio.run(from_async_store()), rows[IDS])


@pytest.mark.parametrize(
    "bad", [[20], [-1], np.array([0.5]), np.array([True]), np.zeros((2, 2), int)]
)
def test_get_batch_rejects_what_is_not_a_node(tmp_path: Path, bad: object) -> None:
    path = tmp_path / "f.bin"
    save_features(path, np.zeros((20, 5), dtype=np.float32))
    with pytest.raises(ValueError):
        FeatureStore.load(path).get_batch(bad)  # type: ignore[arg-type]


def test_views_are_read_only(tmp_path: Path) -> None:
    path = tmp_path / "f.bin"
    save_features(path, np.ones((4, 3), dtype=np.float32))
    store = FeatureStore.load(path)
    for view in (store.get(1), store.features()):
        assert not view.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            view[...] = 0


@pytest.mark.parametrize("writer", ["save_features", "FeatureData.save"])
def test_saving_lets_other_threads_run(tmp_path: Path, writer: str) -> None:
    """A write takes far longer than a tick; none can happen under the GIL."""
    rows = np.ones((250_000, 128), dtype=np.float32)
    data = FeatureData(250_000, 128)
    ticks: list[float] = []
    done = threading.Event()

    def tick() -> None:
        while not done.wait(0.001):
            ticks.append(time.perf_counter())

    ticker = threading.Thread(target=tick)
    ticker.start()
    # save_features copies its input before it lets go of the GIL.
    start = time.perf_counter()
    if writer == "save_features":
        save_features(tmp_path / "f.bin", rows)
    else:
        data.save(tmp_path / "f.bin")
    end = time.perf_counter()
    done.set()
    ticker.join()
    assert sum(start < t < end for t in ticks) >= 5


@pytest.mark.skipif(not hasattr(FeatureStore, "load_paged"), reason="Linux only")
def test_load_paged_wants_one_degree_per_node(tmp_path: Path) -> None:
    path = tmp_path / "f.bin"
    save_features(path, np.ones((40, 8), dtype=np.float32))
    with pytest.raises(ValueError, match="39 entries, the store has 40 nodes"):
        FeatureStore.load_paged(path, 4, np.ones(39, dtype=np.uint32))
