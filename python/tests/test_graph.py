"""
Tests for the Graph class.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from aethergraph import Graph, GraphLoadError


class TestGraphCreation:
    """Test graph creation methods."""

    def test_from_edges_basic(self) -> None:
        """Create a simple graph from edge arrays."""
        src = np.array([0, 0, 1, 2], dtype=np.uint32)
        dst = np.array([1, 2, 2, 0], dtype=np.uint32)
        graph = Graph.from_edges(3, src, dst)

        assert graph.num_nodes == 3
        assert graph.num_edges == 4

    def test_from_edges_empty(self) -> None:
        """Create a graph with no edges."""
        src = np.array([], dtype=np.uint32)
        dst = np.array([], dtype=np.uint32)
        graph = Graph.from_edges(10, src, dst)

        assert graph.num_nodes == 10
        assert graph.num_edges == 0

    @pytest.mark.parametrize("dtype", ["i4", "u4", "i8"])
    def test_from_edges_takes_any_integer_ids(self, dtype: str) -> None:
        """Integer arrays of any width and stride, but no floats or bools."""
        edges = np.array([[0, 1], [1, 2], [2, 0]], dtype=dtype)
        graph = Graph.from_edges(3, edges[:, 0], edges[:, 1])
        assert [graph.neighbors(i).tolist() for i in range(3)] == [[1], [2], [0]]
        assert graph.degrees_of(np.array([2, 0], dtype=dtype)).tolist() == [1, 1]
        assert graph.permute(np.array([2, 1, 0], dtype=dtype)).num_edges == 3

    @pytest.mark.parametrize("bad", [np.array([0.0, 1.0]), np.array([True, False]), [-1, 0]])
    def test_from_edges_rejects_what_is_not_an_id(self, bad: object) -> None:
        with pytest.raises(ValueError, match="node id"):
            Graph.from_edges(3, bad, np.array([0, 1]))  # type: ignore[arg-type]

    def test_from_edges_list_input(self) -> None:
        """Python lists should work as edge input."""
        src = [0, 1, 2]
        dst = [1, 2, 0]
        graph = Graph.from_edges(3, np.array(src, dtype=np.uint32), np.array(dst, dtype=np.uint32))

        assert graph.num_edges == 3

    def test_core_from_edges_rejects_length_mismatch(self) -> None:
        """Low-level binding should reject mismatched src/dst lengths."""
        from aethergraph._core import CsrGraph

        src = np.array([0, 1, 2], dtype=np.uint32)
        dst = np.array([1, 2], dtype=np.uint32)
        with pytest.raises(ValueError, match="same length"):
            CsrGraph.from_edges(3, src, dst)


class TestGraphPersistence:
    """Test save/load functionality."""

    def test_save_and_load(self, small_graph: Graph, temp_dir: Path) -> None:
        """Save and reload a graph."""
        path = temp_dir / "test_graph.bin"
        small_graph.save(path)

        loaded = Graph.load(path)
        assert loaded.num_nodes == small_graph.num_nodes
        assert loaded.num_edges == small_graph.num_edges

    def test_load_explicit_storage_modes(self, small_graph: Graph, temp_dir: Path) -> None:
        """Load using explicit storage modes via the unified `load(storage=...)` API."""
        path = temp_dir / "test_graph_modes.bin"
        small_graph.save(path)

        mmap_graph = Graph.load(path, storage="mmap", validation="offsets_only")
        owned_graph = Graph.load(path, storage="owned", validation="full")

        assert mmap_graph.num_nodes == small_graph.num_nodes
        assert mmap_graph.num_edges == small_graph.num_edges
        assert owned_graph.num_nodes == small_graph.num_nodes
        assert owned_graph.num_edges == small_graph.num_edges

    def test_compressed_round_trip(self, small_graph: Graph, temp_dir: Path) -> None:
        """A compressed save reloads to an identical graph, smaller on disk."""
        flat = temp_dir / "flat.bin"
        packed = temp_dir / "packed.bin"
        small_graph.save(flat)
        small_graph.save(packed, compressed=True)

        loaded = Graph.load(packed)
        assert loaded.num_nodes == small_graph.num_nodes
        assert loaded.num_edges == small_graph.num_edges
        for node in range(small_graph.num_nodes):
            np.testing.assert_array_equal(loaded.neighbors(node), small_graph.neighbors(node))

        assert packed.stat().st_size < flat.stat().st_size

    def test_compressed_rejects_mmap_storage(self, small_graph: Graph, temp_dir: Path) -> None:
        """Compressed files decode into owned arrays, so mmap storage is refused."""
        path = temp_dir / "packed_mmap.bin"
        small_graph.save(path, compressed=True)

        with pytest.raises(Exception, match="compressed"):
            Graph.load(path, storage="mmap")

        owned = Graph.load(path, storage="owned")
        assert owned.num_edges == small_graph.num_edges

    @pytest.mark.parametrize("validation", ["header_only", "offsets_only", "full"])
    def test_auto_storage_reads_both_formats_at_every_validation(
        self,
        small_graph: Graph,
        temp_dir: Path,
        validation: Literal["header_only", "offsets_only", "full"],
    ) -> None:
        for compressed in (False, True):
            path = temp_dir / f"auto_{compressed}.bin"
            small_graph.save(path, compressed=compressed)
            loaded = Graph.load(path, validation=validation)
            np.testing.assert_array_equal(loaded.degrees(), small_graph.degrees())
            assert Graph.file_shape(path) == (small_graph.num_nodes, small_graph.num_edges)

    def test_load_error_names_the_cause(self, temp_dir: Path) -> None:
        with pytest.raises(GraphLoadError, match="No such file"):
            Graph.load(temp_dir / "absent.bin")
        with pytest.raises(GraphLoadError, match="No such file"):
            Graph.file_shape(temp_dir / "absent.bin")

    def test_invalid_validation_mode(self, small_graph: Graph, temp_dir: Path) -> None:
        """Invalid validation mode should raise ValueError."""
        path = temp_dir / "test_graph_invalid_validation.bin"
        small_graph.save(path)

        with pytest.raises(ValueError, match="Invalid validation mode"):
            Graph.load(path, validation="bad_mode")

    def test_mode_strings_are_exact(self, small_graph: Graph, temp_dir: Path) -> None:
        """Storage and validation take the exact lowercase names the stub
        declares; other spellings are rejected, not normalized."""
        path = temp_dir / "exact_modes.bin"
        small_graph.save(path)

        with pytest.raises(ValueError, match="Invalid storage mode"):
            Graph.load(path, storage="MMAP")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Invalid validation mode"):
            Graph.load(path, validation="Full")  # type: ignore[arg-type]

    def test_load_nonexistent_file(self, temp_dir: Path) -> None:
        """Loading non-existent file should raise GraphLoadError."""
        with pytest.raises(GraphLoadError):
            Graph.load(temp_dir / "nonexistent.bin")


class TestGraphStructure:
    """Test graph structure queries."""

    def test_degree(self, small_graph: Graph) -> None:
        """Test degree queries."""
        for node in range(min(10, small_graph.num_nodes)):
            degree = small_graph.degree(node)
            neighbors = small_graph.neighbors(node)
            assert degree == len(neighbors)

    def test_neighbors(self, small_graph: Graph) -> None:
        """Test neighbor queries."""
        neighbors = small_graph.neighbors(0)
        assert isinstance(neighbors, np.ndarray)
        assert neighbors.dtype == np.uint32

    def test_batch_neighbors(self, small_graph: Graph) -> None:
        """Test batch neighbor queries."""
        nodes = [0, 1, 2, 3, 4]
        batch_result = small_graph.batch_neighbors(nodes)

        assert len(batch_result) == len(nodes)
        for i, node in enumerate(nodes):
            expected = small_graph.neighbors(node)
            np.testing.assert_array_equal(batch_result[i], expected)

    def test_stats(self, small_graph: Graph) -> None:
        """Test stats method."""
        stats = small_graph.stats()

        assert "num_nodes" in stats
        assert "num_edges" in stats
        assert "max_degree" in stats
        assert "avg_degree" in stats
        assert stats["num_nodes"] == small_graph.num_nodes
        assert stats["num_edges"] == small_graph.num_edges


# Feature handling lives on the loader, not the graph — see
# `tests/test_loader.py` for the constructor-arg shape.


class TestGraphRepr:
    """Test string representations."""

    def test_repr(self, small_graph: Graph) -> None:
        """Test __repr__."""
        r = repr(small_graph)
        assert "Graph" in r
        assert str(small_graph.num_nodes) in r

    def test_str(self, small_graph: Graph) -> None:
        """Test __str__."""
        s = str(small_graph)
        assert "nodes" in s
        assert "edges" in s

    def test_len(self, small_graph: Graph) -> None:
        """Test len(graph)."""
        assert len(small_graph) == small_graph.num_nodes


class TestOffsetsOnlyCorruptDst:
    """OffsetsOnly loads skip edge-body validation; sampling must skip OOB dsts."""

    def test_sample_skips_corrupt_destination(self, small_graph: Graph, temp_dir: Path) -> None:
        import struct

        from aethergraph.sampler import NeighborSampler, SamplingConfig

        path = temp_dir / "corrupt_dst.bin"
        small_graph.save(path)

        blob = bytearray(path.read_bytes())
        num_nodes = small_graph.num_nodes
        offsets_start = 32
        edges_start = offsets_start + (num_nodes + 1) * 8
        # Corrupt every outgoing edge of node 0 so the sampler must hit them.
        off0 = struct.unpack_from("<Q", blob, offsets_start)[0]
        off1 = struct.unpack_from("<Q", blob, offsets_start + 8)[0]
        assert off1 > off0, "fixture node 0 must have outgoing edges"
        for i in range(off0, off1):
            struct.pack_into("<I", blob, edges_start + i * 4, num_nodes + 999)
        path.write_bytes(blob)

        loaded = Graph.load(path, storage="mmap", validation="offsets_only")
        sampler = NeighborSampler(loaded, SamplingConfig(num_neighbors=[32], seed=1, replace=False))
        sub = sampler.sample(np.array([0], dtype=np.int64))
        assert all(0 <= int(n) < num_nodes for n in sub.nodes)
        assert sub.num_edges == 0
        assert list(sub.nodes) == [0]


def _two_cliques() -> Graph:
    pairs = [
        (i, j)
        for base in (0, 4)
        for i in range(base, base + 4)
        for j in range(base, base + 4)
        if i != j
    ]
    pairs += [(3, 4), (4, 3)]
    src = np.array([p[0] for p in pairs], dtype=np.uint32)
    dst = np.array([p[1] for p in pairs], dtype=np.uint32)
    return Graph.from_edges(8, src, dst)


class TestReorder:
    """Rabbit Order and permutation through the Python API."""

    def test_rabbit_separates_communities(self) -> None:
        graph = _two_cliques()
        parts = graph.rabbit_partitions()
        assert len(set(parts[:4].tolist())) == 1
        assert len(set(parts[4:].tolist())) == 1
        assert parts[0] != parts[4]

        perm = graph.reorder_rabbit()
        assert sorted(perm.tolist()) == list(range(8))
        np.testing.assert_array_equal(perm, graph.reorder_rabbit())

        both_perm, both_parts = graph.reorder_rabbit_with_partitions()
        np.testing.assert_array_equal(both_perm, perm)
        np.testing.assert_array_equal(both_parts, parts)

        reordered = graph.permute(perm)
        assert reordered.num_edges == graph.num_edges

    def test_rebuilds_refuse_a_corrupt_header_only_graph(self, temp_dir: Path) -> None:
        """A header-only load does not check offsets; rebuilding such a graph
        must raise rather than trust them."""
        import struct

        src = np.zeros(12, dtype=np.uint32)
        src[4:8] = 1
        src[8:] = 2
        graph = Graph.from_edges(3, src, np.zeros(12, dtype=np.uint32))
        path = temp_dir / "corrupt_offsets.bin"
        graph.save(path)
        blob = bytearray(path.read_bytes())
        struct.pack_into("<Q", blob, 32 + 2 * 8, 0)  # offsets [0, 4, 0, 12]
        path.write_bytes(blob)

        loaded = Graph.load(path, storage="mmap", validation="header_only")
        with pytest.raises(GraphLoadError, match="monotonic"):
            loaded.permute(np.arange(3, dtype=np.uint32))
        with pytest.raises(GraphLoadError):
            loaded.reorder_rabbit()


class TestEdgeOrder:
    """Per-edge data given in input order stays with its edge."""

    SRC = np.array([2, 0, 1, 0], dtype=np.uint32)
    DST = np.array([1, 2, 0, 1], dtype=np.uint32)

    def test_timestamps_follow_their_edges_and_survive_saving(self, temp_dir: Path) -> None:
        """Sampling before t=2.5 sees only the input edges older than that."""
        from aethergraph.sampler import NeighborSampler, SamplingConfig

        times = np.array([1.0, 2.0, 3.0, 4.0])
        graph = Graph.from_edges(3, self.SRC, self.DST, timestamps=times)
        for compressed in (False, True):
            path = temp_dir / "timed.bin"
            graph.save(path, compressed=compressed)
            loaded = Graph.load(path)
            assert loaded.has_timestamps
            config = SamplingConfig(num_neighbors=[5], temporal_strategy="uniform", seed=0)
            sub = NeighborSampler(loaded, config).sample(
                np.array([0, 1, 2], dtype=np.int64), input_times=np.full(3, 2.5)
            )
            old = {(int(s), int(d)) for s, d, t in zip(self.SRC, self.DST, times) if t < 2.5}
            # Row 0 of edge_index is the sampled neighbor, row 1 the source.
            assert set(zip(*sub.edge_index[::-1].tolist(), strict=True)) == old

    def test_order_maps_sampled_edges_to_input_rows(self) -> None:
        from aethergraph.sampler import NeighborSampler, SamplingConfig

        rng = np.random.default_rng(0)
        src = rng.integers(0, 50, 2000).astype(np.uint32)
        dst = rng.integers(0, 50, 2000).astype(np.uint32)
        graph, order = Graph.from_edges_with_order(50, src, dst)
        assert order.dtype == np.int64
        assert sorted(order.tolist()) == list(range(2000))
        sub = NeighborSampler(graph, SamplingConfig(num_neighbors=[4, 4], seed=1)).sample(
            np.arange(10, dtype=np.int64)
        )
        rows = order[sub.edge_ids]
        np.testing.assert_array_equal(src[rows], sub.edge_index[1])
        np.testing.assert_array_equal(dst[rows], sub.edge_index[0])

    def test_bad_edge_columns_are_refused(self) -> None:
        for bad in (np.nan, np.inf, -1.0):
            weights = np.array([1.0, bad, 1.0, 1.0], dtype=np.float32)
            with pytest.raises(GraphLoadError, match="edge 1"):
                Graph.from_edges(3, self.SRC, self.DST, weights)
        with pytest.raises(GraphLoadError, match="NaN"):
            Graph.from_edges(3, self.SRC, self.DST, timestamps=np.full(4, np.nan))
        graph = Graph.from_edges(3, self.SRC, self.DST)
        with pytest.raises(ValueError, match="NaN"):
            graph.set_timestamps(np.full(4, np.nan))


class TestNodeRange:
    """Nodes past the end are errors, not empty rows."""

    def test_out_of_range_nodes_raise(self) -> None:
        graph = Graph.from_edges(2, np.array([0], np.uint32), np.array([1], np.uint32))
        for call in (graph.degree, graph.neighbors, graph.neighbor_weights):
            with pytest.raises(ValueError, match="node 2 out of range"):
                call(2)
        with pytest.raises(ValueError, match="node 9 out of range"):
            graph.batch_neighbors([0, 9])
        with pytest.raises(IndexError, match="node 2 out of range"):
            graph[2]
        assert graph.degrees_of(np.array([0, 9], np.uint32)).tolist() == [1, 0]

    def test_iteration_stops_at_the_last_node(self) -> None:
        graph = Graph.from_edges(3, np.array([0, 0], np.uint32), np.array([1, 2], np.uint32))
        assert [row.tolist() for row in graph] == [[1, 2], [], []]


class TestEdgeText:
    def test_reads_a_file_and_reports_every_bad_line(self, temp_dir: Path) -> None:
        path = temp_dir / "edges.txt"
        path.write_text("# comment\n0 1\n2 0 extra\n")
        graph = Graph.from_edge_text(path, 3)
        assert [row.tolist() for row in graph] == [[1], [], [0]]

        path.write_text("0,1\n0,7\n-1,0\n")
        with pytest.raises(ValueError) as caught:
            Graph.from_edge_text(path, 3, delimiter="comma")
        assert caught.value.args == (
            "destination node 7 exceeds num_nodes 3 at line 2",
            "negative source node -1 at line 3",
        )
        with pytest.raises(ValueError, match="delimiter"):
            Graph.from_edge_text(path, 3, delimiter="::")
        with pytest.raises(FileNotFoundError):
            Graph.from_edge_text(temp_dir / "absent.txt", 3)
