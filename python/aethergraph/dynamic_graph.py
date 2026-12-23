"""Lock-free dynamic graph for live GNN training.

This module provides a Pythonic wrapper around the Rust DynamicGraph,
which uses C-tree neighbor lists with arena allocation for zero-alloc
reads and lock-free concurrent access.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from aethergraph._core import DynamicGraph as _DynamicGraph

if TYPE_CHECKING:
    from aethergraph._core import GraphSnapshot
    from aethergraph.graph import Graph


class DynamicGraph:
    """Lock-free dynamic graph with C-tree neighbor lists.

    Supports concurrent edge inserts and neighbor reads for live
    GNN training on evolving graphs (e.g., Reddit's social graph).

    Each vertex's neighbor list is a balanced tree of sorted,
    cache-line-sized chunks. 90% of nodes (degree < 15) fit in a
    single chunk -- one cache line read, identical cost to static CSR.

    Attributes:
        _inner: The underlying Rust DynamicGraph instance.

    Example:
        >>> g = DynamicGraph(num_vertices=1_000_000, arena_mb=512)
        >>> g.insert_edge(0, 42)
        True
        >>> g.degree(0)
        1
        >>> g.neighbors(0)
        array([42])
    """

    _inner: _DynamicGraph

    def __init__(self, num_vertices: int, arena_mb: int = 256) -> None:
        """Create an empty dynamic graph.

        Args:
            num_vertices: Number of vertices (fixed at construction).
            arena_mb: Arena capacity in megabytes (max 32768). Superseded
                nodes are recycled once no reader or snapshot can observe
                them, so steady-state usage tracks live edges plus a
                bounded recycling lag.

        Raises:
            ValueError: ``num_vertices`` exceeds the uint32 id range, or
                ``arena_mb`` is outside 1..32768.
        """
        self._inner = _DynamicGraph(num_vertices=num_vertices, arena_mb=arena_mb)

    @classmethod
    def open_with_wal(
        cls,
        path: str | os.PathLike[str],
        num_vertices: int,
        arena_mb: int = 256,
    ) -> DynamicGraph:
        """Open a DynamicGraph backed by an append-only write-ahead log.

        Existing records at ``path`` are replayed before this returns; if a
        crash left an unfinished commit at the end, it is cut off. Every
        subsequent ``insert_edge*`` call appends to the log and returns once
        its edges are durable.

        Args:
            path: WAL file path. Created if it does not exist.
            num_vertices: Number of vertices (fixed at construction).
            arena_mb: Arena capacity in megabytes.

        Returns:
            DynamicGraph holding every replayed edge. Replay is one commit,
            so ``current_epoch`` is 1, or 0 if there was nothing to replay.

        Raises:
            OSError: I/O failure opening, reading, or writing the WAL, or
                another writer has it open.
            ValueError: File exists but is not a valid AetherGraph WAL, or
                a replayed record exceeds ``num_vertices``.
            RuntimeError: Records that were already durable are damaged (the
                file is left as it is), or the arena filled up during replay.
        """
        obj = cls.__new__(cls)
        obj._inner = _DynamicGraph.open_with_wal(path, num_vertices, arena_mb)
        return obj

    @property
    def current_epoch(self) -> int:
        """Monotonic version counter — advances on every successful writer
        commit. Pin before a multi-source read to coordinate consistency
        with other subsystems sharing the same ``EpochClock``."""
        return self._inner.current_epoch

    @classmethod
    def from_edges(
        cls,
        num_vertices: int,
        src: npt.NDArray[Any],
        dst: npt.NDArray[Any],
        arena_mb: int = 256,
    ) -> DynamicGraph:
        """Build a DynamicGraph from edge arrays.

        Args:
            num_vertices: Number of vertices.
            src: Source vertex array. Integers of any width.
            dst: Destination vertex array. Integers of any width.
            arena_mb: Arena capacity in megabytes.

        Returns:
            DynamicGraph with all edges inserted (duplicates collapse).

        Raises:
            ValueError: If src and dst have different lengths, an ID is
                negative or exceeds the uint32 range, or an edge references
                a vertex >= num_vertices.
            RuntimeError: If the arena fills up.
        """
        obj = cls.__new__(cls)
        obj._inner = _DynamicGraph.from_edges(num_vertices, src, dst, arena_mb)
        return obj

    def insert_edge(self, src: int, dst: int) -> bool:
        """Insert a directed edge from src to dst and commit it.

        Args:
            src: Source vertex ID.
            dst: Destination vertex ID.

        Returns:
            True if the edge was new, False if it already existed.

        Raises:
            RuntimeError: If the arena is full, or an earlier commit failed.
            ValueError: If src or dst is >= num_vertices.
            OSError: If the WAL could not make the edge durable. The graph
                takes no more writes; reopen it from the WAL.
        """
        return self._inner.insert_edge(src, dst)

    def insert_edges(self, src: npt.NDArray[Any], dst: npt.NDArray[Any]) -> int:
        """Batch-insert edges from arrays, in one commit.

        Args:
            src: Source vertex array. Integers of any width.
            dst: Destination vertex array. Integers of any width.

        Returns:
            Number of new edges inserted (duplicates are skipped).

        Raises:
            ValueError: If src and dst have different lengths, an ID is
                negative or exceeds the uint32 range, or an edge references
                a vertex >= num_vertices. Nothing is inserted.
            RuntimeError: If the arena is full: the edges of some sources are
                in, the rest are not, and inserting the batch again is safe.
                Also if an earlier commit failed.
            OSError: If the WAL could not make the batch durable. The graph
                takes no more writes; reopen it from the WAL.
        """
        return self._inner.insert_edges(src, dst)

    def compact(self, arena_mb: int | None = None) -> None:
        """Repack every neighbor list into a fresh arena.

        The way to keep inserting once the arena is full: pass a larger
        ``arena_mb``. Needs the graph to itself, so release every
        :class:`GraphSnapshot` first and make no other call on this graph
        until it returns.

        Args:
            arena_mb: New arena capacity in megabytes. Default: unchanged.

        Raises:
            ValueError: If ``arena_mb`` is outside 1..32768.
            RuntimeError: If a snapshot is alive, another call is running, or
                the edges do not fit. The graph is unchanged.
        """
        self._inner.compact(arena_mb)

    @property
    def num_vertices(self) -> int:
        """Number of vertices (fixed at construction)."""
        return self._inner.num_vertices

    @property
    def num_edges(self) -> int:
        """Total number of edges."""
        return self._inner.num_edges

    @property
    def arena_used(self) -> int:
        """Arena bytes currently used."""
        return self._inner.arena_used

    @property
    def arena_capacity(self) -> int:
        """Arena total capacity in bytes."""
        return self._inner.arena_capacity

    def degree(self, vertex: int) -> int:
        """Get the degree (number of outgoing edges) for a vertex.

        Args:
            vertex: Vertex ID to query.

        Returns:
            Number of outgoing edges from this vertex.
        """
        return self._inner.degree(vertex)

    def has_edge(self, src: int, dst: int) -> bool:
        """Check whether edge (src -> dst) exists.

        Args:
            src: Source vertex ID.
            dst: Destination vertex ID.

        Returns:
            True if the edge exists.
        """
        return self._inner.has_edge(src, dst)

    def neighbors(self, vertex: int) -> npt.NDArray[np.int64]:
        """Get sorted neighbor array for a vertex.

        Returns int64 dtype for PyTorch compatibility.

        Args:
            vertex: Vertex ID to query.

        Returns:
            Sorted numpy array of neighbor IDs (dtype=int64).
        """
        return self._inner.neighbors(vertex)

    def snapshot(self) -> Graph:
        """Create a frozen CSR snapshot for use with NeighborLoader.

        Copies exactly one commit into a static CSR graph, however many
        inserts run meanwhile: the same as ``acquire().to_static()``.
        O(V + E) time -- call once per epoch, not per batch.

        The returned Graph is completely independent of this DynamicGraph.
        Edges inserted after the snapshot is taken will not appear in it.

        Returns:
            A static :class:`~aethergraph.graph.Graph` usable with
            :class:`~aethergraph.pytorch.loader.NeighborLoader` and all
            existing sampling infrastructure.

        Example:
            >>> dg = DynamicGraph(num_vertices=1000)
            >>> dg.insert_edge(0, 1)
            True
            >>> graph = dg.snapshot()
            >>> graph.num_nodes
            1000
            >>> graph.degree(0)
            1
        """
        # `Graph` is `aethergraph._core.CsrGraph` directly; `snapshot()`
        # already returns one, so this is just a passthrough.
        return self._inner.snapshot()

    def acquire(self) -> GraphSnapshot:
        """Pin the latest committed snapshot.

        The snapshot is immutable and strictly serializable: it reflects
        every committed insert up to its epoch and never changes while
        inserts continue concurrently. Reads on it are lock-free. Holding
        it defers arena recycling of its state -- drop it when done.

        Returns:
            A :class:`GraphSnapshot` pinned at the current epoch.

        Example:
            >>> dg = DynamicGraph(num_vertices=100)
            >>> dg.insert_edge(0, 1)
            True
            >>> snap = dg.acquire()
            >>> dg.insert_edge(0, 2)
            True
            >>> snap.degree(0)
            1
            >>> dg.degree(0)
            2
        """
        return self._inner.acquire()

    def __repr__(self) -> str:
        """Return detailed string representation."""
        return (
            f"DynamicGraph(num_vertices={self.num_vertices}, "
            f"num_edges={self.num_edges}, "
            f"arena={self.arena_used // (1024 * 1024)}/{self.arena_capacity // (1024 * 1024)}MB)"
        )

    def __str__(self) -> str:
        """Return short string description."""
        return f"DynamicGraph with {self.num_vertices:,} vertices and {self.num_edges:,} edges"

    def __len__(self) -> int:
        """Return number of vertices."""
        return self.num_vertices
