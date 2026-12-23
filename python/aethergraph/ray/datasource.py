"""Ray Data custom datasource for distributed graph sampling.

This module implements a Ray Data datasource that uses the existing NeighborLoader
internally. Each Ray worker loads the graph via memory-mapping and runs the same
battle-tested NeighborLoader without code duplication.

The key insight: instead of partitioning the graph across workers (which incurs
massive network overhead), we replicate the graph topology on each worker's NVMe
and only distribute the seed node workload.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

try:
    from ray.data import Datasource
    from ray.data.block import BlockMetadata
    from ray.data.datasource import ReadTask
except ImportError as e:
    raise ImportError(
        "Ray Data integration requires ray[data]>=2.9. Install with: pip install aethergraph[ray]"
    ) from e

try:
    import pyarrow as pa  # type: ignore[import-untyped]
except ImportError as e:
    raise ImportError(
        "Ray Data integration requires pyarrow. Install with: pip install pyarrow"
    ) from e

from aethergraph.ray import _schema

if TYPE_CHECKING:
    from torch_geometric.data import Data

__all__ = ["AetherGraphDatasource"]


class AetherGraphDatasource(Datasource):
    """Ray Data datasource for distributed graph sampling.

    This datasource splits seed nodes across Ray workers, where each worker:
    1. Loads the graph: memory-mapped for a flat file (instant, zero RAM
       overhead), decoded into RAM for a compressed one
    2. Uses the existing NeighborLoader to sample k-hop neighborhoods
    3. Returns Arrow tables (converted from PyG Data) for Ray Data integration

    The graph is NOT partitioned - it's replicated on each worker's local storage.
    This sidesteps the "distributed graph partitioning" problem entirely.

    Attributes:
        graph_path: Path to the binary graph file.
        features_path: Optional path to the features file.
        num_neighbors: Number of neighbors to sample at each hop.
        batch_size: Number of seed nodes per batch.
        replace: Whether to sample with replacement.
        _input_nodes: Array of seed node IDs to sample from.

    Example:
        >>> import ray
        >>> from aethergraph.ray import AetherGraphDatasource
        >>>
        >>> ray.init()
        >>> ds = ray.data.read_datasource(
        ...     AetherGraphDatasource(
        ...         graph_path="graph.bin",
        ...         features_path="features.bin",
        ...         num_neighbors=[25, 10],
        ...         input_nodes=list(range(100000)),
        ...         batch_size=1024,
        ...     )
        ... )
        >>> for batch in ds.iter_rows():
        ...     train_step(batch)
    """

    graph_path: str
    features_path: str | None
    num_neighbors: list[int]
    batch_size: int
    replace: bool
    _input_nodes: npt.NDArray[np.int64] | None
    _num_input_nodes: int

    def __init__(
        self,
        graph_path: str | Path,
        num_neighbors: list[int],
        input_nodes: list[int] | npt.NDArray[Any] | None = None,
        batch_size: int = 1024,
        replace: bool = False,
        features_path: str | Path | None = None,
    ) -> None:
        """Initialize the AetherGraph datasource.

        Args:
            graph_path: Path to the binary graph file (.bin).
            num_neighbors: Number of neighbors per hop. For example, [25, 10]
                samples 25 neighbors at hop 1 and 10 at hop 2.
            input_nodes: Seed nodes to sample from. If None, uses all nodes
                in the graph. Can be a list or numpy array.
            batch_size: Number of seed nodes per batch.
            replace: Whether to sample with replacement.
            features_path: Optional path to features file (.bin).
        """
        from aethergraph import Graph
        from aethergraph.pytorch._base import normalize_input_nodes

        self.graph_path = str(graph_path)
        self.features_path = str(features_path) if features_path else None
        self.num_neighbors = list(num_neighbors)
        self.batch_size = batch_size
        self.replace = replace

        num_nodes, _ = Graph.file_shape(self.graph_path)
        self._input_nodes = (
            normalize_input_nodes(input_nodes, num_nodes=num_nodes)
            if input_nodes is not None
            else None
        )
        self._num_input_nodes = num_nodes if self._input_nodes is None else len(self._input_nodes)

    def get_read_tasks(
        self,
        parallelism: int,
        per_task_row_limit: int | None = None,
        data_context: Any | None = None,
    ) -> list[ReadTask]:
        """Generate read tasks that Ray will execute in parallel.

        Splits the input nodes across the requested parallelism level, creating
        one ReadTask per split. Each task will run the NeighborLoader on its
        partition of seed nodes.

        Args:
            parallelism: Number of parallel tasks requested by Ray.
            per_task_row_limit: Optional row limit per task (ignored).
            data_context: Ray's DataContext (Ray >= 2.46). Typed as ``Any`` so
                we don't take a hard import on ``ray.data.context.DataContext``
                whose location has shifted between Ray versions. We don't read
                it; accepting it satisfies the Liskov override.
        """
        del per_task_row_limit, data_context
        total = self._num_input_nodes
        num_tasks = min(parallelism, total)
        tasks: list[ReadTask] = []
        for task in range(num_tasks):
            span = range(task * total // num_tasks, (task + 1) * total // num_tasks)
            nodes = self._input_nodes
            tasks.append(
                ReadTask(
                    read_fn=partial(
                        _run_neighbor_loader,
                        span,
                        nodes[span.start : span.stop] if nodes is not None else None,
                        self.graph_path,
                        self.features_path,
                        self.num_neighbors,
                        self.batch_size,
                        self.replace,
                    ),
                    metadata=BlockMetadata(
                        num_rows=(len(span) + self.batch_size - 1) // self.batch_size,
                        size_bytes=None,
                        input_files=(self.graph_path,),
                        exec_stats=None,
                    ),
                )
            )
        return tasks

    def estimate_inmemory_data_size(self) -> int | None:
        """Estimate in-memory size for Ray scheduling.

        Returns:
            None to indicate unknown size, letting Ray use defaults.
        """
        return None

    def get_name(self) -> str:
        """Return the datasource name for logging.

        Returns:
            The string "AetherGraph".
        """
        return "AetherGraph"


def _run_neighbor_loader(
    span: range,
    input_nodes: npt.NDArray[np.int64] | None,
    graph_path: str,
    features_path: str | None,
    num_neighbors: list[int],
    batch_size: int,
    replace: bool,
) -> Iterator[pa.Table]:
    """Run the existing NeighborLoader on a Ray worker.

    This function is executed by Ray workers. It loads the graph and uses the
    existing NeighborLoader to sample neighborhoods.

    If OpenTelemetry is configured, emits a "ray_worker" span with attributes
    for the worker's assigned nodes and graph path.

    Args:
        span: Positions in the datasource's input nodes this worker samples.
        input_nodes: The seed node IDs at those positions; None when the
            input is every node, so a position is its node ID.
        graph_path: Path to the binary graph file.
        features_path: Optional path to features file.
        num_neighbors: Number of neighbors per hop.
        batch_size: Number of seed nodes per batch.
        replace: Whether to sample with replacement.

    Yields:
        PyArrow Table for each sampled batch.

    Raises:
        RuntimeError: If sampling fails on this worker.
    """
    from aethergraph import Graph, GraphLoadError, SamplingError
    from aethergraph.pytorch import NeighborLoader
    from aethergraph.tracing import get_tracer

    tracer = get_tracer()
    worker_span = tracer.start_span("ray_worker") if tracer else None
    if worker_span:
        worker_span.set_attribute("num_input_nodes", len(span))
        worker_span.set_attribute("graph_path", graph_path)
        worker_span.set_attribute("num_neighbors", str(num_neighbors))
        worker_span.set_attribute("batch_size", batch_size)

    batches_yielded = 0
    try:
        graph = Graph.load(graph_path, validation="offsets_only")
        loader = NeighborLoader(
            graph,
            num_neighbors=num_neighbors,
            input_nodes=(
                input_nodes
                if input_nodes is not None
                else np.arange(span.start, span.stop, dtype=np.int64)
            ),
            batch_size=batch_size,
            shuffle=False,
            replace=replace,
            feature_path=features_path,
        )

        for data in loader:
            batches_yielded += 1
            data.input_id += span.start
            yield _pyg_data_to_arrow(data)

    except (GraphLoadError, SamplingError, OSError, ValueError) as e:
        if worker_span:
            worker_span.set_attribute("error", str(e))
        raise RuntimeError(f"Ray worker failed on graph '{graph_path}': {e}") from e
    finally:
        if worker_span:
            worker_span.set_attribute("batches_yielded", batches_yielded)
            worker_span.end()


def _numpy_to_list_array(arr: npt.NDArray[Any], value_type: pa.DataType) -> pa.ListArray:
    """Create a single-element list array from a numpy array.

    Creates a PyArrow ListArray containing a single list element from the
    input numpy array. This is zero-copy for the values array.

    Args:
        arr: Numpy array to wrap in a list array.
        value_type: PyArrow data type for the array values.

    Returns:
        ListArray containing one element (the input array as a list).

    Raises:
        ValueError: If the array length exceeds the int32 offset limit used by
            the shared Ray row schema (``list<item: …>``, not large_list).
    """
    arr = np.ascontiguousarray(arr)
    values = pa.array(arr, type=value_type)
    # Schema contract is int32 list offsets; refuse cells that would need
    # large_list rather than silently promoting and drifting from `_schema`.
    n = len(arr)
    max_off = int(np.iinfo(np.int32).max)
    if n > max_off:
        raise ValueError(
            f"list cell has {n} values; exceeds int32 Arrow list offset limit ({max_off})"
        )
    offsets = pa.array([0, n], type=pa.int32())
    return pa.ListArray.from_arrays(offsets, values)


def _pyg_data_to_arrow(data: Data) -> pa.Table:
    """Convert a PyG Data object to an Arrow table.

    Creates a single-row Arrow table from the PyG Data object with list
    columns for variable-length arrays. Uses zero-copy where possible.

    Contract: one PyG batch maps to exactly one Arrow row. The variable-length
    arrays (edge_index, n_id, x, ...) are packed into single list cells so a
    whole batch survives as one row. :func:`aethergraph.ray.collate_to_pyg`
    relies on this and must be fed one row at a time
    (``iter_batches(batch_size=1)``).

    Args:
        data: PyG Data object from NeighborLoader.

    Returns:
        PyArrow Table with the columns of :mod:`aethergraph.ray._schema`.
    """
    # These tensors are already int64/float32 from the loader; the only
    # array that isn't C-contiguous is the edge_index row slice, and
    # `_numpy_to_list_array` makes its input contiguous anyway, so no extra
    # dtype cast or copy is needed here.
    edge_src: npt.NDArray[np.int64] = data.edge_index[0].numpy()
    edge_dst: npt.NDArray[np.int64] = data.edge_index[1].numpy()
    n_id: npt.NDArray[np.int64] = data.n_id.numpy()
    e_id: npt.NDArray[np.int64] = data.e_id.numpy()
    per_hop_nodes = np.asarray(data.num_sampled_nodes, dtype=np.int64)
    per_hop_edges = np.asarray(data.num_sampled_edges, dtype=np.int64)

    columns: dict[str, pa.Array] = {
        _schema.EDGE_SRC: _numpy_to_list_array(edge_src, pa.int64()),
        _schema.EDGE_DST: _numpy_to_list_array(edge_dst, pa.int64()),
        _schema.N_ID: _numpy_to_list_array(n_id, pa.int64()),
        _schema.E_ID: _numpy_to_list_array(e_id, pa.int64()),
        _schema.INPUT_ID: _numpy_to_list_array(data.input_id.numpy(), pa.int64()),
        _schema.SEED_INDEX: _numpy_to_list_array(data.seed_index.numpy(), pa.int64()),
        _schema.NUM_SAMPLED_NODES: _numpy_to_list_array(per_hop_nodes, pa.int64()),
        _schema.NUM_SAMPLED_EDGES: _numpy_to_list_array(per_hop_edges, pa.int64()),
        _schema.BATCH_SIZE: pa.array([data.batch_size], type=pa.int32()),
    }

    if data.x is not None:
        x_np: npt.NDArray[np.float32] = data.x.numpy().ravel()
        columns[_schema.X] = _numpy_to_list_array(x_np, pa.float32())
        columns[_schema.X_ROWS] = pa.array([data.x.shape[0]], type=pa.int32())
        columns[_schema.X_COLS] = pa.array([data.x.shape[1]], type=pa.int32())

    return pa.table(columns)
