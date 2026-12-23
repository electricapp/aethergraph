"""Parsing for ``feature_source="rdma://host:port"``."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from aethergraph._core import HAS_GPUDIRECT

if TYPE_CHECKING:
    from aethergraph._core import RdmaFeatures

_SCHEME = "rdma://"
_INFINIBAND = Path("/sys/class/infiniband")


@dataclass(frozen=True)
class RdmaFeatureSource:
    """A feature server to gather from, and the local GPU and GID to use."""

    server_addr: str
    gpu_id: int
    gid_index: int

    def connect(self, max_batch_nodes: int) -> RdmaFeatures:
        """Open the connection, sized for batches of ``max_batch_nodes``."""
        # Exists only in the builds `parse_feature_source` lets through.
        from aethergraph._core import RdmaFeatures

        return RdmaFeatures(
            self.server_addr,
            self.gpu_id,
            max_batch_nodes=max_batch_nodes,
            gid_index=self.gid_index,
        )


def parse_feature_source(
    feature_source: str | None, *, gpu_id: int, gid_index: int
) -> RdmaFeatureSource | None:
    """Parse the loader's RDMA arguments into their typed form.

    Raises:
        ValueError: The string is not ``rdma://host:port``, or ``gid_index``
            names no routable GID on this host.
        RuntimeError: The extension was built without the ``gpudirect`` Cargo
            feature.
    """
    if feature_source is None:
        return None
    if not feature_source.startswith(_SCHEME):
        raise ValueError(
            f"unrecognized feature_source {feature_source!r}: expected 'rdma://host:port'"
        )
    if not HAS_GPUDIRECT:
        raise RuntimeError(
            "feature_source='rdma://' requires a wheel built with the "
            "`gpudirect` Cargo feature (maturin develop --features gpudirect)."
        )
    addr = feature_source[len(_SCHEME) :]
    if not addr:
        raise ValueError("feature_source 'rdma://' is missing the host:port address")
    check_gid_index(gid_index)
    return RdmaFeatureSource(server_addr=addr, gpu_id=gpu_id, gid_index=gid_index)


def _read_gid(port: Path, index: int) -> str | None:
    """The GID at ``index`` if it can cross a router, else None."""
    try:
        gid = (port / "gids" / str(index)).read_text().strip()
    except OSError:
        return None
    return None if gid.startswith("fe80:") or not gid.strip("0:") else gid


def check_gid_index(gid_index: int, sysfs: Path = _INFINIBAND) -> None:
    """Refuse a GID index that is empty or link-local on every RoCE port.

    A RoCE connection over such a GID comes up and then delivers nothing. The
    NIC is only chosen at connect (nearest the GPU), so an index that works on
    some RoCE port passes. InfiniBand ports route by LID and are not checked.

    Raises:
        ValueError: No RoCE port has a routable GID at ``gid_index``; the
            message lists the indices that do.
    """
    if not 0 <= gid_index <= 255:
        raise ValueError(f"gid_index must be in 0..=255, got {gid_index}")
    roce = [
        layer.parent
        for layer in sorted(sysfs.glob("*/ports/1/link_layer"))
        if layer.read_text().strip() == "Ethernet"
    ]
    if not roce or any(_read_gid(port, gid_index) for port in roce):
        return
    routable = [
        f"{port.parent.parent.name}: {index} ({gid})"
        for port in roce
        for index in range(16)
        if (gid := _read_gid(port, index))
    ]
    raise ValueError(
        f"gid_index={gid_index} is not a routable GID on any RoCE port; "
        f"routable indices are {', '.join(routable) or 'none (assign the port an IP address)'}. "
        "Pick a RoCE v2 entry (see `show_gids`)."
    )


# Rows to pre-size for when a disjoint batch takes whole neighborhoods, which
# nothing useful bounds.
_UNBOUNDED_ROWS = 65536


def max_batch_nodes(
    batch_size: int, num_neighbors: Sequence[int], num_nodes: int, *, disjoint: bool
) -> int:
    """Nodes to expect in one batch at most, to pre-size the VRAM buffers.

    Each hop multiplies the node count by at most ``1 + fanout``; -1 takes
    whole neighborhoods. Sharing nodes between seeds caps a batch at the
    graph. Isolated seeds repeat them, so there the graph caps each seed's
    part. A batch over the estimate grows the buffers once.
    """
    whole = any(f < 0 for f in num_neighbors)
    per_seed = num_nodes if whole else min(num_nodes, math.prod(1 + f for f in num_neighbors))
    if not disjoint:
        return min(num_nodes, batch_size * per_seed)
    return _UNBOUNDED_ROWS if whole else batch_size * per_seed
