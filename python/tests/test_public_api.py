"""Every public name and the arguments it takes.

The values are parameter names in order, "property", "value" for constants and
dataclass fields, or "?" where the type publishes no signature. Removing or
renaming one breaks callers; adding one is a line here.
"""

from __future__ import annotations

import importlib
import inspect
from typing import Any

import pytest

PUBLIC: dict[str, dict[str, str]] = {
    "aethergraph": {
        "ArrowConversionError": "?",
        "AsyncFeatureStore": "",
        "AsyncFeatureStore.feature_dim": "property",
        "AsyncFeatureStore.get": "node",
        "AsyncFeatureStore.get_batch": "nodes",
        "AsyncFeatureStore.load": "path telemetry",
        "AsyncFeatureStore.num_nodes": "property",
        "AsyncFeatureStore.telemetry": "",
        "CacheError": "?",
        "DynamicGraph": "num_vertices arena_mb",
        "DynamicGraph.acquire": "",
        "DynamicGraph.arena_capacity": "property",
        "DynamicGraph.arena_used": "property",
        "DynamicGraph.current_epoch": "property",
        "DynamicGraph.degree": "vertex",
        "DynamicGraph.from_edges": "num_vertices src dst arena_mb",
        "DynamicGraph.has_edge": "src dst",
        "DynamicGraph.insert_edge": "src dst",
        "DynamicGraph.insert_edges": "src dst",
        "DynamicGraph.neighbors": "vertex",
        "DynamicGraph.num_edges": "property",
        "DynamicGraph.num_vertices": "property",
        "DynamicGraph.open_with_wal": "path num_vertices arena_mb",
        "DynamicGraph.snapshot": "",
        "FeatureCache": "",
        "FeatureCache.create": "config",
        "FeatureCache.get": "node",
        "FeatureCache.get_batch": "nodes",
        "FeatureCache.insert": "node features",
        "FeatureCache.print_stats": "",
        "FeatureCache.stats": "",
        "FeatureCacheConfig": "gpu_capacity cpu_capacity feature_dim nvme_path cold_store_path cold_level",
        "FeatureCacheConfig.cold_level": "property",
        "FeatureCacheConfig.cold_store_path": "property",
        "FeatureCacheConfig.cpu_capacity": "property",
        "FeatureCacheConfig.feature_dim": "property",
        "FeatureCacheConfig.gpu_capacity": "property",
        "FeatureCacheConfig.nvme_path": "property",
        "FeatureData": "num_nodes feature_dim",
        "FeatureData.feature_dim": "property",
        "FeatureData.get": "node",
        "FeatureData.num_nodes": "property",
        "FeatureData.save": "path",
        "FeatureData.set": "node features",
        "FeatureStore": "",
        "FeatureStore.feature_dim": "property",
        "FeatureStore.features": "",
        "FeatureStore.get": "node",
        "FeatureStore.get_batch": "nodes",
        "FeatureStore.load": "path telemetry",
        "FeatureStore.num_nodes": "property",
        "FeatureStore.telemetry": "",
        "Graph": "",
        "Graph.batch_neighbors": "nodes",
        "Graph.degree": "node",
        "Graph.degrees": "",
        "Graph.degrees_of": "nodes",
        "Graph.file_shape": "path",
        "Graph.from_edge_text": "path num_nodes delimiter skip_lines",
        "Graph.from_edges": "num_nodes src dst weights timestamps",
        "Graph.from_edges_with_order": "num_nodes src dst weights timestamps",
        "Graph.has_timestamps": "property",
        "Graph.has_weights": "property",
        "Graph.load": "path storage validation",
        "Graph.neighbor_weights": "node",
        "Graph.neighbors": "node",
        "Graph.num_edges": "property",
        "Graph.num_nodes": "property",
        "Graph.permute": "perm",
        "Graph.rabbit_partitions": "",
        "Graph.reorder_rabbit": "",
        "Graph.reorder_rabbit_with_partitions": "",
        "Graph.save": "path compressed",
        "Graph.set_timestamps": "timestamps",
        "Graph.stats": "",
        "GraphLoadError": "?",
        "GraphSnapshot": "",
        "GraphSnapshot.degree": "vertex",
        "GraphSnapshot.epoch": "property",
        "GraphSnapshot.has_edge": "src dst",
        "GraphSnapshot.neighbors": "vertex",
        "GraphSnapshot.neighbors_u32": "vertex",
        "GraphSnapshot.num_edges": "property",
        "GraphSnapshot.num_vertices": "property",
        "GraphSnapshot.to_static": "",
        "HeteroGraph": "inner",
        "HeteroGraph.csr": "property",
        "HeteroGraph.edge_types": "property",
        "HeteroGraph.from_edge_arrays": "node_types edge_types",
        "HeteroGraph.from_pyg": "data",
        "HeteroGraph.node_types": "property",
        "HeteroGraph.num_edges": "edge_type",
        "HeteroGraph.num_nodes": "node_type",
        "HeteroGraph.total_edges": "property",
        "HeteroGraph.total_nodes": "property",
        "MetricsSnapshot": "",
        "MetricsSnapshot.collect": "sampling feature_load prefetch",
        "MetricsSnapshot.to_prometheus": "",
        "NeighborSampler": "graph config",
        "NeighborSampler.sample": "seeds input_times",
        "ParallelBatchSampler": "graph config",
        "ParallelBatchSampler.sample_batches": "batches input_times",
        "SampledSubgraph": "inner",
        "SampledSubgraph.batch": "property",
        "SampledSubgraph.edge_ids": "property",
        "SampledSubgraph.edge_index": "property",
        "SampledSubgraph.edge_index_local": "property",
        "SampledSubgraph.nodes": "property",
        "SampledSubgraph.num_edges": "property",
        "SampledSubgraph.num_nodes": "property",
        "SampledSubgraph.num_sampled_edges_per_hop": "property",
        "SampledSubgraph.num_sampled_nodes_per_hop": "property",
        "SampledSubgraph.num_seeds": "property",
        "SampledSubgraph.seed_indices": "property",
        "SampledSubgraph.seeds": "property",
        "SampledSubgraph.to_arrow": "",
        "SampledSubgraph.to_dict": "",
        "Sampler": "graph config",
        "Sampler.sample": "seeds input_times",
        "SamplingConfig": "num_neighbors replace seed max_degree cumulative weighted subgraph_type track_edge_ids temporal_strategy disjoint deterministic telemetry",
        "SamplingConfig.cumulative": "value",
        "SamplingConfig.deterministic": "value",
        "SamplingConfig.disjoint": "value",
        "SamplingConfig.max_degree": "value",
        "SamplingConfig.replace": "value",
        "SamplingConfig.seed": "value",
        "SamplingConfig.subgraph_type": "value",
        "SamplingConfig.telemetry": "value",
        "SamplingConfig.temporal_strategy": "value",
        "SamplingConfig.track_edge_ids": "value",
        "SamplingConfig.weighted": "value",
        "SamplingError": "?",
        "SamplingTelemetry": "",
        "SamplingTelemetry.reset": "",
        "SamplingTelemetry.summary": "",
        "save_features": "path features dtype",
    },
    "aethergraph.sampler": {
        "SamplingTelemetry": "",
        "SamplingTelemetry.reset": "",
        "SamplingTelemetry.summary": "",
    },
    "aethergraph.pytorch.loader": {
        "LoaderMetrics": "batches_processed total_time_ms avg_batch_time_ms prefetch_hit_rate prefetch_hits prefetch_misses",
        "LoaderMetrics.avg_batch_time_ms": "value",
        "LoaderMetrics.batches_processed": "value",
        "LoaderMetrics.prefetch_hit_rate": "value",
        "LoaderMetrics.prefetch_hits": "value",
        "LoaderMetrics.prefetch_misses": "value",
        "LoaderMetrics.to_dict": "",
        "LoaderMetrics.total_time_ms": "value",
        "NeighborLoader": "data num_neighbors input_nodes batch_size shuffle replace weighted num_workers prefetch_factor pin_memory device transfer_depth transform feature_source gpu_id input_time temporal_strategy disjoint seed generator max_degree cumulative subgraph_type track_edge_ids neighbor_sampler features feature_path gid_index",
        "NeighborLoader.metrics": "property",
    },
    "aethergraph.pytorch.hetero_loader": {
        "HeteroLoaderMetrics": "batches_processed total_time_ms avg_batch_time_ms prefetch_hit_rate prefetch_hits prefetch_misses",
        "HeteroLoaderMetrics.avg_batch_time_ms": "value",
        "HeteroLoaderMetrics.batches_processed": "value",
        "HeteroLoaderMetrics.prefetch_hit_rate": "value",
        "HeteroLoaderMetrics.prefetch_hits": "value",
        "HeteroLoaderMetrics.prefetch_misses": "value",
        "HeteroLoaderMetrics.to_dict": "",
        "HeteroLoaderMetrics.total_time_ms": "value",
        "HeteroNeighborLoader": "data num_neighbors input_nodes batch_size shuffle replace num_workers pin_memory device transfer_depth prefetch_factor seed max_degree transform features",
        "HeteroNeighborLoader.metrics": "property",
    },
    "aethergraph.pytorch.pyg_compat": {
        "batch_to_pyg": "subgraphs features labels",
        "subgraph_to_pyg": "subgraph features labels remap_nodes",
        "to_edge_index": "subgraph",
    },
    "aethergraph.pytorch.device_pipeline": {
        "DeviceTransferPipeline": "source device depth",
        "move_data_to_device": "data device non_blocking",
    },
    "aethergraph.ray": {
        "AetherGraphDatasource": "graph_path num_neighbors input_nodes batch_size replace features_path",
        "AetherGraphDatasource.estimate_inmemory_data_size": "",
        "AetherGraphDatasource.get_name": "",
        "AetherGraphDatasource.get_read_tasks": "parallelism per_task_row_limit data_context",
        "collate_to_pyg": "batch",
        "create_sampling_dataset": "graph_path num_neighbors input_nodes batch_size replace features_path parallelism",
    },
    "aethergraph.tracing": {
        "TracingConfig": "endpoint service_name batch_delay_ms max_queue_size",
        "configure_tracing": "endpoint service_name config",
        "get_tracer": "",
    },
}

OPTIONAL = {"aethergraph.pytorch": "torch_geometric", "aethergraph.ray": "ray"}
CASES = [(module, name) for module, names in PUBLIC.items() for name in names]


def _describe(owner: Any, name: str) -> str:
    member = inspect.getattr_static(owner, name)
    if inspect.isdatadescriptor(member):
        return "property"
    value = getattr(owner, name)
    if not callable(value):
        return "value"
    try:
        signature = inspect.signature(value)
    except (TypeError, ValueError):
        return "?"
    return " ".join(p for p in signature.parameters if p not in ("self", "cls"))


@pytest.mark.parametrize(("module", "name"), CASES, ids=[f"{m}.{n}" for m, n in CASES])
def test_public_name_keeps_its_arguments(module: str, name: str) -> None:
    for prefix, dependency in OPTIONAL.items():
        if module.startswith(prefix):
            pytest.importorskip(dependency)
    owner = importlib.import_module(module)
    *path, last = name.split(".")
    for part in path:
        owner = getattr(owner, part)
    assert _describe(owner, last) == PUBLIC[module][name]


def test_every_exported_name_is_listed() -> None:
    import aethergraph

    linux_only = {"SharedFeatureStore", "PerfCounters", "__version__"}
    assert set(aethergraph.__all__) - linux_only == {
        name for name in PUBLIC["aethergraph"] if "." not in name
    }


def test_a_subgraph_wraps_itself() -> None:
    import numpy as np

    from aethergraph import Graph, SampledSubgraph, Sampler, SamplingConfig, _core

    graph = Graph.from_edges(3, [0, 1], [1, 2])
    subgraph = Sampler(graph, SamplingConfig([2])).sample([0])
    assert isinstance(subgraph, SampledSubgraph) and SampledSubgraph is _core.SampledSubgraph
    again = SampledSubgraph(subgraph)
    assert again.nodes is subgraph.nodes
    np.testing.assert_array_equal(again.edge_index, subgraph.edge_index)
    assert (repr(again), len(again)) == (repr(subgraph), len(subgraph))
