//! Historical embedding sampler for incremental GNN training on live graphs.
//!
//! Combines DynamicGraph dirty-node tracking with EmbeddingCache to
//! minimize per-batch recomputation. Only nodes that received new edges
//! since the last epoch need fresh embeddings.

use crate::embedding_cache::EmbeddingCache;
use crate::graph::DynamicGraph;
use crate::snapshot::Snapshot;

/// A batch prepared for incremental training. `Default` is an empty one, to
/// fill with [`HistoricalSampler::prepare_batch_into`].
#[derive(Debug, Default)]
pub struct HistoricalBatch {
    /// Nodes that need fresh embedding computation (dirty or never computed).
    pub recompute_nodes: Vec<u32>,
    /// Nodes that can use cached embeddings.
    pub cached_nodes: Vec<u32>,
    /// Cached embeddings for `cached_nodes` (flattened: len = cached_nodes.len() * dim).
    pub cached_embeddings: Vec<f32>,
    /// Cache generation the batch was prepared at.
    generation: u32,
}

/// Incremental training state for one GNN layer.
///
/// Wraps an `EmbeddingCache` and provides the batch interface:
/// which nodes need recomputation vs cached lookup.
///
/// Per epoch: [`advance_epoch`](Self::advance_epoch), then for each batch
/// prepare, compute, commit. Batches may still be in flight when the next
/// epoch begins.
pub struct HistoricalSampler {
    /// Embedding cache for this layer.
    cache: EmbeddingCache,
}

impl HistoricalSampler {
    /// Create a sampler for `num_nodes` with `embedding_dim`-dimensional embeddings.
    pub fn new(num_nodes: usize, embedding_dim: usize) -> Self {
        Self {
            cache: EmbeddingCache::new(num_nodes, embedding_dim),
        }
    }

    /// Determine which nodes need recomputation vs cached lookup.
    ///
    /// `nodes` should include ALL nodes in the sampled subgraph (seeds +
    /// their k-hop neighbors), not just seeds. The caller is responsible
    /// for running the sampler first to get the full node set.
    ///
    /// A node needs recomputation if its cache entry is invalid: never
    /// computed, or invalidated by `advance_epoch` because it received
    /// new edges. An invalidated node stays in need of recomputation
    /// across any number of epochs until a batch actually recomputes and
    /// commits it. Nodes with a valid entry use cached embeddings --
    /// this is the GNNAutoScale approximation: their neighbor structure is
    /// unchanged, so the cached embedding is a valid approximation.
    ///
    /// Invalidation state lives in the cache, populated by `advance_epoch`;
    /// the graph itself is not consulted, so callers should ensure
    /// `advance_epoch` has been invoked at least once for accurate results.
    ///
    /// # Panics
    /// Panics if a node is not below `num_nodes`.
    pub fn prepare_batch(&self, nodes: &[u32]) -> HistoricalBatch {
        let mut batch = HistoricalBatch::default();
        self.prepare_batch_into(nodes, &mut batch);
        batch
    }

    /// Like [`prepare_batch`](Self::prepare_batch), but reusing the
    /// caller's buffers — the eager variant allocates three fresh vectors
    /// per batch, the largest being `nodes x dim x 4` bytes of embeddings
    /// (tens of MB per batch at realistic sizes) whose malloc and
    /// first-touch faulting alone are milliseconds of pure overhead.
    pub fn prepare_batch_into(&self, nodes: &[u32], batch: &mut HistoricalBatch) {
        let num_nodes = self.cache.num_nodes();
        batch.generation = self.cache.generation();
        batch.recompute_nodes.clear();
        batch.cached_nodes.clear();
        batch.cached_embeddings.clear();
        batch.recompute_nodes.reserve(nodes.len());
        batch.cached_nodes.reserve(nodes.len());
        batch
            .cached_embeddings
            .reserve(nodes.len() * self.cache.dim());

        for &node in nodes {
            assert!(
                (node as usize) < num_nodes,
                "node {node} out of range (num_nodes {num_nodes})"
            );
            match self.cache.get_if_computed(node) {
                Some(row) => {
                    batch.cached_nodes.push(node);
                    batch.cached_embeddings.extend_from_slice(row);
                }
                None => batch.recompute_nodes.push(node),
            }
        }
    }

    /// Write computed embeddings back to cache.
    ///
    /// `embeddings` is flattened: `batch.recompute_nodes.len() * dim` floats,
    /// in the same order as `batch.recompute_nodes`. A node that received
    /// edges after the batch was prepared keeps needing recomputation: what
    /// the batch computed for it is already out of date.
    ///
    /// # Panics
    /// Panics, writing nothing, if `embeddings` has any other length.
    pub fn commit_batch(&mut self, batch: &HistoricalBatch, embeddings: &[f32]) {
        let dim = self.cache.dim();
        assert_eq!(
            embeddings.len(),
            batch.recompute_nodes.len() * dim,
            "one {dim}-dimensional embedding per recomputed node"
        );
        for (&node, row) in batch
            .recompute_nodes
            .iter()
            .zip(embeddings.chunks_exact(dim))
        {
            self.cache.update_from(node, row, batch.generation);
        }
    }

    /// Drain the graph's dirty set, invalidate those nodes and advance the
    /// cache generation. Returns the snapshot to compute this epoch's
    /// embeddings on: it holds every edge behind the drained marks, which
    /// one acquired earlier may not.
    ///
    /// Call once per epoch — and only for a **single-sampler** setup.
    /// Draining clears the graph's bitmap, so with one sampler per GNN layer
    /// (the normal GNNAutoScale arrangement) the first layer to call this
    /// would steal every dirty bit and leave the other layers serving stale
    /// embeddings. Multi-layer training must drain once and fan the
    /// list out via [`advance_epoch_with`](Self::advance_epoch_with):
    ///
    /// ```
    /// # use aether_graph::{DynamicGraph, HistoricalSampler};
    /// # let graph = DynamicGraph::new(8, 1 << 20);
    /// # let mut samplers = vec![HistoricalSampler::new(8, 4)];
    /// let (dirty, snapshot) = graph.drain_dirty_and_acquire();
    /// for layer in &mut samplers {
    ///     layer.advance_epoch_with(&dirty);
    /// }
    /// // sample and compute this epoch on `snapshot`
    /// # drop(snapshot);
    /// ```
    pub fn advance_epoch<'g>(&mut self, graph: &'g DynamicGraph) -> Snapshot<&'g DynamicGraph> {
        let (dirty, snapshot) = graph.drain_dirty_and_acquire();
        self.advance_epoch_with(&dirty);
        snapshot
    }

    /// Advance using an externally drained dirty list. Non-destructive:
    /// the same list can be fed to every layer's sampler, which is the
    /// correct pattern for multi-layer training (see
    /// [`advance_epoch`](Self::advance_epoch)).
    pub fn advance_epoch_with(&mut self, dirty: &[u32]) {
        // The generation moves first, so batches prepared before this point
        // count as older than the changes.
        self.cache.advance_epoch();
        for &node in dirty {
            self.cache.invalidate(node);
        }
    }

    /// Access the underlying embedding cache.
    pub fn cache(&self) -> &EmbeddingCache {
        &self.cache
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill_graph(g: &DynamicGraph, edges: &[(u32, u32)]) {
        let mut w = g.writer_or_panic();
        for &(s, d) in edges {
            w.insert_edge(s, d).unwrap();
        }
    }

    #[test]
    fn historical_prepare_batch() {
        let g = DynamicGraph::new(100, 1024);
        let edges: Vec<_> = (0u32..10).map(|i| (i, i + 1)).collect();
        fill_graph(&g, &edges);

        let sampler = HistoricalSampler::new(100, 4);
        let batch = sampler.prepare_batch(&[0, 1, 2]);

        assert!(!batch.recompute_nodes.is_empty());
        assert!(batch.cached_nodes.is_empty());
    }

    #[test]
    fn historical_commit_and_reuse() {
        let g = DynamicGraph::new(100, 1024);
        fill_graph(&g, &[(0, 1), (1, 2)]);

        let mut sampler = HistoricalSampler::new(100, 4);

        let _ = sampler.advance_epoch(&g);
        let batch = sampler.prepare_batch(&[0, 1]);
        assert_eq!(batch.cached_nodes.len(), 0, "first batch: nothing cached");
        let fake_embeddings: Vec<f32> = (0..batch.recompute_nodes.len() * 4)
            .map(|i| i as f32)
            .collect();
        sampler.commit_batch(&batch, &fake_embeddings);

        let _ = sampler.advance_epoch(&g);

        let batch2 = sampler.prepare_batch(&[0, 1]);
        assert!(!batch2.cached_nodes.is_empty(), "should have cached nodes");
    }

    #[test]
    fn multi_layer_samplers_share_one_drain() {
        let g = DynamicGraph::new(100, 4096);
        fill_graph(&g, &[(0, 1)]);

        let mut layers = [
            HistoricalSampler::new(100, 4),
            HistoricalSampler::new(100, 4),
        ];
        let dirty = g.drain_dirty();
        for layer in &mut layers {
            layer.advance_epoch_with(&dirty);
        }

        // Compute + commit embeddings for both layers, then dirty node 0
        // again. Every layer must see the invalidation — not just the
        // first one to advance.
        for layer in &mut layers {
            let batch = layer.prepare_batch(&[0, 1]);
            let emb = vec![1.0; batch.recompute_nodes.len() * 4];
            layer.commit_batch(&batch, &emb);
        }

        fill_graph(&g, &[(0, 5)]);
        let dirty = g.drain_dirty();
        for layer in &mut layers {
            layer.advance_epoch_with(&dirty);
        }

        for (i, layer) in layers.iter().enumerate() {
            let batch = layer.prepare_batch(&[0, 1]);
            assert!(
                batch.recompute_nodes.contains(&0),
                "layer {i} missed the node-0 invalidation"
            );
        }
    }

    #[test]
    fn dirty_node_missed_by_an_epoch_still_recomputes_later() {
        let g = DynamicGraph::new(100, 4096);
        fill_graph(&g, &[(0, 1)]);

        let mut sampler = HistoricalSampler::new(100, 4);
        let _ = sampler.advance_epoch(&g);
        let batch = sampler.prepare_batch(&[0]);
        let emb = vec![1.0; batch.recompute_nodes.len() * 4];
        sampler.commit_batch(&batch, &emb);

        // Node 0 receives a new edge, then sits out an entire epoch (no
        // batch samples it) before another epoch begins.
        fill_graph(&g, &[(0, 5)]);
        let _ = sampler.advance_epoch(&g);
        let _ = sampler.advance_epoch(&g);

        let batch2 = sampler.prepare_batch(&[0]);
        assert!(
            batch2.recompute_nodes.contains(&0),
            "unprocessed dirty node must stay invalidated across epochs"
        );
    }

    #[test]
    fn historical_dirty_invalidates() {
        let g = DynamicGraph::new(100, 1024);
        fill_graph(&g, &[(0, 1)]);

        let mut sampler = HistoricalSampler::new(100, 4);
        let batch = sampler.prepare_batch(&[0]);
        let fake_emb = vec![1.0; batch.recompute_nodes.len() * 4];
        sampler.commit_batch(&batch, &fake_emb);

        fill_graph(&g, &[(0, 5)]);
        let _ = sampler.advance_epoch(&g);

        let batch2 = sampler.prepare_batch(&[0, 1]);
        assert!(
            batch2.recompute_nodes.contains(&0),
            "dirty node should be recomputed"
        );
    }

    #[test]
    fn a_batch_in_flight_across_an_epoch_cannot_hide_a_change() {
        let mut layer = HistoricalSampler::new(16, 4);
        let batch = layer.prepare_batch(&[3, 4]);
        layer.advance_epoch_with(&[3]);
        layer.commit_batch(&batch, &[1.0; 8]);
        let next = layer.prepare_batch(&[3, 4]);
        assert_eq!(next.recompute_nodes, [3], "node 3 changed after prepare");
        assert_eq!(next.cached_nodes, [4]);
    }

    #[test]
    fn marks_and_the_edges_behind_them_come_out_together() {
        const N: u32 = 100_000;
        let g = DynamicGraph::new(N as usize, 64 << 20);
        let mut layer = HistoricalSampler::new(N as usize, 1);
        let mut w = g.writer_or_panic();
        w.insert_edge(7, 8).unwrap();
        // Enough marks to fold the guard's buffer several times over.
        for i in 0..20_000 {
            w.insert_edge(1000 + i, 50_000 + i).unwrap();
        }
        // The epoch turns while the guard is open: its edges are not in the
        // snapshot, so its marks must not be drained yet.
        assert_eq!(layer.advance_epoch(&g).degree(7), 0);
        assert_eq!(g.dirty_count(), 0);
        let batch = layer.prepare_batch(&[7]);
        layer.commit_batch(&batch, &[0.0]);

        w.commit().unwrap();
        assert_eq!(layer.advance_epoch(&g).degree(7), 1);
        let batch = layer.prepare_batch(&[7]);
        assert_eq!(batch.recompute_nodes, [7]);
    }

    #[test]
    #[should_panic(expected = "one 4-dimensional embedding per recomputed node")]
    fn commit_checks_the_embedding_count() {
        let mut layer = HistoricalSampler::new(16, 4);
        let batch = layer.prepare_batch(&[1, 2]);
        layer.commit_batch(&batch, &[1.0; 7]);
    }
}
