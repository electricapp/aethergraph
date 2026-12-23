//! Neighborhood sampling for GNN training.
//!
//! A sampler keeps its scratch across calls and hands out freshly allocated
//! output buffers. Local node indices are assigned as nodes are discovered —
//! no post-sort, no binary search.
//!
//! Edges are recorded in stored (CSR) direction: the source is the node
//! whose row was expanded, the destination the neighbor drawn from that row.

use super::kernel::{Kernel, Plan, Rewrite, RowDraw};
use super::seeds::Seeds;
use crate::graph::{Graph, NodeId};
use crate::internal::telemetry::SamplingTelemetry;
use rayon::prelude::*;
use std::num::NonZeroUsize;
use std::ops::Deref;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

/// How a temporal draw chooses among the edges older than a node's bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemporalStrategy {
    /// Uniformly.
    ///
    /// `max_degree` bounds the scan of a longer row that is not stored in
    /// time order: that many positions are drawn uniformly first, and only
    /// those are considered.
    Uniform {
        replace: bool,
        max_degree: Option<NonZeroUsize>,
    },
    /// The k most recent.
    Last,
}

/// How a row's neighbors are drawn. Each variant carries only the options it
/// can honor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Draw {
    /// Every edge equally likely, in O(fanout) at any degree.
    Uniform { replace: bool },
    /// In proportion to edge weight; an edge of weight zero is never drawn.
    /// Requires edge weights.
    ///
    /// Cost is linear in the degree. A row longer than `max_degree` first
    /// yields that many positions uniformly at random, and the weighted draw
    /// runs among those.
    Weighted {
        replace: bool,
        max_degree: Option<NonZeroUsize>,
    },
    /// Only edges older than the expanded node's time bound. Requires edge
    /// timestamps, and gives every seed its own subgraph: a node shared by
    /// seeds with different histories would have no single right bound.
    Temporal(TemporalStrategy),
}

impl Default for Draw {
    fn default() -> Self {
        Self::Uniform { replace: false }
    }
}

impl Draw {
    /// Attach the edge data this draw reads.
    fn bind<'g>(&self, graph: &'g Graph) -> Result<RowDraw<'g>, SamplerConfigError> {
        Ok(match *self {
            Self::Uniform { replace } => RowDraw::Uniform { replace },
            Self::Weighted {
                replace,
                max_degree,
            } => RowDraw::Weighted {
                replace,
                max_degree,
                weights: graph.weights().ok_or(SamplerConfigError::WeightsMissing)?,
            },
            Self::Temporal(strategy) => RowDraw::Temporal {
                strategy,
                timestamps: graph
                    .timestamps()
                    .ok_or(SamplerConfigError::TimestampsMissing)?,
            },
        })
    }
}

/// Which edges a sampled subgraph carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SubgraphType {
    /// Edges exactly as sampled.
    #[default]
    Directional,

    /// Every graph edge whose endpoints are both in the sampled node set,
    /// sampled or not. Under a temporal draw an edge is kept only when it
    /// predates its source node's bound.
    Induced,

    /// Sampled edges plus their reverses, coalesced so each ordered endpoint
    /// pair appears once. A reverse edge carries its forward edge's id.
    Bidirectional,
}

/// Derive a per-batch RNG seed, so a batch's sample depends on its position
/// in the stream and not on which thread drew it.
#[inline]
pub fn batch_seed(base: u64, batch_idx: u64) -> u64 {
    // SplitMix64 finalizer over base XOR index-scaled golden ratio.
    let mut z = base ^ batch_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Configuration for neighborhood sampling
#[derive(Debug, Clone)]
pub struct SamplingConfig {
    /// Neighbors to draw per node at each hop: `[25, 10]` draws 25 at hop 1
    /// and 10 at hop 2. [`ALL_NEIGHBORS`](super::ALL_NEIGHBORS) takes a whole
    /// row once, with or without replacement.
    pub fanout: Vec<usize>,

    /// How neighbors are drawn from a row.
    pub draw: Draw,

    /// Random seed for reproducibility. A fixed seed gives bit-identical
    /// output across runs, machines, and thread counts.
    pub seed: Option<u64>,

    /// Whether every hop re-expands all nodes seen so far rather than only
    /// the previous hop's new nodes.
    ///
    /// - `false` (default): each hop expands only the nodes the previous hop
    ///   discovered — PyG's neighbor-sampling semantics.
    /// - `true`: each hop also re-expands every earlier node, adding only
    ///   edges no earlier hop emitted.
    pub cumulative: bool,

    /// Which edges the subgraph carries (see [`SubgraphType`]).
    pub subgraph_type: SubgraphType,

    /// Whether to track global edge IDs (`e_id` in PyG).
    pub track_edge_ids: bool,

    /// Whether to give each seed its own subgraph, with no node shared
    /// between seeds. Temporal draws always do.
    pub disjoint: bool,

    /// Optional telemetry collector.
    pub telemetry: Option<Arc<SamplingTelemetry>>,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            fanout: vec![25, 10],
            draw: Draw::default(),
            seed: None,
            cumulative: false,
            subgraph_type: SubgraphType::Directional,
            track_edge_ids: true,
            disjoint: false,
            telemetry: None,
        }
    }
}

impl SamplingConfig {
    /// Whether draws are bounded in time.
    pub fn is_temporal(&self) -> bool {
        matches!(self.draw, Draw::Temporal(_))
    }

    /// Whether every seed gets its own subgraph, by request or because the
    /// draw is temporal.
    pub fn isolates_seeds(&self) -> bool {
        self.disjoint || self.is_temporal()
    }

    /// Check that `graph` carries the edge data the draw reads.
    pub(super) fn check(&self, graph: &Graph) -> Result<(), SamplerConfigError> {
        self.draw.bind(graph).map(|_| ())
    }

    /// The plan this config makes over `graph`.
    fn plan<'g>(&'g self, graph: &'g Graph) -> Result<Plan<'g>, SamplerConfigError> {
        Ok(Plan {
            fanout: &self.fanout,
            draw: self.draw.bind(graph)?,
            cumulative: self.cumulative,
            rewrite: match self.subgraph_type {
                SubgraphType::Directional => Rewrite::Keep,
                SubgraphType::Bidirectional => Rewrite::Mirror,
                SubgraphType::Induced => Rewrite::Induce(graph.csr_view()),
            },
            isolate: self.isolates_seeds(),
            telemetry: self.telemetry.as_deref(),
        })
    }
}

/// A config that asks for something the graph cannot provide.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplerConfigError {
    /// [`Draw::Weighted`] on a graph without edge weights.
    WeightsMissing,
    /// [`Draw::Temporal`] on a graph without edge timestamps.
    TimestampsMissing,
    /// A heterogeneous fanout for another number of edge types.
    EdgeTypeCount { fanout: usize, graph: usize },
}

impl std::fmt::Display for SamplerConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::WeightsMissing => {
                f.write_str("weighted sampling requested, but the graph has no edge weights")
            }
            Self::TimestampsMissing => f.write_str(
                "temporal sampling requested, but the graph has no edge timestamps — call \
                 Graph::set_timestamps() first",
            ),
            Self::EdgeTypeCount { fanout, graph } => write!(
                f,
                "fanout covers {fanout} edge types, but the graph has {graph}"
            ),
        }
    }
}

impl std::error::Error for SamplerConfigError {}

/// Why a batch could not be sampled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SampleError {
    /// The seeds were checked against more nodes than the sampler's graph has.
    SeedsExceedGraph {
        checked_against: usize,
        num_nodes: usize,
    },
    /// The seeds carry times, but the configured draw is not temporal.
    TimesWithoutTemporalDraw,
    /// `node`'s edge weights cannot form a distribution: one is negative or
    /// not finite, or none is positive.
    UnusableWeights { node: NodeId },
    /// The graph no longer provides what the config asks for.
    Config(SamplerConfigError),
}

impl std::fmt::Display for SampleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SeedsExceedGraph {
                checked_against,
                num_nodes,
            } => write!(
                f,
                "seeds were checked against {checked_against} nodes, but the graph has {num_nodes}"
            ),
            Self::TimesWithoutTemporalDraw => {
                f.write_str("input_times given, but the config sets no temporal_strategy")
            }
            Self::UnusableWeights { node } => write!(
                f,
                "edge weights of node {node} cannot be sampled from: every weight must be \
                 finite and non-negative, and at least one positive"
            ),
            Self::Config(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for SampleError {}

impl From<SamplerConfigError> for SampleError {
    fn from(e: SamplerConfigError) -> Self {
        Self::Config(e)
    }
}

/// Largest graph that gets the dense per-node dedup table, at one `u64` slot
/// per node — a 64 MiB allocation at this bound. Past it the sampler switches
/// to a hash map, whose footprint follows the sample rather than the graph.
///
/// The dense table wins at every sample density measured, so this is a
/// memory bound, not a speed one: scattered probes can fault in the whole
/// table, and every worker thread owns one.
pub(super) const DENSE_DEDUP_MAX_NODES: usize = 8 << 20;

/// A neighborhood sampler for GNN training.
///
/// Generic over how it holds the graph: borrow it (`&Graph`) for scoped use,
/// or own a handle (`Arc<Graph>`) to store the sampler anywhere.
pub struct NeighborSampler<G> {
    graph: G,
    config: SamplingConfig,
    kernel: Kernel,
}

impl<G: Deref<Target = Graph>> NeighborSampler<G> {
    /// Creates a sampler over `graph`.
    ///
    /// # Errors
    /// [`SamplerConfigError`] when the draw needs edge weights or timestamps
    /// the graph does not carry.
    pub fn new(graph: G, config: SamplingConfig) -> Result<Self, SamplerConfigError> {
        config.check(&graph)?;
        let seed = config.seed.unwrap_or_else(rand::random);
        let kernel = Kernel::new(graph.num_nodes(), seed, config.track_edge_ids);
        Ok(Self {
            graph,
            config,
            kernel,
        })
    }

    /// The graph being sampled.
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Restart the RNG at `seed` without rebuilding scratch buffers.
    #[inline]
    pub fn reseed(&mut self, seed: u64) {
        self.kernel.reseed(seed);
    }

    /// Sample k-hop neighborhoods of `seeds`.
    ///
    /// A seed listed twice shares one node, unless seeds are isolated
    /// ([`SamplingConfig::isolates_seeds`]): then each entry gets its own
    /// subgraph and the result carries a `batch` vector.
    ///
    /// # Errors
    /// See [`SampleError`].
    pub fn sample(&mut self, seeds: &Seeds) -> Result<SampledSubgraph, SampleError> {
        let graph: &Graph = &self.graph;
        seeds.fit(graph.num_nodes(), self.config.is_temporal())?;
        self.kernel
            .sample(&mut graph.csr_view(), &self.config.plan(graph)?, seeds)
    }
}

/// What each hop added, in PyG's layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HopCounts {
    /// `[seed nodes, hop 1, ..., hop k]`.
    pub nodes: Vec<usize>,
    /// `[hop 1, ..., hop k]`.
    pub edges: Vec<usize>,
}

/// A sampled subgraph.
///
/// Nodes come in stages: the seeds, then each hop's new nodes; directional
/// edges are ordered by hop the same way. Edge endpoints and seeds are local
/// indices into `nodes`.
#[derive(Debug, Clone)]
pub struct SampledSubgraph {
    /// Global node IDs.
    pub nodes: Vec<NodeId>,

    /// Edge sources in stored direction: the node whose row was expanded.
    pub edge_src_local: Vec<u32>,

    /// Edge destinations in stored direction: the neighbor drawn from the
    /// source's row.
    pub edge_dst_local: Vec<u32>,

    /// Global edge IDs (positions in the CSR edges array); empty when the
    /// config does not track them.
    pub edge_ids: Vec<u64>,

    /// Local index of each input seed, duplicates preserved.
    pub seed_indices: Vec<u32>,

    /// Per-hop counts. `None` for induced and bidirectional subgraphs, whose
    /// edges belong to no hop.
    pub hop_counts: Option<HopCounts>,

    /// The seed each node was sampled for, when seeds are isolated.
    pub batch: Option<Vec<u32>>,
}

impl SampledSubgraph {
    /// Returns the number of nodes in the subgraph
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Returns the number of edges in the subgraph
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.edge_src_local.len()
    }

    /// Returns the number of input seeds, duplicates included.
    #[inline]
    pub fn num_seeds(&self) -> usize {
        self.seed_indices.len()
    }

    /// Global IDs of the input seeds.
    pub fn seeds(&self) -> impl ExactSizeIterator<Item = NodeId> + '_ {
        self.seed_indices.iter().map(|&i| self.nodes[i as usize])
    }

    /// Edges as global `(source, destination)` IDs.
    pub fn edges(&self) -> impl ExactSizeIterator<Item = (NodeId, NodeId)> + '_ {
        self.edge_src_local
            .iter()
            .zip(&self.edge_dst_local)
            .map(|(&s, &d)| (self.nodes[s as usize], self.nodes[d as usize]))
    }
}

/// Parallel batch sampler for high-throughput GNN training.
///
/// Batches are sampled in parallel with Rayon. Each batch draws from its own
/// stream, derived from the configured seed and the batch's position among
/// every batch this sampler has handled (see [`batch_seed`]): a fixed `seed`
/// gives bit-identical output at any thread count, and successive calls
/// continue the stream instead of replaying it. Per-thread samplers — and
/// their node-sized dedup tables — persist across calls.
pub struct ParallelBatchSampler<G> {
    graph: G,
    config: SamplingConfig,
    base_seed: u64,
    /// Stream position of the next batch.
    next_batch: AtomicU64,
    /// Idle samplers, checked out one per running batch.
    pool: Mutex<Vec<NeighborSampler<G>>>,
}

impl<G: Deref<Target = Graph> + Clone + Send + Sync> ParallelBatchSampler<G> {
    /// Creates a parallel sampler over `graph`.
    ///
    /// # Errors
    /// See [`NeighborSampler::new`].
    pub fn new(graph: G, config: SamplingConfig) -> Result<Self, SamplerConfigError> {
        config.check(&graph)?;
        Ok(Self {
            graph,
            base_seed: config.seed.unwrap_or_else(rand::random),
            config,
            next_batch: AtomicU64::new(0),
            pool: Mutex::new(Vec::new()),
        })
    }

    /// The graph being sampled.
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Sample neighborhoods for multiple batches, in input order.
    ///
    /// # Errors
    /// The first [`SampleError`] any batch raised.
    pub fn sample_batches(&self, batches: &[Seeds]) -> Result<Vec<SampledSubgraph>, SampleError> {
        let first = self
            .next_batch
            .fetch_add(batches.len() as u64, Ordering::Relaxed);
        // One task per batch, so an expensive one holds up nothing else.
        batches
            .par_iter()
            .with_max_len(1)
            .enumerate()
            .map(|(i, seeds)| {
                let idle = self.pool().pop();
                let mut sampler = match idle {
                    Some(sampler) => sampler,
                    None => NeighborSampler::new(self.graph.clone(), self.config.clone())?,
                };
                sampler.reseed(batch_seed(self.base_seed, first + i as u64));
                let subgraph = sampler.sample(seeds);
                self.pool().push(sampler);
                subgraph
            })
            .collect()
    }

    fn pool(&self) -> std::sync::MutexGuard<'_, Vec<NeighborSampler<G>>> {
        self.pool.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::loader::{ALL_NEIGHBORS, SeedError};
    use rustc_hash::FxHashSet;

    const UNIFORM: Draw = Draw::Uniform { replace: false };
    const REPLACE: Draw = Draw::Uniform { replace: true };
    const LAST: Draw = Draw::Temporal(TemporalStrategy::Last);

    fn weighted(replace: bool, max_degree: usize) -> Draw {
        Draw::Weighted {
            replace,
            max_degree: NonZeroUsize::new(max_degree),
        }
    }

    fn recent(replace: bool, max_degree: usize) -> Draw {
        Draw::Temporal(TemporalStrategy::Uniform {
            replace,
            max_degree: NonZeroUsize::new(max_degree),
        })
    }

    fn config(fanout: &[usize], draw: Draw) -> SamplingConfig {
        SamplingConfig {
            fanout: fanout.to_vec(),
            draw,
            seed: Some(42),
            ..Default::default()
        }
    }

    fn sampler(graph: &Graph, config: SamplingConfig) -> NeighborSampler<&Graph> {
        NeighborSampler::new(graph, config).unwrap()
    }

    fn seeds(graph: &Graph, ids: &[NodeId]) -> Seeds {
        Seeds::new(ids.to_vec(), graph.num_nodes()).unwrap()
    }

    fn sample(graph: &Graph, config: SamplingConfig, ids: &[NodeId]) -> SampledSubgraph {
        sampler(graph, config).sample(&seeds(graph, ids)).unwrap()
    }

    fn sample_at(
        graph: &Graph,
        config: SamplingConfig,
        ids: &[NodeId],
        times: &[f64],
    ) -> SampledSubgraph {
        let seeds = seeds(graph, ids).with_times(times.to_vec()).unwrap();
        sampler(graph, config).sample(&seeds).unwrap()
    }

    fn destinations(sub: &SampledSubgraph) -> FxHashSet<NodeId> {
        sub.edges().map(|(_, d)| d).collect()
    }

    /// 0 -> 1, 2, 3; 1 -> 2, 3; 2 -> 3, 4; 3 -> 4; edge `i` at time `i + 1`.
    fn small_graph() -> Graph {
        let edges = [
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 2),
            (1, 3),
            (2, 3),
            (2, 4),
            (3, 4),
        ];
        let mut graph = Graph::from_edges(5, &edges, None).unwrap();
        graph
            .set_timestamps((1..=8).map(f64::from).collect())
            .unwrap();
        graph
    }

    /// Node 0 points at `1..=degree`.
    fn star(degree: u32, weights: Option<&[f32]>) -> Graph {
        let edges: Vec<(NodeId, NodeId)> = (1..=degree).map(|i| (0, i)).collect();
        Graph::from_edges(degree as usize + 1, &edges, weights).unwrap()
    }

    /// `graph` with these columns unchecked, as a file loaded without full
    /// validation can hold them.
    fn unvalidated(
        graph: &Graph,
        weights: Option<Vec<f32>>,
        timestamps: Option<Vec<f64>>,
    ) -> Graph {
        Graph::from_owned_parts(
            graph.offsets().to_vec(),
            graph.edges().to_vec(),
            weights,
            timestamps,
            crate::GraphValidationMode::OffsetsOnly,
        )
        .unwrap()
    }

    /// Every node has `degree` out-neighbors.
    fn ring_graph(num_nodes: u32, degree: u32) -> Graph {
        let edges: Vec<(NodeId, NodeId)> = (0..num_nodes)
            .flat_map(|s| (1..=degree).map(move |k| (s, (s + k * 7) % num_nodes)))
            .collect();
        Graph::from_edges(num_nodes as usize, &edges, None).unwrap()
    }

    fn xorshift(mut state: u64) -> impl FnMut(u64) -> u64 {
        move |below| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % below
        }
    }

    /// Skewed degrees up to 1000 over 5000 nodes, no parallel edges.
    pub(crate) fn skewed_graph() -> Graph {
        let mut next = xorshift(0x9E37_79B9_7F4A_7C15);
        let mut edges = Vec::new();
        for u in 0..5000u32 {
            let degree = match next(20) {
                0 => 400 + next(600),
                1..=4 => 40 + next(100),
                _ => 1 + next(12),
            };
            for _ in 0..degree {
                edges.push((u, next(5000) as u32));
            }
        }
        edges.sort_unstable();
        edges.dedup();
        let weights: Vec<f32> = (0..edges.len()).map(|i| 0.5 + (i % 9) as f32).collect();
        Graph::from_edges(5000, &edges, Some(&weights)).unwrap()
    }

    fn mix(hash: u64, value: u64) -> u64 {
        (hash ^ value).wrapping_mul(0x100_0000_01b3).rotate_left(17)
    }

    /// A seed pins the exact subgraph, not just its distribution: these
    /// fingerprints change only when seeded output does.
    #[test]
    fn seeded_output_is_pinned() {
        let graph = skewed_graph();
        let base = |draw| config(&[15, 10], draw);
        let with_type = |subgraph_type| SamplingConfig {
            subgraph_type,
            ..base(UNIFORM)
        };
        let cumulative = SamplingConfig {
            cumulative: true,
            ..base(UNIFORM)
        };
        let ids: Vec<NodeId> = (0..200).map(|i| (i * 37) % 5000).collect();
        for (name, config, expected) in [
            ("uniform", base(UNIFORM), 0xb5f8_b2d8_477d_5043_u64),
            ("replace", base(REPLACE), 0x136e_616c_3d2b_57ad),
            ("cumulative", cumulative, 0x9cd6_7eab_4a66_4821),
            ("weighted", base(weighted(false, 0)), 0x05ab_06b8_48e3_6530),
            (
                "weighted replace",
                base(weighted(true, 0)),
                0xb46b_dd66_0b54_9995,
            ),
            (
                "weighted capped",
                base(weighted(false, 100)),
                0xcdf9_1b51_693b_2df5,
            ),
            (
                "bidirectional",
                with_type(SubgraphType::Bidirectional),
                0xffb2_e9b0_50a5_f42d,
            ),
            (
                "induced",
                with_type(SubgraphType::Induced),
                0x0f1e_412c_a544_fe9b,
            ),
        ] {
            let mut sampler = sampler(&graph, config);
            let mut hash = 0;
            for _ in 0..3 {
                let sub = sampler.sample(&seeds(&graph, &ids)).unwrap();
                let locals = sub.edge_src_local.iter().chain(&sub.edge_dst_local);
                hash = sub
                    .nodes
                    .iter()
                    .chain(locals)
                    .fold(hash, |h, &x| mix(h, u64::from(x)));
                hash = sub.edge_ids.iter().fold(hash, |h, &x| mix(h, x));
            }
            assert_eq!(hash, expected, "{name}: got {hash:#018x}");
        }
    }

    #[test]
    fn replacement_decides_whether_neighbors_repeat() {
        let graph = small_graph();
        let sub = sample(&graph, config(&[2], UNIFORM), &[0]);
        assert_eq!((sub.num_seeds(), sub.num_edges()), (1, 2));
        assert_eq!(destinations(&sub).len(), 2);

        // A fanout past the degree takes each neighbor once, or keeps
        // drawing with replacement.
        let sub = sample(&graph, config(&[5], UNIFORM), &[0]);
        assert_eq!(destinations(&sub), FxHashSet::from_iter([1, 2, 3]));
        assert_eq!(sub.num_edges(), 3);
        let sub = sample(&graph, config(&[50], REPLACE), &[0]);
        assert_eq!(sub.num_edges(), 50);
    }

    /// `ALL_NEIGHBORS` takes each edge once under every draw.
    #[test]
    fn all_neighbors_takes_whole_rows_once() {
        let weights = [1.0, 0.0, 2.0, 1.0];
        let mut graph = star(4, Some(&weights));
        graph.set_timestamps(vec![4.0, 3.0, 2.0, 1.0]).unwrap();
        for (draw, expected) in [
            (UNIFORM, vec![1, 2, 3, 4]),
            (REPLACE, vec![1, 2, 3, 4]),
            (weighted(false, 0), vec![1, 3, 4]),
            (weighted(true, 0), vec![1, 3, 4]),
            (recent(false, 0), vec![1, 2, 3, 4]),
            (recent(true, 0), vec![1, 2, 3, 4]),
            (LAST, vec![1, 2, 3, 4]),
        ] {
            let sub = sample(&graph, config(&[ALL_NEIGHBORS], draw), &[0]);
            let mut got: Vec<NodeId> = sub.edges().map(|(_, d)| d).collect();
            got.sort_unstable();
            assert_eq!(got, expected, "{draw:?}");
        }
    }

    #[test]
    fn a_leaf_yields_only_itself() {
        let sub = sample(&small_graph(), config(&[2], UNIFORM), &[4]);
        assert_eq!((sub.num_nodes(), sub.num_edges()), (1, 0));
        let sub = sample(&small_graph(), config(&[2], UNIFORM), &[]);
        assert_eq!((sub.num_nodes(), sub.num_seeds()), (0, 0));
    }

    #[test]
    fn corrupt_destination_is_skipped() {
        let graph = Graph::from_csr_vecs(
            3,
            3,
            vec![0u64, 2, 2, 2],
            vec![1u32, 99u32],
            None,
            crate::GraphValidationMode::OffsetsOnly,
        )
        .unwrap();
        let sub = sample(&graph, config(&[10], UNIFORM), &[0]);
        assert_eq!(sub.edges().collect::<Vec<_>>(), vec![(0, 1)]);
    }

    /// Edge ids, local endpoints and global endpoints all name one edge.
    #[test]
    fn edge_ids_name_the_emitted_edges() {
        let graph = skewed_graph();
        let ids: Vec<NodeId> = (0..50).collect();
        for draw in [UNIFORM, REPLACE, weighted(false, 0), weighted(true, 64)] {
            for disjoint in [false, true] {
                let config = SamplingConfig {
                    disjoint,
                    ..config(&[8, 4], draw)
                };
                let sub = sample(&graph, config, &ids);
                assert!(sub.num_edges() > 100);
                assert_eq!(sub.edge_ids.len(), sub.num_edges());
                for ((s, d), &e) in sub.edges().zip(&sub.edge_ids) {
                    let row = graph.csr_view().neighbor_range(s);
                    assert!(row.contains(&(e as usize)), "{draw:?}: edge {e} not in {s}");
                    assert_eq!(graph.edges()[e as usize], d, "{draw:?}");
                }
                assert!(sub.seeds().eq(ids.iter().copied()));
            }
        }
    }

    #[test]
    fn untracked_edge_ids_stay_empty() {
        for subgraph_type in [
            SubgraphType::Directional,
            SubgraphType::Induced,
            SubgraphType::Bidirectional,
        ] {
            for disjoint in [false, true] {
                let config = SamplingConfig {
                    subgraph_type,
                    disjoint,
                    track_edge_ids: false,
                    ..config(&[2], UNIFORM)
                };
                let sub = sample(&small_graph(), config, &[0, 1]);
                assert!(sub.num_edges() > 0);
                assert!(sub.edge_ids.is_empty());
            }
        }
    }

    /// Induced returns every graph edge between sampled nodes, over the same
    /// nodes the directional pass discovers.
    #[test]
    fn induced_returns_every_edge_between_sampled_nodes() {
        let graph = ring_graph(200, 7);
        let ids: Vec<NodeId> = (0..16).collect();
        let base = config(&[4, 3, 2], UNIFORM);
        let directional = sample(&graph, base.clone(), &ids);
        let induced = sample(
            &graph,
            SamplingConfig {
                subgraph_type: SubgraphType::Induced,
                ..base
            },
            &ids,
        );
        assert_eq!(induced.nodes, directional.nodes);

        let members: FxHashSet<NodeId> = induced.nodes.iter().copied().collect();
        let expected: FxHashSet<(NodeId, NodeId)> = induced
            .nodes
            .iter()
            .flat_map(|&s| graph.neighbors(s).iter().map(move |&d| (s, d)))
            .filter(|(_, d)| members.contains(d))
            .collect();
        let got: FxHashSet<(NodeId, NodeId)> = induced.edges().collect();
        assert_eq!(got, expected);
        assert_eq!(got.len(), induced.num_edges(), "induced edge repeated");
        assert!(got.len() > directional.num_edges());
    }

    /// Bidirectional keeps each sampled pair once and adds the reverses that
    /// are missing, sharing the forward edge's id — also when the draw or
    /// the graph repeats an edge.
    #[test]
    fn bidirectional_holds_each_ordered_pair_once() {
        let mut parallel = vec![(0, 1), (0, 1), (0, 2), (1, 0)];
        parallel.extend((0..60).map(|s| (s, (s * 11 + 7) % 60)));
        let parallel = Graph::from_edges(60, &parallel, None).unwrap();
        let ids: Vec<NodeId> = (0..40).collect();
        for graph in [&parallel, &ring_graph(120, 5)] {
            for draw in [UNIFORM, REPLACE] {
                for disjoint in [false, true] {
                    let base = SamplingConfig {
                        disjoint,
                        ..config(&[6, 6], draw)
                    };
                    let forward = sample(graph, base.clone(), &ids);
                    let both = sample(
                        graph,
                        SamplingConfig {
                            subgraph_type: SubgraphType::Bidirectional,
                            ..base
                        },
                        &ids,
                    );
                    let locals = |sub: &SampledSubgraph| -> Vec<(u32, u32)> {
                        sub.edge_src_local
                            .iter()
                            .copied()
                            .zip(sub.edge_dst_local.iter().copied())
                            .collect()
                    };
                    let pairs: FxHashSet<(u32, u32)> = locals(&both).into_iter().collect();
                    assert_eq!(pairs.len(), both.num_edges(), "ordered pair repeated");
                    let expected: FxHashSet<(u32, u32)> = locals(&forward)
                        .into_iter()
                        .flat_map(|(s, d)| [(s, d), (d, s)])
                        .collect();
                    assert_eq!(pairs, expected);
                    for ((s, d), &e) in both.edges().zip(&both.edge_ids) {
                        let row = |n| graph.csr_view().neighbor_range(n);
                        let stored =
                            |s, d| row(s).contains(&(e as usize)) && graph.edges()[e as usize] == d;
                        assert!(stored(s, d) || stored(d, s), "id {e} names another edge");
                    }
                }
            }
        }
    }

    /// Per-hop counts exist only where edges still belong to hops.
    #[test]
    fn hop_counts_describe_the_returned_subgraph() {
        let graph = ring_graph(400, 6);
        for (disjoint, first) in [(false, 3), (true, 4)] {
            let base = SamplingConfig {
                disjoint,
                ..config(&[3, 2], UNIFORM)
            };
            let sub = sample(&graph, base.clone(), &[5, 6, 5, 7]);
            let counts = sub.hop_counts.as_ref().unwrap();
            assert_eq!((counts.nodes.len(), counts.edges.len()), (3, 2));
            assert_eq!(counts.nodes[0], first);
            assert_eq!(counts.nodes.iter().sum::<usize>(), sub.num_nodes());
            assert_eq!(counts.edges.iter().sum::<usize>(), sub.num_edges());

            // PyG's trimming drops the last hop's edges and nodes: what is
            // left must not refer to them.
            let nodes_left = counts.nodes[0] + counts.nodes[1];
            for i in 0..counts.edges[0] {
                assert!((sub.edge_src_local[i] as usize) < counts.nodes[0]);
                assert!((sub.edge_dst_local[i] as usize) < nodes_left);
            }

            for subgraph_type in [SubgraphType::Induced, SubgraphType::Bidirectional] {
                let config = SamplingConfig {
                    subgraph_type,
                    ..base.clone()
                };
                assert_eq!(sample(&graph, config, &[5, 6]).hop_counts, None);
            }
        }
    }

    /// Seeds come first whatever the mode, one entry per input seed when
    /// they are isolated.
    #[test]
    fn isolated_seeds_lead_and_share_nothing() {
        let graph = small_graph();
        for draw in [UNIFORM, recent(false, 0), LAST] {
            let config = SamplingConfig {
                disjoint: true,
                ..config(&[10, 10], draw)
            };
            let ids = [0, 1, 0, 2];
            let sub = sample(&graph, config, &ids);
            let batch = sub.batch.as_ref().unwrap();
            assert_eq!(batch.len(), sub.num_nodes());
            assert_eq!(&sub.nodes[..4], &ids);
            assert_eq!(&batch[..4], &[0, 1, 2, 3]);
            assert_eq!(sub.seed_indices, vec![0, 1, 2, 3]);
            for (&s, &d) in sub.edge_src_local.iter().zip(&sub.edge_dst_local) {
                assert_eq!(batch[s as usize], batch[d as usize], "edge crosses seeds");
            }
            // Within one seed's subgraph no node repeats.
            let entries: FxHashSet<(u32, NodeId)> = batch
                .iter()
                .copied()
                .zip(sub.nodes.iter().copied())
                .collect();
            assert_eq!(entries.len(), sub.num_nodes());
        }
    }

    /// Isolating seeds changes only the layout: each seed's subgraph is what
    /// a sampler continuing the same stream draws for that seed alone.
    #[test]
    fn isolated_subgraphs_match_single_seed_samples() {
        let graph = skewed_graph();
        for subgraph_type in [
            SubgraphType::Directional,
            SubgraphType::Induced,
            SubgraphType::Bidirectional,
        ] {
            let alone = SamplingConfig {
                subgraph_type,
                ..config(&[6, 4], UNIFORM)
            };
            let ids: Vec<NodeId> = (100..130).collect();
            let together = sample(
                &graph,
                SamplingConfig {
                    disjoint: true,
                    ..alone.clone()
                },
                &ids,
            );
            let batch = together.batch.as_ref().unwrap();
            let mut one = sampler(&graph, alone);
            for (b, &id) in ids.iter().enumerate() {
                let single = one.sample(&seeds(&graph, &[id])).unwrap();
                let nodes: Vec<NodeId> = (0..together.num_nodes())
                    .filter(|&i| batch[i] == b as u32)
                    .map(|i| together.nodes[i])
                    .collect();
                assert_eq!(nodes, single.nodes);
                let picked: Vec<usize> = (0..together.num_edges())
                    .filter(|&i| batch[together.edge_src_local[i] as usize] == b as u32)
                    .collect();
                let ids: Vec<u64> = picked.iter().map(|&i| together.edge_ids[i]).collect();
                assert_eq!(ids, single.edge_ids);
            }
        }
    }

    #[test]
    fn repeated_seeds_share_a_node_and_expand_once() {
        let sub = sample(&small_graph(), config(&[10], UNIFORM), &[0, 0, 1]);
        assert_eq!(sub.seed_indices, vec![0, 0, 1]);
        assert_eq!(sub.num_edges(), 5);
        assert!(sub.batch.is_none());
    }

    /// Uniform draws cover a hub's whole row and never count as capped.
    #[test]
    fn hub_uniform_draws_cover_the_whole_row() {
        let graph = star(2_000, None);
        let telemetry = Arc::new(SamplingTelemetry::new());
        let mut sampler = sampler(
            &graph,
            SamplingConfig {
                telemetry: Some(Arc::clone(&telemetry)),
                ..config(&[10], UNIFORM)
            },
        );
        let mut halves = [0usize; 2];
        for _ in 0..400 {
            for &e in &sampler.sample(&seeds(&graph, &[0])).unwrap().edge_ids {
                halves[usize::from(e >= 1_000)] += 1;
            }
        }
        assert_eq!(halves[0] + halves[1], 4_000);
        for h in halves {
            assert!((1_800..=2_200).contains(&h), "row halves drawn {halves:?}");
        }
        assert_eq!(telemetry.summary().hub_nodes_capped, 0);
    }

    /// A capped hub draws from random positions, not a prefix of its row.
    #[test]
    fn hub_weighted_cap_draws_random_positions() {
        let graph = star(5_000, Some(&[1.0; 5_000]));
        for replace in [false, true] {
            let telemetry = Arc::new(SamplingTelemetry::new());
            let mut sampler = sampler(
                &graph,
                SamplingConfig {
                    telemetry: Some(Arc::clone(&telemetry)),
                    ..config(&[20], weighted(replace, 50))
                },
            );
            let mut max_eid = 0;
            for _ in 0..20 {
                let sub = sampler.sample(&seeds(&graph, &[0])).unwrap();
                assert_eq!(sub.num_edges(), 20);
                for ((_, d), &e) in sub.edges().zip(&sub.edge_ids) {
                    assert_eq!(graph.neighbors(0)[e as usize], d);
                    max_eid = max_eid.max(e);
                }
            }
            assert!(max_eid >= 50, "weighted cap stayed in the row prefix");
            assert_eq!(telemetry.summary().hub_nodes_capped, 20);
        }
    }

    /// Draw frequencies follow the weights, and weight zero is never drawn.
    #[test]
    fn weighted_draws_follow_the_weights() {
        let graph = star(5, Some(&[1.0, 0.0, 2.0, 5.0, 0.0]));
        for replace in [true, false] {
            let mut sampler = sampler(&graph, config(&[1], weighted(replace, 0)));
            let mut hits = [0u32; 5];
            for _ in 0..8_000 {
                let sub = sampler.sample(&seeds(&graph, &[0])).unwrap();
                hits[sub.edge_ids[0] as usize] += 1;
            }
            for (hit, expected) in hits.iter().zip([1_000, 0, 2_000, 5_000, 0]) {
                assert!(hit.abs_diff(expected) <= expected / 5, "{hits:?}");
            }
            // More picks than positive weights: only those come back.
            let sub = sample(&graph, config(&[4], weighted(false, 0)), &[0]);
            assert_eq!(destinations(&sub), FxHashSet::from_iter([1, 3, 4]));
        }
    }

    /// A row whose weights are no distribution is an error naming the node,
    /// under every weighted draw.
    #[test]
    fn unusable_weights_are_an_error() {
        for bad in [f32::NAN, f32::INFINITY, -1.0] {
            let graph = unvalidated(&star(4, None), Some(vec![1.0, bad, 1.0, 1.0]), None);
            for draw in [weighted(true, 0), weighted(false, 0)] {
                for fanout in [2, ALL_NEIGHBORS] {
                    assert_eq!(
                        sampler(&graph, config(&[fanout], draw))
                            .sample(&seeds(&graph, &[0]))
                            .unwrap_err(),
                        SampleError::UnusableWeights { node: 0 }
                    );
                }
            }
        }
        let graph = star(4, Some(&[0.0; 4]));
        assert_eq!(
            sampler(&graph, config(&[2], weighted(true, 0)))
                .sample(&seeds(&graph, &[0]))
                .unwrap_err(),
            SampleError::UnusableWeights { node: 0 }
        );
    }

    #[test]
    fn temporal_draws_reach_only_earlier_edges() {
        let graph = small_graph();
        for draw in [recent(false, 0), recent(false, 1_000), LAST] {
            let sub = sample_at(&graph, config(&[10], draw), &[0], &[2.5]);
            assert_eq!(destinations(&sub), FxHashSet::from_iter([1, 2]), "{draw:?}");
            let sub = sample_at(&graph, config(&[10], draw), &[0], &[0.5]);
            assert_eq!((sub.num_nodes(), sub.num_edges()), (1, 0));
        }
        // The two most recent of three.
        let sub = sample_at(&graph, config(&[2], LAST), &[0], &[3.5]);
        assert_eq!(destinations(&sub), FxHashSet::from_iter([2, 3]));
    }

    /// Without times every seed is unbounded, even one that an earlier seed
    /// of the batch reaches through an old edge.
    #[test]
    fn temporal_seeds_never_bound_each_other() {
        // 1 -> 0 at t=10; 0 -> 2..=6 at t=50.
        let edges = [(0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (1, 0)];
        let mut graph = Graph::from_edges(7, &edges, None).unwrap();
        graph
            .set_timestamps(vec![50.0, 50.0, 50.0, 50.0, 50.0, 10.0])
            .unwrap();
        for draw in [recent(false, 0), LAST] {
            for ids in [[0, 1], [1, 0]] {
                for times in [None, Some(vec![100.0; 2])] {
                    let mut batch = seeds(&graph, &ids);
                    if let Some(times) = times {
                        batch = batch.with_times(times).unwrap();
                    }
                    let sub = sampler(&graph, config(&[5, 5], draw))
                        .sample(&batch)
                        .unwrap();
                    let zero = ids.iter().position(|&id| id == 0).unwrap() as u32;
                    let drawn = sub.edge_src_local.iter().filter(|&&s| s == zero).count();
                    assert_eq!(drawn, 5, "{draw:?} {ids:?}");
                    // 1 reaches 0 as of t=10, before any of 0's edges.
                    let one = 1 - zero;
                    let batch = sub.batch.as_ref().unwrap();
                    let from_one = (0..sub.num_edges())
                        .filter(|&i| batch[sub.edge_src_local[i] as usize] == one)
                        .count();
                    assert_eq!(from_one, 1, "{draw:?} {ids:?}");
                }
            }
        }
    }

    /// No message a seed can receive over the sampled edges is dated at or
    /// after the seed's time.
    #[test]
    fn temporal_batches_leak_nothing_from_the_future() {
        // A=0, B=1, C=2, X=3, Y=4.
        let edges = [(0, 2), (1, 3), (2, 3), (3, 4)];
        let mut graph = Graph::from_edges(5, &edges, None).unwrap();
        graph.set_timestamps(vec![4.0, 9.0, 3.0, 8.0]).unwrap();
        for draw in [recent(false, 0), LAST] {
            for (ids, times) in [([1, 0], [10.0, 5.0]), ([0, 1], [5.0, 10.0])] {
                let sub = sample_at(&graph, config(&[4, 4, 4], draw), &ids, &times);
                let batch = sub.batch.as_ref().unwrap();
                let ts = graph.timestamps().unwrap();
                let mut late_edge = false;
                for (i, &e) in sub.edge_ids.iter().enumerate() {
                    let seed = batch[sub.edge_src_local[i] as usize] as usize;
                    assert!(ts[e as usize] < times[seed], "{ids:?}: edge {e} leaks");
                    late_edge |= ts[e as usize] == 8.0;
                }
                assert!(late_edge, "{ids:?}: B lost an edge it may see");
            }
        }
    }

    /// A node looks back from the earliest edge that reached it, and the
    /// induced edge set applies the same bound — NaN timestamps included.
    #[test]
    fn a_reached_node_is_bounded_by_the_edge_that_reached_it() {
        let edges = [(0, 1), (0, 2), (1, 3), (1, 4)];
        let mut graph = Graph::from_edges(5, &edges, None).unwrap();
        graph.set_timestamps(vec![10.0, 20.0, 5.0, 15.0]).unwrap();
        let sub = sample_at(&graph, config(&[10, 10], recent(false, 0)), &[0], &[25.0]);
        assert_eq!(destinations(&sub), FxHashSet::from_iter([1, 2, 3]));

        // Two edges reach node 1 in one hop: the earlier one bounds it.
        let edges = [(0, 1), (0, 1), (1, 2)];
        let mut graph = Graph::from_edges(3, &edges, None).unwrap();
        graph.set_timestamps(vec![9.0, 3.0, 5.0]).unwrap();
        let sub = sample(&graph, config(&[10, 10], recent(false, 0)), &[0]);
        assert_eq!(sub.num_edges(), 2);

        let edges = [(0, 1), (0, 2), (1, 2), (2, 0), (2, 1)];
        let graph = unvalidated(
            &Graph::from_edges(3, &edges, None).unwrap(),
            None,
            Some(vec![1.0, 2.0, 5.0, f64::NAN, 0.5]),
        );
        let induced = SamplingConfig {
            subgraph_type: SubgraphType::Induced,
            ..config(&[10], recent(false, 0))
        };
        let sub = sample_at(&graph, induced, &[0], &[3.0]);
        let pairs: FxHashSet<_> = sub.edges().collect();
        assert_eq!(pairs, FxHashSet::from_iter([(0, 1), (0, 2), (2, 1)]));
    }

    /// A long row stored in time order is searched instead of scanned, with
    /// the same result as any other order.
    #[test]
    fn time_sorted_hubs_draw_like_unsorted_ones() {
        let degree = 5_000u32;
        let ascending: Vec<f64> = (0..degree).map(f64::from).collect();
        let descending: Vec<f64> = ascending.iter().rev().copied().collect();
        for times in [ascending, descending] {
            let mut graph = star(degree, None);
            graph.set_timestamps(times.clone()).unwrap();
            let latest = |sub: &SampledSubgraph| -> Vec<f64> {
                let mut t: Vec<f64> = sub.edge_ids.iter().map(|&e| times[e as usize]).collect();
                t.sort_by(f64::total_cmp);
                t
            };
            let sub = sample_at(&graph, config(&[3], LAST), &[0], &[1_000.0]);
            assert_eq!(latest(&sub), vec![997.0, 998.0, 999.0]);

            let mut sampler = sampler(&graph, config(&[10], recent(false, 0)));
            let batch = seeds(&graph, &[0]).with_times(vec![1_000.0]).unwrap();
            let mut low = 0;
            for _ in 0..400 {
                let sub = sampler.sample(&batch).unwrap();
                let t = latest(&sub);
                assert_eq!(t.len(), 10);
                assert!(t.windows(2).all(|w| w[0] < w[1]) && t[9] < 1_000.0);
                low += t.iter().filter(|&&t| t < 500.0).count();
            }
            assert!(
                (1_800..=2_200).contains(&low),
                "{low} of 4000 in lower half"
            );
        }
    }

    #[test]
    fn temporal_uniform_honors_replacement() {
        let sub = sample(&small_graph(), config(&[50], recent(true, 0)), &[0]);
        assert_eq!(sub.num_edges(), 50);
    }

    #[test]
    fn temporal_times_bound_each_seed_entry() {
        // 0 -> 1 (t=3), 0 -> 2 (t=10); 3 -> 4 (t=1), 3 -> 5 (t=6)
        let edges = [(0, 1), (0, 2), (3, 4), (3, 5)];
        let mut graph = Graph::from_edges(6, &edges, None).unwrap();
        graph.set_timestamps(vec![3.0, 10.0, 1.0, 6.0]).unwrap();
        let cfg = config(&[10], recent(false, 0));
        let sub = sample_at(&graph, cfg.clone(), &[3, 0], &[5.0, 20.0]);
        assert_eq!(destinations(&sub), FxHashSet::from_iter([4, 1, 2]));
        // The same node twice, at different times.
        let sub = sample_at(&graph, cfg, &[0, 0], &[50.0, 5.0]);
        assert_eq!(sub.seed_indices, vec![0, 1]);
        let from = |b| sub.edge_src_local.iter().filter(|&&s| s == b).count();
        assert_eq!((from(0), from(1)), (2, 1));
    }

    /// Cumulative mode re-expands earlier nodes but never emits an edge in
    /// two hops.
    #[test]
    fn cumulative_mode_emits_each_edge_once() {
        let graph = ring_graph(300, 8);
        for draw in [UNIFORM, REPLACE] {
            let config = SamplingConfig {
                cumulative: true,
                ..config(&[25, 10, 5], draw)
            };
            let sub = sample(&graph, config, &[0, 1, 2]);
            if draw == UNIFORM {
                let ids: FxHashSet<u64> = sub.edge_ids.iter().copied().collect();
                assert_eq!(ids.len(), sub.num_edges(), "an edge repeated");
            }
            let mut seen: FxHashSet<u64> = FxHashSet::default();
            let mut at = 0;
            for &count in &sub.hop_counts.as_ref().unwrap().edges {
                let hop: FxHashSet<u64> = sub.edge_ids[at..at + count].iter().copied().collect();
                assert!(seen.is_disjoint(&hop), "a later hop re-emitted an edge");
                seen.extend(hop);
                at += count;
            }
        }
    }

    /// By default each node is expanded in exactly one hop.
    #[test]
    fn frontier_mode_expands_each_node_once() {
        let graph = ring_graph(400, 6);
        let sub = sample(&graph, config(&[10, 10, 10], UNIFORM), &[0]);
        let ids: FxHashSet<u64> = sub.edge_ids.iter().copied().collect();
        assert_eq!(ids.len(), sub.num_edges());
        for s in sub.edges().map(|(s, _)| s).collect::<FxHashSet<_>>() {
            let from_s = sub.edges().filter(|&(x, _)| x == s).count();
            assert_eq!(from_s, graph.degree(s), "node {s} expanded more than once");
        }
    }

    #[test]
    fn telemetry_counts_every_mode() {
        for disjoint in [false, true] {
            let telemetry = Arc::new(SamplingTelemetry::new());
            let config = SamplingConfig {
                disjoint,
                telemetry: Some(Arc::clone(&telemetry)),
                ..config(&[2], UNIFORM)
            };
            let sub = sample(&small_graph(), config, &[0, 1]);
            let summary = telemetry.summary();
            assert_eq!(summary.total_samples, 1);
            assert_eq!(summary.total_nodes_sampled, sub.num_nodes() as u64);
            assert_eq!(summary.total_edges_sampled, sub.num_edges() as u64);
        }
    }

    /// A fanout far past any degree costs no more than the row it reads.
    #[test]
    fn scratch_does_not_scale_with_the_fanout() {
        let graph = star(3, None);
        for fanout in [1 << 40, usize::MAX - 1, ALL_NEIGHBORS] {
            let mut sampler = sampler(&graph, config(&[fanout, fanout], UNIFORM));
            assert_eq!(sampler.sample(&seeds(&graph, &[0])).unwrap().num_edges(), 3);
        }
    }

    fn fingerprint(subs: &[SampledSubgraph]) -> Vec<(Vec<NodeId>, Vec<u64>)> {
        subs.iter()
            .map(|s| (s.nodes.clone(), s.edge_ids.clone()))
            .collect()
    }

    /// Output depends on the seed and batch positions only, and a second
    /// call continues the stream instead of replaying the first.
    #[test]
    fn parallel_output_is_the_same_at_any_thread_count() {
        let graph = Arc::new(ring_graph(500, 12));
        for disjoint in [false, true] {
            let config = SamplingConfig {
                disjoint,
                ..config(&[4, 3], UNIFORM)
            };
            let batches: Vec<Seeds> = (0..24)
                .map(|b| {
                    let ids: Vec<NodeId> = (0..8).map(|i| (b * 17 + i * 5) % 500).collect();
                    seeds(&graph, &ids)
                })
                .collect();
            let run = |threads: usize| {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                pool.install(|| {
                    let s = ParallelBatchSampler::new(Arc::clone(&graph), config.clone()).unwrap();
                    let first = s.sample_batches(&batches).unwrap();
                    let second = s.sample_batches(&batches).unwrap();
                    assert!(first.iter().all(|s| s.batch.is_some() == disjoint));
                    (fingerprint(&first), fingerprint(&second))
                })
            };
            let (one_a, one_b) = run(1);
            assert_eq!((&one_a, &one_b), (&run(4).0, &run(4).1));
            assert_ne!(one_a, one_b, "second call replayed the first");
        }
    }

    /// Equal batches draw independently, and carry their times with them.
    #[test]
    fn parallel_batches_have_their_own_streams_and_times() {
        let graph = ring_graph(500, 30);
        let s = ParallelBatchSampler::new(&graph, config(&[5], UNIFORM)).unwrap();
        let subs = s
            .sample_batches(&vec![seeds(&graph, &[3, 9, 27]); 16])
            .unwrap();
        let distinct: FxHashSet<Vec<u64>> = subs.into_iter().map(|s| s.edge_ids).collect();
        assert!(distinct.len() > 1, "every batch drew the same sample");

        let graph = small_graph();
        let s = ParallelBatchSampler::new(&graph, config(&[10], LAST)).unwrap();
        let at = |t| seeds(&graph, &[0]).with_times(vec![t]).unwrap();
        let subs = s.sample_batches(&[at(1.5), at(3.5)]).unwrap();
        assert_eq!((subs[0].num_edges(), subs[1].num_edges()), (1, 3));
    }

    #[test]
    fn batch_seeds_are_stable_and_distinct() {
        assert_eq!(batch_seed(42, 0), batch_seed(42, 0));
        assert_ne!(batch_seed(42, 0), batch_seed(42, 1));
        assert_ne!(batch_seed(1, 0), batch_seed(2, 0));
    }

    #[test]
    fn seeds_are_checked_where_they_enter() {
        assert_eq!(
            Seeds::new(vec![0, 4, 5, 9], 5),
            Err(SeedError::OutOfRange {
                position: 2,
                seed: 5,
                num_nodes: 5
            })
        );
        let two = || Seeds::new(vec![4, 0], 5).unwrap();
        assert_eq!(
            two().with_times(vec![1.0]),
            Err(SeedError::TimesLength { seeds: 2, times: 1 })
        );
        assert_eq!(
            two().with_times(vec![1.0, f64::NAN]),
            Err(SeedError::TimeIsNan { position: 1 })
        );

        let graph = small_graph();
        let mut plain = sampler(&graph, config(&[2], UNIFORM));
        assert_eq!(
            plain
                .sample(&two().with_times(vec![1.0, 2.0]).unwrap())
                .unwrap_err(),
            SampleError::TimesWithoutTemporalDraw
        );
        assert_eq!(
            plain
                .sample(&Seeds::new(vec![0], 100).unwrap())
                .unwrap_err(),
            SampleError::SeedsExceedGraph {
                checked_against: 100,
                num_nodes: 5
            }
        );
    }

    #[test]
    fn construction_needs_the_data_the_draw_reads() {
        let bare = star(2, None);
        assert_eq!(
            NeighborSampler::new(&bare, config(&[2], LAST)).err(),
            Some(SamplerConfigError::TimestampsMissing)
        );
        assert_eq!(
            ParallelBatchSampler::new(&bare, config(&[2], weighted(false, 0))).err(),
            Some(SamplerConfigError::WeightsMissing)
        );
    }
}
