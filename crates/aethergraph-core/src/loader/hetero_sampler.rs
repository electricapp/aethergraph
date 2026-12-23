//! Heterogeneous neighborhood sampling for multi-relational GNN training.
//!
//! Sampling follows PyG's heterogeneous neighbor sampler: a node of type `T`
//! is expanded along every edge type whose destination is `T`, drawing from
//! the sources with an edge into it. Each sampled edge therefore keeps its
//! stored direction, with the expanded node as destination, so messages
//! passed along `edge_index` flow toward the seeds.
//!
//! Scratch is reused across calls; the per-type output buffers are handed
//! out and replaced, sized from what the call produced.

use crate::graph::NodeId;
use crate::graph::hetero::{EdgeTypeId, HeteroGraph, InAdjacency, NodeTypeId};
use crate::internal::genstamp::{FRONTIER_PREFETCH_DIST, NodeSet, Picker};
use crate::internal::prefetch::prefetch_read;
use crate::loader::planned_capacity;
use crate::loader::sampler::{SampleError, SamplerConfigError};
use crate::loader::seeds::Seeds;
use std::ops::Deref;

/// Node types with at most this many nodes get the dense dedup table, at
/// eight bytes per node; larger ones get a hash map. At typical batch sizes
/// the two probe equally fast around this bound, so memory decides.
const DENSE_DEDUP_MAX_NODES: usize = 1 << 20;

/// Picks gathered before they are resolved, so their cache misses overlap.
const PICK_BLOCK: usize = 256;

/// Draws per expanded destination node, for every edge type and hop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeteroFanout {
    /// `[edge type][hop]`, row-major.
    draws: Box<[usize]>,
    hops: usize,
}

/// The rows given to [`HeteroFanout::new`] differ in length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RaggedFanout {
    pub edge_type: usize,
    pub hops: usize,
    pub expected: usize,
}

impl std::fmt::Display for RaggedFanout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "edge type {} has a fanout for {} hops, expected {}",
            self.edge_type, self.hops, self.expected
        )
    }
}

impl std::error::Error for RaggedFanout {}

impl HeteroFanout {
    /// `rows[edge_type][hop]`: sources to draw per expanded node, where
    /// [`ALL_NEIGHBORS`](super::ALL_NEIGHBORS) takes every source once.
    ///
    /// # Errors
    /// [`RaggedFanout`] unless every edge type covers the same hops.
    pub fn new(rows: &[Vec<usize>]) -> Result<Self, RaggedFanout> {
        let hops = rows.first().map_or(0, Vec::len);
        if let Some(edge_type) = rows.iter().position(|r| r.len() != hops) {
            return Err(RaggedFanout {
                edge_type,
                hops: rows[edge_type].len(),
                expected: hops,
            });
        }
        Ok(Self {
            draws: rows.concat().into_boxed_slice(),
            hops,
        })
    }

    pub fn num_hops(&self) -> usize {
        self.hops
    }

    pub fn num_edge_types(&self) -> usize {
        self.draws.len().checked_div(self.hops).unwrap_or(0)
    }

    #[inline(always)]
    fn at(&self, edge_type: EdgeTypeId, hop: usize) -> usize {
        self.draws[edge_type as usize * self.hops + hop]
    }
}

/// Configuration for heterogeneous sampling. Every draw is uniform and
/// O(fanout) at any degree.
#[derive(Debug, Clone)]
pub struct HeteroSamplingConfig {
    pub fanout: HeteroFanout,
    pub replace: bool,
    pub seed: Option<u64>,
}

/// Result of heterogeneous neighborhood sampling.
///
/// Edges are stored with **local indices** (into the per-type `nodes` vecs)
/// in the edge type's stored direction: `edge_src_local[et]` indexes
/// `nodes[src_type]` (the sampled neighbor) and `edge_dst_local[et]` indexes
/// `nodes[dst_type]` (the expanded node). Stacked as `[src; dst]` they are
/// PyG's `edge_index` for that edge type.
#[derive(Debug, Clone)]
pub struct HeteroSampledSubgraph {
    /// Per-node-type sampled node IDs (global, in discovery order).
    pub nodes: Vec<Vec<NodeId>>,
    /// Per-edge-type source local indices (index into `nodes[src_type]`).
    pub edge_src_local: Vec<Vec<u32>>,
    /// Per-edge-type destination local indices (index into `nodes[dst_type]`).
    pub edge_dst_local: Vec<Vec<u32>>,
    /// Per-edge-type positions in the edge type's [`InAdjacency`].
    pub edge_ids: Vec<Vec<u64>>,
    pub seed_type: NodeTypeId,
    /// Local index of each seed into `nodes[seed_type]`, one entry per
    /// input seed (duplicates preserved).
    pub seed_indices: Vec<u32>,
    /// Per node type, `[seeds, hop 1, ..., hop k]` new nodes.
    pub num_sampled_nodes: Vec<Vec<usize>>,
    /// Per edge type, `[hop 1, ..., hop k]` edges.
    pub num_sampled_edges: Vec<Vec<usize>>,
}

impl HeteroSampledSubgraph {
    /// Global IDs of the input seeds.
    pub fn seeds(&self) -> impl ExactSizeIterator<Item = NodeId> + '_ {
        let nodes = &self.nodes[self.seed_type as usize];
        self.seed_indices.iter().map(|&i| nodes[i as usize])
    }
}

/// Edges sampled along one edge type.
#[derive(Default)]
struct TypedEdges {
    src: Vec<u32>,
    dst: Vec<u32>,
    ids: Vec<u64>,
}

/// One drawn edge: its type, its expanded node, and its entry and position
/// in the edge type's incoming adjacency.
struct TypedPick<'g> {
    edge_type: EdgeTypeId,
    dst: u32,
    source: &'g NodeId,
    position: u64,
}

/// Heterogeneous neighborhood sampler.
///
/// Generic over how it holds the graph: borrow it (`&HeteroGraph`) for
/// scoped use, or own a handle (`Arc<HeteroGraph>`) to store the sampler
/// anywhere.
pub struct HeteroNeighborSampler<G> {
    graph: G,
    config: HeteroSamplingConfig,
    state: State,
}

/// Everything a sampling call mutates, plus the schema lookups it reads.
struct State {
    picker: Picker,
    /// Per node type.
    nodes: Vec<NodeSet>,
    /// Per edge type.
    edges: Vec<TypedEdges>,
    /// `(type, global id, local index)`.
    frontier: Vec<(NodeTypeId, NodeId, u32)>,
    next_frontier: Vec<(NodeTypeId, NodeId, u32)>,
    /// Edge types into each node type.
    in_edge_types: Vec<Vec<EdgeTypeId>>,
    /// Source type per edge type.
    src_types: Vec<NodeTypeId>,
}

impl<G: Deref<Target = HeteroGraph>> HeteroNeighborSampler<G> {
    /// Build a sampler. The first sampler on a graph builds the graph's
    /// incoming adjacency (see [`HeteroGraph::in_adjacency`]); later ones
    /// share it.
    ///
    /// # Errors
    /// [`SamplerConfigError::EdgeTypeCount`] unless the fanout covers exactly
    /// the graph's edge types.
    pub fn new(graph: G, config: HeteroSamplingConfig) -> Result<Self, SamplerConfigError> {
        check_config(&graph, &config)?;
        let node_types = 0..graph.node_type_count() as NodeTypeId;
        let edge_types = 0..graph.edge_type_count() as EdgeTypeId;
        graph.in_adjacency();
        let state = State {
            picker: Picker::new(config.seed.unwrap_or_else(rand::random)),
            nodes: node_types
                .clone()
                .map(|nt| NodeSet::new(graph.num_nodes(nt), DENSE_DEDUP_MAX_NODES))
                .collect(),
            edges: edge_types.clone().map(|_| TypedEdges::default()).collect(),
            frontier: Vec::new(),
            next_frontier: Vec::new(),
            in_edge_types: node_types.map(|nt| graph.edge_types_for_dst(nt)).collect(),
            src_types: edge_types
                .map(|et| graph.edge_type_meta(et).src_type)
                .collect(),
        };
        Ok(Self {
            graph,
            config,
            state,
        })
    }

    /// The graph being sampled.
    pub fn graph(&self) -> &HeteroGraph {
        &self.graph
    }

    /// Restart the RNG without rebuilding scratch (see [`super::batch_seed`]).
    #[inline]
    pub fn reseed(&mut self, seed: u64) {
        self.state.picker.reseed(seed);
    }

    /// Sample from checked seeds of `seed_type`. A seed listed twice shares
    /// one node and is expanded once.
    ///
    /// # Errors
    /// [`SampleError::SeedsExceedGraph`] when `seeds` were checked against
    /// more nodes than `seed_type` has, and
    /// [`SampleError::TimesWithoutTemporalDraw`] when they carry times.
    ///
    /// # Panics
    /// When `seed_type` is not a node type of the graph.
    pub fn sample(
        &mut self,
        seed_type: NodeTypeId,
        seeds: &Seeds,
    ) -> Result<HeteroSampledSubgraph, SampleError> {
        seeds.fit(self.graph.num_nodes(seed_type), false)?;
        Ok(self
            .state
            .sample(self.graph.in_adjacency(), &self.config, seed_type, seeds))
    }
}

/// Check that `config` covers `graph`'s schema.
pub(super) fn check_config(
    graph: &HeteroGraph,
    config: &HeteroSamplingConfig,
) -> Result<(), SamplerConfigError> {
    let (fanout, types) = (config.fanout.num_edge_types(), graph.edge_type_count());
    if fanout != types && config.fanout.num_hops() > 0 {
        return Err(SamplerConfigError::EdgeTypeCount {
            fanout,
            graph: types,
        });
    }
    Ok(())
}

impl State {
    fn sample(
        &mut self,
        in_adj: &[InAdjacency],
        config: &HeteroSamplingConfig,
        seed_type: NodeTypeId,
        seeds: &Seeds,
    ) -> HeteroSampledSubgraph {
        let hops = config.fanout.num_hops();
        self.nodes.iter_mut().for_each(NodeSet::clear);
        self.frontier.clear();

        let mut seed_indices = Vec::with_capacity(seeds.len());
        for &seed in seeds.ids() {
            let (local, is_new) = self.nodes[seed_type as usize].register(seed);
            seed_indices.push(local);
            if is_new {
                self.frontier.push((seed_type, seed, local));
            }
        }
        // Running totals per stage, turned into per-stage counts at the end.
        let mut node_totals: Vec<Vec<usize>> = self
            .nodes
            .iter()
            .map(|n| {
                let mut totals = Vec::with_capacity(hops + 1);
                totals.push(n.len());
                totals
            })
            .collect();
        let mut edge_totals = vec![Vec::with_capacity(hops); self.edges.len()];
        let mut picks: Vec<TypedPick<'_>> = Vec::with_capacity(2 * PICK_BLOCK);

        for hop in 0..hops {
            self.next_frontier.clear();
            for fi in 0..self.frontier.len() {
                if let Some(&(nt, id, _)) = self.frontier.get(fi + FRONTIER_PREFETCH_DIST) {
                    for &et in &self.in_edge_types[nt as usize] {
                        if let Some(offset) = in_adj[et as usize].offsets().get(id as usize) {
                            prefetch_read(offset);
                        }
                    }
                }
                let (nt, id, dst) = self.frontier[fi];
                for &edge_type in &self.in_edge_types[nt as usize] {
                    let k = config.fanout.at(edge_type, hop);
                    if k == 0 {
                        continue;
                    }
                    let adjacency = &in_adj[edge_type as usize];
                    let sources = adjacency.sources(id);
                    if sources.is_empty() {
                        continue;
                    }
                    let start = adjacency.offsets()[id as usize];
                    self.picker.draw(sources.len(), k, config.replace, |i| {
                        prefetch_read(&sources[i]);
                        picks.push(TypedPick {
                            edge_type,
                            dst,
                            source: &sources[i],
                            position: start + i as u64,
                        });
                    });
                }
                if picks.len() >= PICK_BLOCK {
                    self.emit(&mut picks);
                }
            }
            self.emit(&mut picks);
            for (totals, nodes) in node_totals.iter_mut().zip(&self.nodes) {
                totals.push(nodes.len());
            }
            for (totals, edges) in edge_totals.iter_mut().zip(&self.edges) {
                totals.push(edges.src.len());
            }
            std::mem::swap(&mut self.frontier, &mut self.next_frontier);
        }
        node_totals.iter_mut().for_each(|t| to_increments(t));
        edge_totals.iter_mut().for_each(|t| to_increments(t));

        // A type the batch never visits asks for no capacity, so wide
        // schemas pay nothing for it.
        let mut subgraph = HeteroSampledSubgraph {
            nodes: self.nodes.iter_mut().map(|n| n.take(0)).collect(),
            edge_src_local: Vec::with_capacity(self.edges.len()),
            edge_dst_local: Vec::with_capacity(self.edges.len()),
            edge_ids: Vec::with_capacity(self.edges.len()),
            seed_type,
            seed_indices,
            num_sampled_nodes: node_totals,
            num_sampled_edges: edge_totals,
        };
        for edges in &mut self.edges {
            let capacity = planned_capacity(edges.src.len(), 0);
            let next = TypedEdges {
                src: Vec::with_capacity(capacity),
                dst: Vec::with_capacity(capacity),
                ids: Vec::with_capacity(capacity),
            };
            let TypedEdges { src, dst, ids } = std::mem::replace(edges, next);
            subgraph.edge_src_local.push(src);
            subgraph.edge_dst_local.push(dst);
            subgraph.edge_ids.push(ids);
        }
        subgraph
    }

    /// Register the picked sources and emit their edges in draw order.
    fn emit(&mut self, picks: &mut Vec<TypedPick<'_>>) {
        for block in picks.chunks(PICK_BLOCK) {
            for pick in block {
                let src_type = self.src_types[pick.edge_type as usize];
                self.nodes[src_type as usize].prefetch(*pick.source);
            }
            for pick in block {
                let et = pick.edge_type as usize;
                let src_type = self.src_types[et];
                let (src, is_new) = self.nodes[src_type as usize].register(*pick.source);
                if is_new {
                    self.next_frontier.push((src_type, *pick.source, src));
                }
                let edges = &mut self.edges[et];
                edges.src.push(src);
                edges.dst.push(pick.dst);
                edges.ids.push(pick.position);
            }
        }
        picks.clear();
    }
}

/// Turn running totals into the step between each pair.
fn to_increments(totals: &mut [usize]) {
    for i in (1..totals.len()).rev() {
        totals[i] -= totals[i - 1];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Graph;
    use rustc_hash::FxHashSet;
    use std::sync::Arc;

    fn sample(
        sampler: &mut HeteroNeighborSampler<&HeteroGraph>,
        seed_type: NodeTypeId,
        ids: &[NodeId],
    ) -> HeteroSampledSubgraph {
        let num_nodes = sampler.graph().num_nodes(seed_type);
        let seeds = Seeds::new(ids.to_vec(), num_nodes).unwrap();
        sampler.sample(seed_type, &seeds).unwrap()
    }

    /// Reddit-shaped graph whose relations point into users, so user seeds
    /// have neighbors to draw.
    ///
    /// Node types: user(100), post(100), comment(100), subreddit(20)
    /// Edge types:
    ///   - (post, voted_by, user): users 0..50 each voted on posts 0..4
    ///   - (comment, written_by, user): users 0..30 each wrote comments 0..3
    ///   - (subreddit, contains, post): post p sits in subreddit p % 20
    fn build_reddit_graph() -> HeteroGraph {
        let mut voted_by = Vec::new();
        for user in 0u32..50 {
            for post in 0u32..4 {
                voted_by.push((post, user));
            }
        }
        voted_by.sort_unstable();
        let voted_by_csr = Graph::from_edges(100, &voted_by, None).unwrap();

        let mut written_by = Vec::new();
        for user in 0u32..30 {
            for comment in 0u32..3 {
                written_by.push((comment, user));
            }
        }
        written_by.sort_unstable();
        let written_by_csr = Graph::from_edges(100, &written_by, None).unwrap();

        let mut contains: Vec<(u32, u32)> = (0u32..100).map(|post| (post % 20, post)).collect();
        contains.sort_unstable();
        let contains_csr = Graph::from_edges(100, &contains, None).unwrap();

        HeteroGraph::from_parts(
            vec![
                ("user".into(), 100),
                ("post".into(), 100),
                ("comment".into(), 100),
                ("subreddit".into(), 20),
            ],
            vec![
                (
                    "post".into(),
                    "voted_by".into(),
                    "user".into(),
                    voted_by_csr,
                ),
                (
                    "comment".into(),
                    "written_by".into(),
                    "user".into(),
                    written_by_csr,
                ),
                (
                    "subreddit".into(),
                    "contains".into(),
                    "post".into(),
                    contains_csr,
                ),
            ],
        )
    }

    fn config(fanout: Vec<Vec<usize>>, replace: bool) -> HeteroSamplingConfig {
        HeteroSamplingConfig {
            fanout: HeteroFanout::new(&fanout).unwrap(),
            replace,
            seed: Some(42),
        }
    }

    #[test]
    fn basic_2hop_sampling() {
        let graph = build_reddit_graph();
        let mut sampler =
            HeteroNeighborSampler::new(&graph, config(vec![vec![5, 3]; 3], false)).unwrap();
        let user_type = graph.node_type_id("user").unwrap();
        let post_type = graph.node_type_id("post").unwrap();
        let subreddit_type = graph.node_type_id("subreddit").unwrap();

        let sub = sample(&mut sampler, user_type, &[0, 1, 2]);
        assert!(sub.nodes[user_type as usize].len() >= 3);
        assert!(!sub.nodes[post_type as usize].is_empty());
        // Hop 2 expands posts along (subreddit, contains, post).
        assert!(!sub.nodes[subreddit_type as usize].is_empty());
    }

    /// Every sampled edge is a stored edge whose destination is the expanded
    /// node: messages along it flow toward the seeds.
    #[test]
    fn edges_point_at_the_expanded_node() {
        let graph = build_reddit_graph();
        let mut sampler =
            HeteroNeighborSampler::new(&graph, config(vec![vec![5]; 3], false)).unwrap();
        let user_type = graph.node_type_id("user").unwrap();
        let post_type = graph.node_type_id("post").unwrap();
        let voted_by = graph.edge_type_id("post", "voted_by", "user").unwrap();

        let sub = sample(&mut sampler, user_type, &[0, 1, 2]);
        let users = &sub.nodes[user_type as usize];
        let posts = &sub.nodes[post_type as usize];
        let src = &sub.edge_src_local[voted_by as usize];
        let dst = &sub.edge_dst_local[voted_by as usize];
        assert!(!src.is_empty());
        for (&s, &d) in src.iter().zip(dst) {
            let post = posts[s as usize];
            let user = users[d as usize];
            assert!(
                [0, 1, 2].contains(&user),
                "hop-1 edge must end at a seed, got user {user}"
            );
            assert!(
                graph.csr(voted_by).neighbors(post).contains(&user),
                "edge {post}->{user} not in the stored relation"
            );
        }
    }

    #[test]
    fn edges_use_local_indices() {
        let graph = build_reddit_graph();
        let mut sampler =
            HeteroNeighborSampler::new(&graph, config(vec![vec![5, 5]; 3], false)).unwrap();
        let user_type = graph.node_type_id("user").unwrap();

        let sub = sample(&mut sampler, user_type, &[0, 1, 2]);
        for et in 0..graph.edge_type_count() {
            let meta = graph.edge_type_meta(et as EdgeTypeId);
            let num_src = sub.nodes[meta.src_type as usize].len();
            let num_dst = sub.nodes[meta.dst_type as usize].len();
            for &s in &sub.edge_src_local[et] {
                assert!((s as usize) < num_src, "src local {s} >= {num_src}");
            }
            for &d in &sub.edge_dst_local[et] {
                assert!((d as usize) < num_dst, "dst local {d} >= {num_dst}");
            }
        }
    }

    #[test]
    fn reuse_across_calls() {
        let graph = build_reddit_graph();
        let mut sampler =
            HeteroNeighborSampler::new(&graph, config(vec![vec![5, 3]; 3], false)).unwrap();
        let user_type = graph.node_type_id("user").unwrap();

        let sub1 = sample(&mut sampler, user_type, &[0, 1, 2]);
        let sub2 = sample(&mut sampler, user_type, &[3, 4, 5]);

        assert!(sub1.nodes[user_type as usize].len() >= 3);
        assert!(sub2.nodes[user_type as usize].len() >= 3);
        assert!(sub1.seeds().ne(sub2.seeds()));
    }

    #[test]
    fn empty_seeds() {
        let graph = build_reddit_graph();
        let mut sampler =
            HeteroNeighborSampler::new(&graph, config(vec![vec![5]; 3], false)).unwrap();
        let user_type = graph.node_type_id("user").unwrap();
        let sub = sample(&mut sampler, user_type, &[]);
        assert_eq!(sub.seeds().len(), 0);
    }

    #[test]
    fn with_replacement() {
        let graph = build_reddit_graph();
        let mut sampler =
            HeteroNeighborSampler::new(&graph, config(vec![vec![20]; 3], true)).unwrap();
        let user_type = graph.node_type_id("user").unwrap();
        let voted_by = graph.edge_type_id("post", "voted_by", "user").unwrap();

        let sub = sample(&mut sampler, user_type, &[0]);
        // With replacement, fanout=20, 4 voted posts → 20 edges
        assert_eq!(sub.edge_src_local[voted_by as usize].len(), 20);
        let unique: FxHashSet<u32> = sub.edge_src_local[voted_by as usize]
            .iter()
            .copied()
            .collect();
        assert!(unique.len() <= 4);
    }

    #[test]
    fn deterministic_with_seed() {
        let graph = build_reddit_graph();
        let cfg = config(vec![vec![5, 3]; 3], false);
        let user_type = graph.node_type_id("user").unwrap();

        let mut s1 = HeteroNeighborSampler::new(&graph, cfg.clone()).unwrap();
        let sub1 = sample(&mut s1, user_type, &[0, 1, 2]);

        let mut s2 = HeteroNeighborSampler::new(&graph, cfg).unwrap();
        let sub2 = sample(&mut s2, user_type, &[0, 1, 2]);

        for i in 0..graph.node_type_count() {
            assert_eq!(sub1.nodes[i], sub2.nodes[i]);
        }
    }

    /// Node types: author(50), paper(100), venue(20)
    /// Edge types:
    ///   - (paper, written_by, author): authors 0..30 each wrote papers 0..3
    ///   - (paper, cites, paper): paper p cites paper (p+1)%100 for p < 50
    ///   - (venue, publishes, paper): paper p appears at venue p%20
    ///   - (paper, reviewed_by, author): authors 0..20 each reviewed papers 5..8
    fn build_multi_edge_graph() -> HeteroGraph {
        let mut written_by = Vec::new();
        for author in 0u32..30 {
            for paper in 0u32..3 {
                written_by.push((paper, author));
            }
        }
        written_by.sort_unstable();
        let written_by_csr = Graph::from_edges(100, &written_by, None).unwrap();

        let cites: Vec<(u32, u32)> = (0u32..50).map(|p| (p, (p + 1) % 100)).collect();
        let cites_csr = Graph::from_edges(100, &cites, None).unwrap();

        let mut publishes: Vec<(u32, u32)> = (0u32..100).map(|p| (p % 20, p)).collect();
        publishes.sort_unstable();
        let publishes_csr = Graph::from_edges(100, &publishes, None).unwrap();

        let mut reviewed_by = Vec::new();
        for author in 0u32..20 {
            for paper in 5u32..8 {
                reviewed_by.push((paper, author));
            }
        }
        reviewed_by.sort_unstable();
        let reviewed_by_csr = Graph::from_edges(100, &reviewed_by, None).unwrap();

        HeteroGraph::from_parts(
            vec![
                ("author".into(), 50),
                ("paper".into(), 100),
                ("venue".into(), 20),
            ],
            vec![
                (
                    "paper".into(),
                    "written_by".into(),
                    "author".into(),
                    written_by_csr,
                ),
                ("paper".into(), "cites".into(), "paper".into(), cites_csr),
                (
                    "venue".into(),
                    "publishes".into(),
                    "paper".into(),
                    publishes_csr,
                ),
                (
                    "paper".into(),
                    "reviewed_by".into(),
                    "author".into(),
                    reviewed_by_csr,
                ),
            ],
        )
    }

    #[test]
    fn test_multi_edge_type_sampling() {
        let graph = build_multi_edge_graph();
        let author_type = graph.node_type_id("author").unwrap();
        let paper_type = graph.node_type_id("paper").unwrap();
        let venue_type = graph.node_type_id("venue").unwrap();

        let written_by = graph.edge_type_id("paper", "written_by", "author").unwrap();
        let cites = graph.edge_type_id("paper", "cites", "paper").unwrap();
        let publishes = graph.edge_type_id("venue", "publishes", "paper").unwrap();
        let reviewed_by = graph
            .edge_type_id("paper", "reviewed_by", "author")
            .unwrap();

        // 2-hop: author seeds <- (written_by, reviewed_by) <- paper
        //        <- (cites, publishes) <- paper/venue
        let mut sampler =
            HeteroNeighborSampler::new(&graph, config(vec![vec![3, 2]; 4], false)).unwrap();
        let sub = sample(&mut sampler, author_type, &[0, 1, 2]);

        assert!(sub.nodes[author_type as usize].len() >= 3);
        assert!(
            !sub.edge_src_local[written_by as usize].is_empty()
                || !sub.edge_src_local[reviewed_by as usize].is_empty(),
            "at least one paper->author edge type should be populated"
        );
        assert!(
            !sub.edge_src_local[cites as usize].is_empty()
                || !sub.edge_src_local[publishes as usize].is_empty(),
            "at least one X->paper edge type should be populated in hop 2"
        );
        assert!(!sub.nodes[paper_type as usize].is_empty());
        assert!(!sub.nodes[venue_type as usize].is_empty());
    }

    #[test]
    fn test_seed_type_filtering() {
        let graph = build_reddit_graph();
        let user_type = graph.node_type_id("user").unwrap();
        let post_type = graph.node_type_id("post").unwrap();
        let cfg = config(vec![vec![3]; 3], false);

        let mut sampler = HeteroNeighborSampler::new(&graph, cfg.clone()).unwrap();
        let sub_user = sample(&mut sampler, user_type, &[0, 1, 2]);
        assert_eq!(sub_user.seed_type, user_type);
        assert!(sub_user.seeds().eq([0, 1, 2]));
        assert_eq!(&sub_user.nodes[user_type as usize][..3], &[0, 1, 2]);

        let mut sampler2 = HeteroNeighborSampler::new(&graph, cfg).unwrap();
        let sub_post = sample(&mut sampler2, post_type, &[10, 20]);
        assert_eq!(sub_post.seed_type, post_type);
        assert!(sub_post.seeds().eq([10, 20]));
        assert_eq!(&sub_post.nodes[post_type as usize][..2], &[10, 20]);
    }

    #[test]
    fn test_fanout_per_edge_type() {
        let graph = build_reddit_graph();
        let user_type = graph.node_type_id("user").unwrap();
        let voted_by = graph.edge_type_id("post", "voted_by", "user").unwrap();
        let written_by = graph.edge_type_id("comment", "written_by", "user").unwrap();
        let contains = graph.edge_type_id("subreddit", "contains", "post").unwrap();

        let mut fanout = vec![vec![0]; 3];
        fanout[voted_by as usize] = vec![2];
        fanout[written_by as usize] = vec![1];
        let mut sampler = HeteroNeighborSampler::new(&graph, config(fanout, false)).unwrap();

        // User 0 voted on 4 posts and wrote 3 comments.
        let sub = sample(&mut sampler, user_type, &[0]);
        assert_eq!(sub.edge_src_local[voted_by as usize].len(), 2);
        assert_eq!(sub.edge_src_local[written_by as usize].len(), 1);
        assert!(sub.edge_src_local[contains as usize].is_empty());
    }

    #[test]
    fn test_hetero_with_replacement() {
        let graph = build_reddit_graph();
        let user_type = graph.node_type_id("user").unwrap();
        let voted_by = graph.edge_type_id("post", "voted_by", "user").unwrap();
        let written_by = graph.edge_type_id("comment", "written_by", "user").unwrap();

        let mut sampler =
            HeteroNeighborSampler::new(&graph, config(vec![vec![50], vec![50], vec![0]], true))
                .unwrap();
        let sub = sample(&mut sampler, user_type, &[0]);

        assert_eq!(sub.edge_src_local[voted_by as usize].len(), 50);
        assert_eq!(sub.edge_src_local[written_by as usize].len(), 50);

        let src_locals = &sub.edge_src_local[voted_by as usize];
        let unique: FxHashSet<u32> = src_locals.iter().copied().collect();
        assert!(unique.len() <= 4);
        assert!(src_locals.len() > unique.len());
    }

    /// A hub's whole in-neighborhood stays eligible, at any degree.
    #[test]
    fn test_hetero_high_degree_node() {
        // B-node 0 has 1500 in-neighbors of type A.
        let edges: Vec<(u32, u32)> = (0u32..1500).map(|a| (a, 0)).collect();
        let csr = Graph::from_edges(2000, &edges, None).unwrap();
        let graph = HeteroGraph::from_parts(
            vec![("A".into(), 2000), ("B".into(), 2000)],
            vec![("A".into(), "connects".into(), "B".into(), csr)],
        );
        let a_type = graph.node_type_id("A").unwrap();
        let b_type = graph.node_type_id("B").unwrap();
        let connects = graph.edge_type_id("A", "connects", "B").unwrap();

        let mut sampler = HeteroNeighborSampler::new(&graph, config(vec![vec![5]], false)).unwrap();
        let mut max_src = 0;
        for _ in 0..50 {
            let sub = sample(&mut sampler, b_type, &[0]);
            assert_eq!(sub.edge_src_local[connects as usize].len(), 5);
            for &s in &sub.edge_src_local[connects as usize] {
                max_src = max_src.max(sub.nodes[a_type as usize][s as usize]);
            }
        }
        assert!(max_src >= 100, "draws confined to the first in-neighbors");
    }

    #[test]
    fn test_hetero_disconnected_type() {
        let writes: Vec<(u32, u32)> = (0u32..10).map(|u| (u, u)).collect();
        let writes_csr = Graph::from_edges(20, &writes, None).unwrap();
        let empty_csr = Graph::from_edges(20, &[], None).unwrap();

        let graph = HeteroGraph::from_parts(
            vec![("user".into(), 20), ("post".into(), 20), ("tag".into(), 20)],
            vec![
                (
                    "post".into(),
                    "written_by".into(),
                    "user".into(),
                    writes_csr,
                ),
                ("tag".into(), "tags".into(), "user".into(), empty_csr),
            ],
        );

        let user_type = graph.node_type_id("user").unwrap();
        let tag_type = graph.node_type_id("tag").unwrap();
        let tags = graph.edge_type_id("tag", "tags", "user").unwrap();
        let written_by = graph.edge_type_id("post", "written_by", "user").unwrap();

        let mut sampler =
            HeteroNeighborSampler::new(&graph, config(vec![vec![5]; 2], false)).unwrap();
        let sub = sample(&mut sampler, user_type, &[0, 1, 2]);

        assert!(sub.edge_src_local[tags as usize].is_empty());
        assert!(sub.edge_dst_local[tags as usize].is_empty());
        assert!(sub.nodes[tag_type as usize].is_empty());
        assert!(!sub.edge_src_local[written_by as usize].is_empty());
    }

    #[test]
    fn test_hetero_single_node_type() {
        let mut edges = Vec::new();
        for src in 0u32..20 {
            for offset in 1u32..4 {
                edges.push((src, (src + offset) % 50));
            }
        }
        let csr = Graph::from_edges(50, &edges, None).unwrap();
        let graph = HeteroGraph::from_parts(
            vec![("node".into(), 50)],
            vec![("node".into(), "link".into(), "node".into(), csr)],
        );
        let node_type = graph.node_type_id("node").unwrap();
        let link = graph.edge_type_id("node", "link", "node").unwrap();

        let mut sampler =
            HeteroNeighborSampler::new(&graph, config(vec![vec![2, 2]], false)).unwrap();
        let sub = sample(&mut sampler, node_type, &[3, 5, 10]);

        assert_eq!(&sub.nodes[node_type as usize][..3], &[3, 5, 10]);
        assert!(!sub.edge_src_local[link as usize].is_empty());

        let num_nodes = sub.nodes[node_type as usize].len();
        for (&s, &d) in sub.edge_src_local[link as usize]
            .iter()
            .zip(&sub.edge_dst_local[link as usize])
        {
            assert!((s as usize) < num_nodes && (d as usize) < num_nodes);
            let src_global = sub.nodes[node_type as usize][s as usize];
            let dst_global = sub.nodes[node_type as usize][d as usize];
            assert!(
                graph.csr(link).neighbors(src_global).contains(&dst_global),
                "edge {src_global}->{dst_global} not in CSR"
            );
        }
    }

    #[test]
    fn test_hetero_large_batch() {
        let graph = build_reddit_graph();
        let user_type = graph.node_type_id("user").unwrap();
        let post_type = graph.node_type_id("post").unwrap();
        let voted_by = graph.edge_type_id("post", "voted_by", "user").unwrap();

        let seeds: Vec<u32> = (0u32..100).collect();
        let mut sampler =
            HeteroNeighborSampler::new(&graph, config(vec![vec![5, 3]; 3], false)).unwrap();
        let sub = sample(&mut sampler, user_type, &seeds);

        assert_eq!(sub.seeds().len(), 100);
        assert_eq!(&sub.nodes[user_type as usize][..100], &seeds[..]);
        assert!(!sub.nodes[post_type as usize].is_empty());
        assert!(!sub.edge_src_local[voted_by as usize].is_empty());
    }

    /// A duplicate seed is expanded once, and both entries point at its slot.
    #[test]
    fn duplicate_seeds_expand_once() {
        let graph = build_reddit_graph();
        let user_type = graph.node_type_id("user").unwrap();
        let voted_by = graph.edge_type_id("post", "voted_by", "user").unwrap();
        let mut sampler =
            HeteroNeighborSampler::new(&graph, config(vec![vec![10]; 3], false)).unwrap();
        let sub = sample(&mut sampler, user_type, &[0, 0]);
        assert_eq!(sub.seed_indices, vec![0, 0]);
        // User 0 voted on 4 posts; expanding it twice would emit 8 edges.
        assert_eq!(sub.edge_src_local[voted_by as usize].len(), 4);
    }

    #[test]
    fn sample_checks_seed_bound_against_the_seed_type() {
        let graph = build_reddit_graph();
        let user_type = graph.node_type_id("user").unwrap();
        let subreddit_type = graph.node_type_id("subreddit").unwrap();
        let mut sampler =
            HeteroNeighborSampler::new(&graph, config(vec![vec![2]; 3], false)).unwrap();

        let users = Seeds::new(vec![0, 99], graph.num_nodes(user_type)).unwrap();
        assert!(sampler.sample(user_type, &users).is_ok());
        assert_eq!(
            sampler.sample(subreddit_type, &users).unwrap_err(),
            SampleError::SeedsExceedGraph {
                checked_against: 100,
                num_nodes: 20
            }
        );
    }

    /// Edge ids name the sampled edge in the edge type's incoming adjacency,
    /// and the per-hop counts partition the nodes and edges.
    #[test]
    fn edge_ids_and_hop_counts_describe_the_batch() {
        let graph = build_multi_edge_graph();
        let author_type = graph.node_type_id("author").unwrap();
        for replace in [false, true] {
            let mut sampler =
                HeteroNeighborSampler::new(&graph, config(vec![vec![3, 2]; 4], replace)).unwrap();
            let sub = sample(&mut sampler, author_type, &[0, 1, 0, 2]);
            assert_eq!(sub.num_sampled_nodes[author_type as usize][0], 3);
            for (nt, nodes) in sub.nodes.iter().enumerate() {
                let counts = &sub.num_sampled_nodes[nt];
                assert_eq!(counts.len(), 3);
                assert_eq!(counts.iter().sum::<usize>(), nodes.len());
            }
            let mut edges = 0;
            for et in 0..graph.edge_type_count() {
                let meta = graph.edge_type_meta(et as EdgeTypeId);
                let (src, dst) = (&sub.edge_src_local[et], &sub.edge_dst_local[et]);
                let counts = &sub.num_sampled_edges[et];
                assert_eq!(counts.len(), 2);
                assert_eq!(counts.iter().sum::<usize>(), src.len());
                assert_eq!(sub.edge_ids[et].len(), src.len());
                edges += src.len();
                let adjacency = &graph.in_adjacency()[et];
                for ((&s, &d), &e) in src.iter().zip(dst).zip(&sub.edge_ids[et]) {
                    let source = sub.nodes[meta.src_type as usize][s as usize];
                    let expanded = sub.nodes[meta.dst_type as usize][d as usize];
                    let at = (e - adjacency.offsets()[expanded as usize]) as usize;
                    assert_eq!(adjacency.sources(expanded)[at], source);
                }
            }
            assert!(edges > 0);
        }
    }

    /// A seed pins the exact subgraph; these change only when seeded output
    /// does.
    #[test]
    fn seeded_output_is_pinned() {
        let g = crate::loader::sampler::tests::skewed_graph();
        let graph = Arc::new(HeteroGraph::from_parts(
            vec![("a".into(), 5000), ("b".into(), 5000)],
            vec![
                ("a".into(), "x".into(), "b".into(), g.clone()),
                ("b".into(), "y".into(), "a".into(), g.clone()),
                ("a".into(), "z".into(), "a".into(), g),
            ],
        ));
        let ids: Vec<NodeId> = (0..200).map(|i| (i * 37) % 5000).collect();
        let seeds = Seeds::new(ids, 5000).unwrap();
        for (replace, expected) in [
            (false, 0xf62d_2dc8_092d_a89e_u64),
            (true, 0x5653_12e3_dea4_6f23),
        ] {
            let config = config(vec![vec![15, 10]; 3], replace);
            let mut sampler = HeteroNeighborSampler::new(Arc::clone(&graph), config).unwrap();
            let mut hash = 0u64;
            for _ in 0..3 {
                let sub = sampler.sample(1, &seeds).unwrap();
                let arrays = sub.nodes.iter();
                let arrays = arrays.chain(&sub.edge_src_local).chain(&sub.edge_dst_local);
                hash = arrays.flatten().fold(hash, |h, &x| {
                    (h ^ u64::from(x))
                        .wrapping_mul(0x100_0000_01b3)
                        .rotate_left(17)
                });
            }
            assert_eq!(hash, expected, "replace={replace}: got {hash:#018x}");
        }
    }

    #[test]
    fn fanout_must_cover_the_schema() {
        assert_eq!(
            HeteroFanout::new(&[vec![1, 2], vec![1]]),
            Err(RaggedFanout {
                edge_type: 1,
                hops: 1,
                expected: 2
            })
        );
        let graph = build_reddit_graph();
        assert_eq!(
            HeteroNeighborSampler::new(&graph, config(vec![vec![1]; 2], false)).err(),
            Some(SamplerConfigError::EdgeTypeCount {
                fanout: 2,
                graph: 3
            })
        );
    }

    /// The incoming adjacency is the exact transpose of each relation and is
    /// built once per graph.
    #[test]
    fn in_adjacency_transposes_each_relation_once() {
        let graph = build_multi_edge_graph();
        let first = graph.in_adjacency().as_ptr();
        assert_eq!(graph.in_adjacency().as_ptr(), first, "rebuilt per call");
        for et in 0..graph.edge_type_count() {
            let meta = graph.edge_type_meta(et as EdgeTypeId);
            let csr = graph.csr(et as EdgeTypeId);
            let adj = &graph.in_adjacency()[et];
            let mut forward = Vec::new();
            for s in 0..graph.num_nodes(meta.src_type) as NodeId {
                for &d in csr.neighbors(s) {
                    forward.push((s, d));
                }
            }
            let mut transposed = Vec::new();
            for d in 0..graph.num_nodes(meta.dst_type) as NodeId {
                for &s in adj.sources(d) {
                    transposed.push((s, d));
                }
            }
            forward.sort_unstable();
            transposed.sort_unstable();
            assert_eq!(forward, transposed, "edge type {et}");
        }
    }
}
