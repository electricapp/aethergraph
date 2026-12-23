//! The hop-expansion kernel behind every homogeneous sampler.
//!
//! A hop runs in blocks of picks: draw row positions for frontier nodes,
//! resolve them to neighbor IDs, then register the neighbors and emit edges
//! in draw order. Draws never depend on registration, so a block's edge
//! entries and dedup slots can be prefetched together — or read from disk in
//! one submission — without changing what is sampled. Where neighbors come
//! from is the [`Adjacency`]; which positions a row yields is the
//! [`RowDraw`].

use super::sampler::{HopCounts, SampleError, SampledSubgraph, TemporalStrategy};
use super::seeds::Seeds;
use super::{ALL_NEIGHBORS, planned_capacity};
use crate::graph::{CsrView, NodeId};
use crate::internal::genstamp::{FRONTIER_PREFETCH_DIST, NodeSet, Picker};
use crate::internal::prefetch::prefetch_read;
use crate::internal::telemetry::SamplingTelemetry;
use rustc_hash::{FxHashMap, FxHashSet};
use std::num::NonZeroUsize;
use std::ops::Range;
use std::time::Instant;

/// Floor capacities for output buffers; above them a buffer is sized from
/// what the previous call produced.
const MIN_NODE_CAPACITY: usize = 512;
const MIN_EDGE_CAPACITY: usize = 2048;

/// Rows up to this long are cheaper to scan than to look up as sorted.
const TIME_SCAN_ROW: usize = 1024;

/// One drawn edge: the local index of the row it came from, and its
/// position in the edge array.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Pick {
    pub src: u32,
    pub eid: u64,
}

/// Rows of edge positions, and the neighbor stored at each.
pub(crate) trait Adjacency {
    type Error: From<SampleError>;

    /// Picks to gather before resolving them.
    const PICK_BLOCK: usize;

    fn num_nodes(&self) -> usize;

    /// Edge positions of `node`'s row.
    fn row(&self, node: NodeId) -> Range<usize>;

    /// Hint that `row(node)` is about to be called.
    fn prefetch_offsets(&self, node: NodeId);

    /// Hint that `node`'s row is about to be drawn from.
    fn prefetch_row(&self, _node: NodeId) {}

    /// Hint that the edge at `position` is about to be resolved.
    fn prefetch_edge(&self, _position: usize) {}

    /// Append the neighbor at each pick to `out`, in order.
    fn resolve(&mut self, picks: &[Pick], out: &mut Vec<NodeId>) -> Result<(), Self::Error>;
}

/// An in-memory (or mapped) CSR.
impl Adjacency for CsrView<'_> {
    type Error = SampleError;

    /// Enough misses in flight to hide latency, small enough to stay in L1.
    const PICK_BLOCK: usize = 256;

    #[inline(always)]
    fn num_nodes(&self) -> usize {
        CsrView::num_nodes(self)
    }

    #[inline(always)]
    fn row(&self, node: NodeId) -> Range<usize> {
        self.neighbor_range(node)
    }

    #[inline(always)]
    fn prefetch_offsets(&self, node: NodeId) {
        if let Some(offset) = self.offsets().get(node as usize) {
            prefetch_read(offset);
        }
    }

    #[inline(always)]
    fn prefetch_row(&self, node: NodeId) {
        if let Some(&start) = self.offsets().get(node as usize)
            && let Some(first) = self.edges().get(start as usize)
        {
            prefetch_read(first);
        }
    }

    #[inline(always)]
    fn prefetch_edge(&self, position: usize) {
        if let Some(edge) = self.edges().get(position) {
            prefetch_read(edge);
        }
    }

    #[inline]
    fn resolve(&mut self, picks: &[Pick], out: &mut Vec<NodeId>) -> Result<(), SampleError> {
        let edges = self.edges();
        out.extend(picks.iter().map(|p| edges[p.eid as usize]));
        Ok(())
    }
}

/// A draw bound to the per-edge data it reads.
#[derive(Clone, Copy)]
pub(crate) enum RowDraw<'g> {
    Uniform {
        replace: bool,
    },
    Weighted {
        replace: bool,
        max_degree: Option<NonZeroUsize>,
        weights: &'g [f32],
    },
    Temporal {
        strategy: TemporalStrategy,
        timestamps: &'g [f64],
    },
}

impl<'g> RowDraw<'g> {
    #[inline(always)]
    fn timestamps(&self) -> Option<&'g [f64]> {
        match self {
            Self::Temporal { timestamps, .. } => Some(timestamps),
            Self::Uniform { .. } | Self::Weighted { .. } => None,
        }
    }
}

/// What happens to a pass's edges once its hops are done.
#[derive(Clone, Copy)]
pub(crate) enum Rewrite<'g> {
    /// Keep them exactly as sampled.
    Keep,
    /// Coalesce them and add each reverse.
    Mirror,
    /// Replace them with every graph edge between sampled nodes.
    Induce(CsrView<'g>),
}

/// Everything one sampling call holds fixed.
#[derive(Clone, Copy)]
pub(crate) struct Plan<'g> {
    pub fanout: &'g [usize],
    pub draw: RowDraw<'g>,
    pub cumulative: bool,
    pub rewrite: Rewrite<'g>,
    /// Give every seed its own subgraph.
    pub isolate: bool,
    pub telemetry: Option<&'g SamplingTelemetry>,
}

/// Emitted edges as parallel arrays; `ids` stays empty when untracked.
struct EdgeBuf {
    src: Vec<u32>,
    dst: Vec<u32>,
    ids: Vec<u64>,
    track_ids: bool,
}

impl EdgeBuf {
    #[inline(always)]
    fn push(&mut self, src: u32, dst: u32, eid: u64) {
        self.src.push(src);
        self.dst.push(dst);
        if self.track_ids {
            self.ids.push(eid);
        }
    }

    fn len(&self) -> usize {
        self.src.len()
    }

    fn truncate(&mut self, len: usize) {
        self.src.truncate(len);
        self.dst.truncate(len);
        self.ids.truncate(len);
    }

    /// Copy edge `from` over edge `to`.
    fn copy(&mut self, from: usize, to: usize) {
        self.src[to] = self.src[from];
        self.dst[to] = self.dst[from];
        if self.track_ids {
            self.ids[to] = self.ids[from];
        }
    }
}

/// Nodes and edges one hop of one seed's subgraph added; the first entry of
/// each subgraph is the seed itself.
#[derive(Clone, Copy)]
struct Stage {
    nodes: usize,
    edges: usize,
}

/// Reusable sampling scratch. Buffers keep their capacity across calls and
/// grow only to what a batch needed, never to what a fanout asked for.
pub(crate) struct Kernel {
    rows: RowScratch,
    /// Nodes in discovery order.
    nodes: NodeSet,
    /// Temporal draws: each node's time bound, parallel to `nodes`.
    times: Vec<f64>,
    /// Local index of the first node this hop discovered.
    hop_first: u32,
    hop: u32,
    frontier: Vec<(NodeId, u32)>,
    next_frontier: Vec<(NodeId, u32)>,
    picks: Vec<Pick>,
    neighbors: Vec<NodeId>,
    edges: EdgeBuf,
    /// Cumulative mode: hop at which each edge was first emitted.
    emitted_at: FxHashMap<u64, u32>,
    /// `Rewrite::Mirror`: endpoint pairs already present.
    pairs: FxHashSet<u64>,
    /// Isolated seeds: every subgraph's stages, back to back.
    stages: Vec<Stage>,
}

impl Kernel {
    /// Scratch for a graph of `num_nodes` nodes.
    pub(crate) fn new(num_nodes: usize, seed: u64, track_ids: bool) -> Self {
        Self {
            rows: RowScratch::new(seed),
            nodes: NodeSet::new(num_nodes, super::sampler::DENSE_DEDUP_MAX_NODES),
            times: Vec::new(),
            hop_first: 0,
            hop: 0,
            frontier: Vec::new(),
            next_frontier: Vec::new(),
            picks: Vec::new(),
            neighbors: Vec::new(),
            edges: EdgeBuf {
                src: Vec::new(),
                dst: Vec::new(),
                ids: Vec::new(),
                track_ids,
            },
            emitted_at: FxHashMap::default(),
            pairs: FxHashSet::default(),
            stages: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn reseed(&mut self, seed: u64) {
        self.rows.picker.reseed(seed);
    }

    /// Sample k-hop neighborhoods of `seeds`, which must fit `adj`.
    pub(crate) fn sample<A: Adjacency>(
        &mut self,
        adj: &mut A,
        plan: &Plan<'_>,
        seeds: &Seeds,
    ) -> Result<SampledSubgraph, A::Error> {
        let started = plan.telemetry.map(|t| (t, Instant::now()));
        self.nodes.clear();
        self.times.clear();
        self.edges.truncate(0);
        self.picks.clear();
        let subgraph = if plan.isolate {
            self.sample_isolated(adj, plan, seeds)?
        } else {
            self.sample_shared(adj, plan, seeds)?
        };
        if let Some((telemetry, started)) = started {
            telemetry.record_sample(
                subgraph.num_nodes() as u64,
                subgraph.num_edges() as u64,
                started.elapsed(),
            );
        }
        crate::probe!(
            sample_batch_done,
            subgraph.num_seeds(),
            subgraph.num_nodes(),
            subgraph.num_edges(),
        );
        Ok(subgraph)
    }

    /// One subgraph for the whole batch: seeds, then each hop's new nodes.
    fn sample_shared<A: Adjacency>(
        &mut self,
        adj: &mut A,
        plan: &Plan<'_>,
        seeds: &Seeds,
    ) -> Result<SampledSubgraph, A::Error> {
        self.frontier.clear();
        // A repeated seed keeps one node and one frontier entry.
        let mut seed_indices = Vec::with_capacity(seeds.len());
        for &seed in seeds.ids() {
            let (local, is_new) = self.nodes.register(seed);
            seed_indices.push(local);
            if is_new {
                self.frontier.push((seed, local));
            }
        }

        let hops = plan.fanout.len();
        let mut counts = HopCounts {
            nodes: Vec::with_capacity(hops + 1),
            edges: Vec::with_capacity(hops),
        };
        counts.nodes.push(self.nodes.len());
        self.run_hops(adj, plan, |stage| {
            counts.nodes.push(stage.nodes);
            counts.edges.push(stage.edges);
        })?;
        self.rewrite(plan, 0, 0);

        // Hand the filled buffers over and leave replacements sized from
        // them: same-shaped batches then never regrow an output buffer.
        let nodes = self.nodes.take(MIN_NODE_CAPACITY);
        let edges = &mut self.edges;
        let capacity = planned_capacity(edges.len(), MIN_EDGE_CAPACITY);
        let ids_capacity = if edges.track_ids { capacity } else { 0 };
        Ok(SampledSubgraph {
            nodes,
            edge_src_local: std::mem::replace(&mut edges.src, Vec::with_capacity(capacity)),
            edge_dst_local: std::mem::replace(&mut edges.dst, Vec::with_capacity(capacity)),
            edge_ids: std::mem::replace(&mut edges.ids, Vec::with_capacity(ids_capacity)),
            seed_indices,
            hop_counts: matches!(plan.rewrite, Rewrite::Keep).then_some(counts),
            batch: None,
        })
    }

    /// One subgraph per seed, sampled seed by seed and laid out stage by
    /// stage: every seed first, then every subgraph's hop-1 nodes, and so on.
    fn sample_isolated<A: Adjacency>(
        &mut self,
        adj: &mut A,
        plan: &Plan<'_>,
        seeds: &Seeds,
    ) -> Result<SampledSubgraph, A::Error> {
        let mut stages = std::mem::take(&mut self.stages);
        stages.clear();
        for (i, &seed) in seeds.ids().iter().enumerate() {
            let (first_node, first_edge) = (self.nodes.len(), self.edges.len());
            self.nodes.isolate();
            self.frontier.clear();
            let (local, _) = self.nodes.register(seed);
            self.frontier.push((seed, local));
            if plan.draw.timestamps().is_some() {
                self.times
                    .push(seeds.times().map_or(f64::INFINITY, |t| t[i]));
            }
            stages.push(Stage { nodes: 1, edges: 0 });
            self.run_hops(adj, plan, |stage| stages.push(stage))?;
            self.rewrite(plan, first_node, first_edge);
        }
        let subgraph = self.lay_out_stages(plan, seeds.len(), &stages);
        self.stages = stages;
        Ok(subgraph)
    }

    /// Reorder back-to-back subgraphs into stage order.
    fn lay_out_stages(
        &self,
        plan: &Plan<'_>,
        num_seeds: usize,
        stages: &[Stage],
    ) -> SampledSubgraph {
        let per_seed = plan.fanout.len() + 1;
        let keep = matches!(plan.rewrite, Rewrite::Keep);
        let mut counts = HopCounts {
            nodes: Vec::with_capacity(per_seed),
            edges: Vec::with_capacity(per_seed - 1),
        };

        // Where each (seed, stage) run starts in the output.
        let mut starts = vec![Stage { nodes: 0, edges: 0 }; stages.len()];
        let mut next = Stage { nodes: 0, edges: 0 };
        for stage in 0..per_seed {
            let before = next;
            for seed in 0..num_seeds {
                let run = seed * per_seed + stage;
                starts[run] = next;
                next.nodes += stages[run].nodes;
                next.edges += stages[run].edges;
            }
            counts.nodes.push(next.nodes - before.nodes);
            if stage > 0 {
                counts.edges.push(next.edges - before.edges);
            }
        }

        let sampled = self.nodes.ids();
        let mut nodes = vec![0 as NodeId; sampled.len()];
        let mut batch = vec![0u32; sampled.len()];
        // Output index of every node, by its sampled index.
        let mut placed: Vec<u32> = Vec::with_capacity(sampled.len());
        for (run, (stage, start)) in stages.iter().zip(&starts).enumerate() {
            let from = placed.len();
            let to = start.nodes..start.nodes + stage.nodes;
            nodes[to.clone()].copy_from_slice(&sampled[from..from + stage.nodes]);
            batch[to.clone()].fill((run / per_seed) as u32);
            placed.extend(to.start as u32..to.end as u32);
        }

        let EdgeBuf { src, dst, ids, .. } = &self.edges;
        let place = |locals: &[u32]| -> Vec<u32> {
            if !keep {
                // Rewritten edges belong to no hop; they stay seed by seed.
                return locals.iter().map(|&l| placed[l as usize]).collect();
            }
            let mut out = vec![0u32; locals.len()];
            let mut from = 0;
            for (stage, start) in stages.iter().zip(&starts) {
                let run = &locals[from..from + stage.edges];
                for (o, &l) in out[start.edges..].iter_mut().zip(run) {
                    *o = placed[l as usize];
                }
                from += stage.edges;
            }
            out
        };
        let edge_ids = if keep && !ids.is_empty() {
            let mut out = vec![0u64; ids.len()];
            let mut from = 0;
            for (stage, start) in stages.iter().zip(&starts) {
                out[start.edges..start.edges + stage.edges]
                    .copy_from_slice(&ids[from..from + stage.edges]);
                from += stage.edges;
            }
            out
        } else {
            ids.clone()
        };

        SampledSubgraph {
            nodes,
            edge_src_local: place(src),
            edge_dst_local: place(dst),
            edge_ids,
            seed_indices: (0..num_seeds as u32).collect(),
            hop_counts: keep.then_some(counts),
            batch: Some(batch),
        }
    }

    /// Expand the frontier hop by hop, reporting what each hop added.
    fn run_hops<A: Adjacency>(
        &mut self,
        adj: &mut A,
        plan: &Plan<'_>,
        mut record: impl FnMut(Stage),
    ) -> Result<(), A::Error> {
        if plan.cumulative {
            self.emitted_at.clear();
        }
        let temporal = plan.draw.timestamps().is_some();
        for (hop, &fanout) in plan.fanout.iter().enumerate() {
            self.hop = hop as u32;
            self.hop_first = self.nodes.len() as u32;
            self.next_frontier.clear();
            let edges_before = self.edges.len();

            for fi in 0..self.frontier.len() {
                if let Some(&(ahead, _)) = self.frontier.get(fi + FRONTIER_PREFETCH_DIST) {
                    adj.prefetch_offsets(ahead);
                }
                if let Some(&(ahead, _)) = self.frontier.get(fi + FRONTIER_PREFETCH_DIST / 2) {
                    adj.prefetch_row(ahead);
                }
                let (node, src) = self.frontier[fi];
                let row = adj.row(node);
                if row.is_empty() || fanout == 0 {
                    continue;
                }
                let bound = if temporal {
                    self.times[src as usize]
                } else {
                    f64::INFINITY
                };
                let (start, picks) = (row.start, &mut self.picks);
                self.rows.draw(plan, node, row, bound, fanout, |position| {
                    adj.prefetch_edge(start + position);
                    picks.push(Pick {
                        src,
                        eid: (start + position) as u64,
                    });
                })?;
                if self.picks.len() >= A::PICK_BLOCK {
                    self.emit_picks(adj, plan)?;
                }
            }
            self.emit_picks(adj, plan)?;

            record(Stage {
                nodes: self.next_frontier.len(),
                edges: self.edges.len() - edges_before,
            });
            if plan.cumulative {
                // Re-expand everything seen so far next hop; edges an
                // earlier hop emitted are dropped as they come up again.
                self.frontier.extend_from_slice(&self.next_frontier);
            } else {
                std::mem::swap(&mut self.frontier, &mut self.next_frontier);
            }
        }
        Ok(())
    }

    /// Resolve the pending picks and emit their edges in draw order.
    fn emit_picks<A: Adjacency>(&mut self, adj: &mut A, plan: &Plan<'_>) -> Result<(), A::Error> {
        let num_nodes = adj.num_nodes();
        let timestamps = plan.draw.timestamps();
        let mut picks = std::mem::take(&mut self.picks);
        for block in picks.chunks(A::PICK_BLOCK) {
            self.neighbors.clear();
            adj.resolve(block, &mut self.neighbors)?;
            for &neighbor in &self.neighbors {
                self.nodes.prefetch(neighbor);
            }
            for (pick, &neighbor) in block.iter().zip(&self.neighbors) {
                // Edge bodies may be loaded unvalidated: a corrupt
                // destination is dropped, not turned into a node.
                if neighbor as usize >= num_nodes {
                    continue;
                }
                // Repeats within one hop come from drawing with replacement
                // and stay.
                if plan.cumulative
                    && *self.emitted_at.entry(pick.eid).or_insert(self.hop) != self.hop
                {
                    continue;
                }
                let (dst, is_new) = self.nodes.register(neighbor);
                if is_new {
                    self.next_frontier.push((neighbor, dst));
                }
                if let Some(timestamps) = timestamps {
                    // A node may only look back from the earliest edge that
                    // reached it, up to the hop that expands it.
                    let reached = timestamps[pick.eid as usize];
                    if is_new {
                        self.times.push(reached);
                    } else if dst >= self.hop_first {
                        let bound = &mut self.times[dst as usize];
                        *bound = bound.min(reached);
                    }
                }
                self.edges.push(pick.src, dst, pick.eid);
            }
        }
        picks.clear();
        self.picks = picks;
        Ok(())
    }

    /// Apply `plan.rewrite` to the pass that began at the given lengths.
    fn rewrite(&mut self, plan: &Plan<'_>, first_node: usize, first_edge: usize) {
        match plan.rewrite {
            Rewrite::Keep => {}
            Rewrite::Mirror => self.mirror(first_edge),
            Rewrite::Induce(csr) => {
                self.edges.truncate(first_edge);
                self.induce(csr, plan.draw.timestamps(), first_node);
            }
        }
    }

    /// Emit every graph edge between the pass's nodes — O(sum of their
    /// degrees). Under a temporal draw an edge must predate its source's
    /// bound, the rule sampling applied.
    fn induce(&mut self, csr: CsrView<'_>, timestamps: Option<&[f64]>, first_node: usize) {
        for src in first_node..self.nodes.len() {
            let row = csr.neighbor_range(self.nodes.ids()[src]);
            let start = row.start;
            for (i, &neighbor) in csr.edges()[row].iter().enumerate() {
                let position = start + i;
                let eligible = timestamps.is_none_or(|ts| ts[position] < self.times[src]);
                if eligible && let Some(dst) = self.nodes.local(neighbor) {
                    self.edges.push(src as u32, dst, position as u64);
                }
            }
        }
    }

    /// Drop repeated endpoint pairs, then append the reverse of each edge
    /// whose reverse is absent: every ordered pair ends up present once.
    fn mirror(&mut self, first_edge: usize) {
        let pair = |src: u32, dst: u32| (u64::from(src) << 32) | u64::from(dst);
        let Self { edges, pairs, .. } = self;
        pairs.clear();
        let mut kept = first_edge;
        for i in first_edge..edges.len() {
            if pairs.insert(pair(edges.src[i], edges.dst[i])) {
                edges.copy(i, kept);
                kept += 1;
            }
        }
        edges.truncate(kept);
        for i in first_edge..kept {
            let (src, dst) = (edges.src[i], edges.dst[i]);
            if pairs.insert(pair(dst, src)) {
                // A reverse edge carries its forward edge's id.
                let eid = edges.ids.get(i).copied().unwrap_or_default();
                edges.push(dst, src, eid);
            }
        }
    }
}

/// Scratch for drawing positions out of one row.
struct RowScratch {
    picker: Picker,
    /// Positions a capped hub is drawn from, ascending.
    capped: Vec<usize>,
    capped_weights: Vec<f32>,
    /// Temporal: positions before the bound.
    eligible: Vec<usize>,
    /// `(sort key, position)` pairs for top-k selection.
    keyed: Vec<(f64, usize)>,
    cumulative_weights: Vec<f64>,
    /// Whether each long row visited so far is stored in time order.
    time_sorted: FxHashMap<NodeId, bool>,
}

impl RowScratch {
    fn new(seed: u64) -> Self {
        Self {
            picker: Picker::new(seed),
            capped: Vec::new(),
            capped_weights: Vec::new(),
            eligible: Vec::new(),
            keyed: Vec::new(),
            cumulative_weights: Vec::new(),
            time_sorted: FxHashMap::default(),
        }
    }

    /// Pass up to `k` positions of `row` to `pick`, as `plan.draw` asks.
    ///
    /// # Errors
    /// [`SampleError::UnusableWeights`] when a weighted row holds a weight
    /// that is negative or not finite, or no positive weight at all.
    #[inline]
    fn draw(
        &mut self,
        plan: &Plan<'_>,
        node: NodeId,
        row: Range<usize>,
        bound: f64,
        k: usize,
        mut pick: impl FnMut(usize),
    ) -> Result<(), SampleError> {
        match plan.draw {
            RowDraw::Uniform { replace } => self.picker.draw(row.len(), k, replace, pick),
            RowDraw::Weighted {
                replace,
                max_degree,
                weights,
            } => {
                let weights = &weights[row];
                let capped = self.cap(weights.len(), max_degree, plan.telemetry);
                if capped {
                    self.capped_weights.clear();
                    self.capped_weights
                        .extend(self.capped.iter().map(|&i| weights[i]));
                }
                let Self {
                    picker,
                    capped: positions,
                    capped_weights,
                    keyed,
                    cumulative_weights,
                    ..
                } = self;
                let considered: &[f32] = if capped { capped_weights } else { weights };
                let usable = considered
                    .iter()
                    .all(|&w| (0.0..f32::INFINITY).contains(&w));
                let any = considered.iter().any(|&w| w > 0.0);
                if !usable || (!any && !capped) {
                    return Err(SampleError::UnusableWeights { node });
                }
                if any {
                    let pick = |i: usize| pick(if capped { positions[i] } else { i });
                    if replace && k != ALL_NEIGHBORS {
                        weighted_repeats(picker, cumulative_weights, considered, k, pick);
                    } else {
                        weighted_distinct(picker, keyed, considered, k, pick);
                    }
                }
            }
            RowDraw::Temporal {
                strategy,
                timestamps,
            } => {
                let times = &timestamps[row];
                if self.is_time_sorted(node, times, strategy) {
                    let valid = times.partition_point(|&t| t < bound);
                    match strategy {
                        TemporalStrategy::Uniform { replace, .. } => {
                            self.picker.draw(valid, k, replace, pick);
                        }
                        TemporalStrategy::Last => (valid - k.min(valid)..valid).for_each(pick),
                    }
                } else {
                    self.draw_scanned(plan, strategy, times, bound, k, pick);
                }
            }
        }
        Ok(())
    }

    /// Temporal draw from a row in no known order: O(degree).
    fn draw_scanned(
        &mut self,
        plan: &Plan<'_>,
        strategy: TemporalStrategy,
        times: &[f64],
        bound: f64,
        k: usize,
        mut pick: impl FnMut(usize),
    ) {
        match strategy {
            TemporalStrategy::Uniform {
                replace,
                max_degree,
            } => {
                let capped = self.cap(times.len(), max_degree, plan.telemetry);
                let Self {
                    picker,
                    capped: positions,
                    eligible,
                    ..
                } = self;
                eligible.clear();
                if capped {
                    eligible.extend(positions.iter().filter(|&&i| times[i] < bound));
                } else {
                    eligible.extend((0..times.len()).filter(|&i| times[i] < bound));
                }
                picker.draw(eligible.len(), k, replace, |i| pick(eligible[i]));
            }
            TemporalStrategy::Last => {
                self.keyed.clear();
                self.keyed.extend(
                    times
                        .iter()
                        .enumerate()
                        .filter(|&(_, &t)| t < bound)
                        .map(|(i, &t)| (t, i)),
                );
                let take = k.min(self.keyed.len());
                if take < self.keyed.len() && take > 0 {
                    self.keyed
                        .select_nth_unstable_by(take - 1, |a, b| b.0.total_cmp(&a.0));
                }
                self.keyed[..take].iter().for_each(|&(_, i)| pick(i));
            }
        }
    }

    /// Draw `max_degree` positions of a longer row into `capped`. Returns
    /// whether the row was that long.
    fn cap(
        &mut self,
        degree: usize,
        max_degree: Option<NonZeroUsize>,
        telemetry: Option<&SamplingTelemetry>,
    ) -> bool {
        let Some(cap) = max_degree
            .map(NonZeroUsize::get)
            .filter(|&cap| cap < degree)
        else {
            return false;
        };
        if let Some(telemetry) = telemetry {
            telemetry.record_hub_node();
        }
        crate::probe!(hub_node_capped, degree, cap);
        let Self { picker, capped, .. } = self;
        capped.clear();
        picker.draw(degree, cap, false, |i| capped.push(i));
        capped.sort_unstable();
        true
    }

    /// Whether a row too long to scan, or to scan in full, is stored in time
    /// order: checked on first visit, since the graph is immutable for the
    /// sampler's lifetime.
    fn is_time_sorted(&mut self, node: NodeId, times: &[f64], strategy: TemporalStrategy) -> bool {
        let scan = match strategy {
            TemporalStrategy::Uniform {
                max_degree: Some(cap),
                ..
            } => cap.get().min(TIME_SCAN_ROW),
            TemporalStrategy::Uniform { .. } | TemporalStrategy::Last => TIME_SCAN_ROW,
        };
        times.len() > scan
            && *self
                .time_sorted
                .entry(node)
                .or_insert_with(|| times.is_sorted())
    }
}

/// `k` independent draws proportional to `weights`, whose total is positive.
fn weighted_repeats(
    picker: &mut Picker,
    cumulative: &mut Vec<f64>,
    weights: &[f32],
    k: usize,
    mut pick: impl FnMut(usize),
) {
    cumulative.clear();
    let mut total = 0.0f64;
    cumulative.extend(weights.iter().map(|&w| {
        total += f64::from(w);
        total
    }));
    // The last positive weight: rounding `u` up to `total` lands here.
    let last = cumulative.partition_point(|&c| c < total);
    let scale = total / (u64::MAX as f64);
    for _ in 0..k {
        let u = (picker.next_u64() as f64) * scale;
        pick(cumulative.partition_point(|&c| c <= u).min(last));
    }
}

/// Up to `k` distinct positions, each round proportional to `weights`
/// (Efraimidis-Spirakis: the `k` smallest `Exp(1) / w`). A zero weight is
/// never drawn.
fn weighted_distinct(
    picker: &mut Picker,
    keyed: &mut Vec<(f64, usize)>,
    weights: &[f32],
    k: usize,
    mut pick: impl FnMut(usize),
) {
    if k >= weights.len() {
        (0..weights.len())
            .filter(|&i| weights[i] > 0.0)
            .for_each(pick);
        return;
    }
    keyed.clear();
    keyed.extend(weights.iter().enumerate().map(|(i, &w)| {
        // `u` is uniform in (0, 1], so its log is finite.
        let u = ((picker.next_u64() >> 11) as f64 + 1.0) * (1.0 / (1u64 << 53) as f64);
        let key = if w > 0.0 {
            -u.ln() / f64::from(w)
        } else {
            f64::INFINITY
        };
        (key, i)
    }));
    keyed.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
    keyed[..k]
        .iter()
        .filter(|(key, _)| key.is_finite())
        .for_each(|&(_, i)| pick(i));
}
