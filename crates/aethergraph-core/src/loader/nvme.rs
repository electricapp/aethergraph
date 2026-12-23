//! Sampling a graph whose edge body stays on disk.
//!
//! Offsets live in memory, so every position is drawn before any edge is
//! read: a hop's picks become one sorted, coalesced batch of reads, and a
//! hub costs its picks rather than its whole adjacency list. Everything else
//! is the shared [`Kernel`](super::kernel::Kernel).

use super::kernel::{Adjacency, Pick, Plan, Rewrite, RowDraw};
use super::prefetch::BuildError;
use super::sampler::{Draw, SamplingConfig, SubgraphType};
use crate::graph::NodeId;
use crate::internal::prefetch::prefetch_read;
use std::ops::Range;

/// Picked edge positions this close share one read: a single request covers
/// a page of neighbors.
const EDGE_RUN_GAP: u64 = 1024;

/// Upper bound on one coalesced read, in edges.
const EDGE_RUN_MAX: u64 = 1 << 20;

/// One coalesced read of the edge body: `len` entries starting at edge
/// `start`, landing at entry `base` of the landing buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct EdgeRun {
    pub start: u64,
    pub len: usize,
    pub base: usize,
}

/// Reusable read-planning scratch.
#[derive(Default)]
pub(super) struct ReadPlan {
    order: Vec<u32>,
    /// Landing entry of each pick.
    slots: Vec<usize>,
    runs: Vec<EdgeRun>,
    landing: Vec<NodeId>,
}

impl ReadPlan {
    /// Cover every pick: sort the positions, merge neighbors within
    /// [`EDGE_RUN_GAP`] into one run, and record where each pick lands.
    /// Sizes `landing` to hold every run.
    fn cover(&mut self, picks: &[Pick]) {
        self.order.clear();
        self.order.extend(0..picks.len() as u32);
        self.order.sort_unstable_by_key(|&i| picks[i as usize].eid);
        self.slots.clear();
        self.slots.resize(picks.len(), 0);
        self.runs.clear();

        let mut total = 0usize;
        for &i in &self.order {
            let edge = picks[i as usize].eid;
            let mut run = match self.runs.pop() {
                Some(run)
                    if edge < run.start + run.len as u64 + EDGE_RUN_GAP
                        && edge - run.start < EDGE_RUN_MAX =>
                {
                    run
                }
                last => {
                    self.runs.extend(last);
                    EdgeRun {
                        start: edge,
                        len: 0,
                        base: total,
                    }
                }
            };
            let len = run.len.max((edge + 1 - run.start) as usize);
            total += len - run.len;
            run.len = len;
            self.slots[i as usize] = run.base + (edge - run.start) as usize;
            self.runs.push(run);
        }
        self.landing.clear();
        self.landing.resize(total, 0);
    }
}

/// A CSR with its offsets in memory and its edge body behind `fetch`, which
/// fills the landing buffer for a set of runs.
pub(super) struct DiskAdjacency<'a, F> {
    pub offsets: &'a [u64],
    pub reads: &'a mut ReadPlan,
    pub fetch: F,
}

impl<F> Adjacency for DiskAdjacency<'_, F>
where
    F: FnMut(&[EdgeRun], &mut [NodeId]) -> anyhow::Result<()>,
{
    type Error = anyhow::Error;

    /// A whole hop per submission.
    const PICK_BLOCK: usize = usize::MAX;

    fn num_nodes(&self) -> usize {
        self.offsets.len() - 1
    }

    fn row(&self, node: NodeId) -> Range<usize> {
        self.offsets[node as usize] as usize..self.offsets[node as usize + 1] as usize
    }

    fn prefetch_offsets(&self, node: NodeId) {
        if let Some(offset) = self.offsets.get(node as usize) {
            prefetch_read(offset);
        }
    }

    fn resolve(&mut self, picks: &[Pick], out: &mut Vec<NodeId>) -> anyhow::Result<()> {
        self.reads.cover(picks);
        let ReadPlan {
            slots,
            runs,
            landing,
            ..
        } = &mut *self.reads;
        (self.fetch)(runs, landing)?;
        out.extend(slots.iter().map(|&slot| NodeId::from_le(landing[slot])));
        Ok(())
    }
}

/// The plan `config` makes over an on-disk graph, which has only topology.
///
/// # Errors
/// [`BuildError::Unsupported`] for a draw that reads per-edge data, and for
/// options that would read whole rows or submit seed by seed.
pub(super) fn plan(config: &SamplingConfig) -> Result<Plan<'_>, BuildError> {
    let Draw::Uniform { replace } = config.draw else {
        return Err(BuildError::Unsupported("weighted and temporal draws"));
    };
    if config.disjoint {
        return Err(BuildError::Unsupported("disjoint = true"));
    }
    Ok(Plan {
        fanout: &config.fanout,
        draw: RowDraw::Uniform { replace },
        cumulative: config.cumulative,
        rewrite: match config.subgraph_type {
            SubgraphType::Directional => Rewrite::Keep,
            SubgraphType::Bidirectional => Rewrite::Mirror,
            SubgraphType::Induced => {
                return Err(BuildError::Unsupported("subgraph_type = Induced"));
            }
        },
        isolate: false,
        telemetry: config.telemetry.as_deref(),
    })
}

#[cfg(target_os = "linux")]
pub(super) use disk::NvmeSampler;

#[cfg(target_os = "linux")]
mod disk {
    use super::{DiskAdjacency, ReadPlan, plan};
    use crate::graph::NodeId;
    use crate::internal::mmap::CsrFile;
    use crate::internal::uring::{OneThread, UringHandle, batch_read, open_ring};
    use crate::loader::kernel::Kernel;
    use crate::loader::sampler::{SampledSubgraph, SamplingConfig};
    use crate::loader::seeds::Seeds;
    use anyhow::Context;
    use std::os::unix::fs::FileExt;
    use std::os::unix::io::AsRawFd;
    use std::sync::Arc;

    /// A sampler over a [`CsrFile`], owning the ring it reads through and so
    /// staying on the thread that built it.
    pub(in crate::loader) struct NvmeSampler {
        graph: Arc<CsrFile>,
        config: SamplingConfig,
        kernel: Kernel,
        reads: ReadPlan,
        /// `None` where the host refuses io_uring: positional reads serve.
        ring: Option<UringHandle<OneThread>>,
    }

    impl NvmeSampler {
        pub(in crate::loader) fn new(
            graph: Arc<CsrFile>,
            config: SamplingConfig,
        ) -> anyhow::Result<Self> {
            Ok(Self {
                ring: open_ring(&graph.file),
                kernel: Kernel::new(graph.num_nodes(), 0, config.track_edge_ids),
                graph,
                config,
                reads: ReadPlan::default(),
            })
        }

        pub(in crate::loader) fn reseed(&mut self, seed: u64) {
            self.kernel.reseed(seed);
        }

        pub(in crate::loader) fn sample(
            &mut self,
            seeds: &Seeds,
        ) -> anyhow::Result<SampledSubgraph> {
            let Self {
                graph,
                config,
                kernel,
                reads,
                ring,
            } = self;
            seeds.fit(graph.num_nodes(), false)?;
            let mut adjacency = DiskAdjacency {
                offsets: &graph.offsets,
                reads,
                fetch: |runs: &[super::EdgeRun], landing: &mut [NodeId]| {
                    let Some(ring) = ring else {
                        return read_runs(graph, runs, landing);
                    };
                    let base = landing.as_mut_ptr().cast::<u8>();
                    let reads: Vec<(u64, *mut u8, usize)> = runs
                        .iter()
                        .map(|run| {
                            // SAFETY: the plan sized `landing` to cover every
                            // run's `base..base + len` entries.
                            let ptr = unsafe { base.add(run.base * size_of::<NodeId>()) };
                            (
                                graph.edges_start + run.start * size_of::<NodeId>() as u64,
                                ptr,
                                run.len * size_of::<NodeId>(),
                            )
                        })
                        .collect();
                    // SAFETY: each ptr addresses `len` writable bytes inside
                    // `landing`, which outlives this call; batch_read reaps
                    // every submitted completion before returning.
                    unsafe { batch_read(ring, graph.file.as_raw_fd(), &reads) }
                },
            };
            kernel.sample(&mut adjacency, &plan(config)?, seeds)
        }
    }

    /// Fill `landing` with one positional read per run.
    fn read_runs(
        graph: &CsrFile,
        runs: &[super::EdgeRun],
        landing: &mut [NodeId],
    ) -> anyhow::Result<()> {
        for run in runs {
            let entries = &mut landing[run.base..run.base + run.len];
            let offset = graph.edges_start + run.start * size_of::<NodeId>() as u64;
            graph
                .file
                .read_exact_at(bytemuck::cast_slice_mut(entries), offset)
                .with_context(|| format!("failed to read edges at {}", run.start))?;
        }
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// The sampler draws the same subgraph from a ring and from
        /// positional reads.
        #[test]
        fn a_host_without_io_uring_samples_the_same() {
            let graph = crate::loader::sampler::tests::skewed_graph();
            let file = tempfile::NamedTempFile::new().unwrap();
            crate::internal::mmap::save_graph(&graph, file.path()).unwrap();
            let disk = Arc::new(CsrFile::open(file.path()).unwrap());
            let config = SamplingConfig {
                fanout: vec![8, 6, 4],
                ..Default::default()
            };
            let seeds = Seeds::new(vec![5, 2, 4000, 17], graph.num_nodes()).unwrap();
            let sample = |with_ring: bool| {
                let mut sampler = NvmeSampler::new(Arc::clone(&disk), config.clone()).unwrap();
                if !with_ring {
                    sampler.ring = None;
                }
                sampler.reseed(3);
                sampler.sample(&seeds).unwrap()
            };
            let (ring, positional) = (sample(true), sample(false));
            assert!(ring.num_edges() > 100);
            assert_eq!(ring.nodes, positional.nodes);
            assert_eq!(ring.edge_ids, positional.edge_ids);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Graph;
    use crate::loader::kernel::Kernel;
    use crate::loader::sampler::{NeighborSampler, SampledSubgraph, batch_seed};
    use crate::loader::seeds::Seeds;

    /// Sample `graph` through the disk path, reading runs from memory.
    fn sample_from_disk(graph: &Graph, config: &SamplingConfig, seeds: &Seeds) -> SampledSubgraph {
        let seed = config.seed.unwrap();
        let mut kernel = Kernel::new(graph.num_nodes(), seed, config.track_edge_ids);
        let mut adjacency = DiskAdjacency {
            offsets: graph.offsets(),
            reads: &mut ReadPlan::default(),
            fetch: |runs: &[EdgeRun], landing: &mut [NodeId]| {
                for run in runs {
                    let at = run.start as usize;
                    landing[run.base..run.base + run.len]
                        .copy_from_slice(&graph.edges()[at..at + run.len]);
                }
                Ok(())
            },
        };
        kernel
            .sample(&mut adjacency, &plan(config).unwrap(), seeds)
            .unwrap()
    }

    /// Where neighbors are read from never changes what is sampled.
    #[test]
    fn disk_and_memory_sample_the_same_subgraph() {
        let graph = crate::loader::sampler::tests::skewed_graph();
        let seeds = Seeds::new(vec![5, 2, 5, 4000, 17], graph.num_nodes()).unwrap();
        for replace in [false, true] {
            for cumulative in [false, true] {
                for subgraph_type in [SubgraphType::Directional, SubgraphType::Bidirectional] {
                    let config = SamplingConfig {
                        fanout: vec![8, 6, 4],
                        draw: Draw::Uniform { replace },
                        cumulative,
                        subgraph_type,
                        seed: Some(batch_seed(9, 1)),
                        ..Default::default()
                    };
                    let disk = sample_from_disk(&graph, &config, &seeds);
                    let memory = NeighborSampler::new(&graph, config)
                        .unwrap()
                        .sample(&seeds)
                        .unwrap();
                    assert!(disk.num_edges() > 100);
                    assert_eq!(disk.nodes, memory.nodes);
                    assert_eq!(disk.edge_src_local, memory.edge_src_local);
                    assert_eq!(disk.edge_dst_local, memory.edge_dst_local);
                    assert_eq!(disk.edge_ids, memory.edge_ids);
                    assert_eq!(disk.seed_indices, memory.seed_indices);
                    assert_eq!(disk.hop_counts, memory.hop_counts);
                }
            }
        }
    }

    #[test]
    fn reads_touch_only_picked_clusters() {
        // A hub of degree 10M with three picks costs three small reads, not
        // a 40 MB list.
        let picks = [9_000_000, 12, 9_000_001, 5_000_000].map(|eid| Pick { src: 0, eid });
        let mut plan = ReadPlan::default();
        plan.cover(&picks);
        let run = |start, len, base| EdgeRun { start, len, base };
        assert_eq!(
            plan.runs,
            vec![run(12, 1, 0), run(5_000_000, 1, 1), run(9_000_000, 2, 2)]
        );
        assert_eq!(plan.landing.len(), 4);
        assert_eq!(plan.slots, vec![2, 0, 3, 1]);
    }

    #[test]
    fn runs_merge_within_the_gap_and_stop_at_the_limit() {
        let picks = [0, 0, 1000, 1_048_575, 1_048_576].map(|eid| Pick { src: 0, eid });
        let mut plan = ReadPlan::default();
        plan.cover(&picks);
        let covered = |slot: usize| {
            let run = plan
                .runs
                .iter()
                .find(|r| (r.base..r.base + r.len).contains(&slot))
                .unwrap();
            run.start + (slot - run.base) as u64
        };
        for (pick, &slot) in picks.iter().zip(&plan.slots) {
            assert_eq!(covered(slot), pick.eid);
        }
        assert!(plan.runs.iter().all(|r| r.len as u64 <= EDGE_RUN_MAX));
        assert_eq!(plan.runs[0].len, 1001);
    }

    #[test]
    fn options_that_need_more_than_topology_are_refused() {
        let unsupported = |config: SamplingConfig| {
            assert!(matches!(plan(&config), Err(BuildError::Unsupported(_))));
        };
        unsupported(SamplingConfig {
            draw: Draw::Weighted {
                replace: false,
                max_degree: None,
            },
            ..Default::default()
        });
        unsupported(SamplingConfig {
            disjoint: true,
            ..Default::default()
        });
        unsupported(SamplingConfig {
            subgraph_type: SubgraphType::Induced,
            ..Default::default()
        });
    }
}
