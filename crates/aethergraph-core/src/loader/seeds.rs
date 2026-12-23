//! Seed batches, checked once where they enter the system.

use super::sampler::SampleError;
use crate::graph::NodeId;

/// Seed node IDs proven to lie in `[0, num_nodes)`, with an optional time
/// bound per seed.
///
/// Built once where seeds enter the system; samplers take it by reference
/// and index their node-sized tables without re-checking.
#[derive(Debug, Clone, PartialEq)]
pub struct Seeds {
    ids: Vec<NodeId>,
    times: Option<Vec<f64>>,
    num_nodes: usize,
}

/// Why a seed batch was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeedError {
    /// The ID at `position` is at or past `num_nodes`.
    OutOfRange {
        position: usize,
        seed: NodeId,
        num_nodes: usize,
    },
    /// `input_times` does not hold one time per seed.
    TimesLength { seeds: usize, times: usize },
    /// The time at `position` is NaN, which no edge is before or after.
    TimeIsNan { position: usize },
}

impl std::fmt::Display for SeedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OutOfRange {
                position,
                seed,
                num_nodes,
            } => write!(
                f,
                "seed node {seed} (position {position}) is out of range for {num_nodes} nodes"
            ),
            Self::TimesLength { seeds, times } => {
                write!(f, "input_times holds {times} times for {seeds} seeds")
            }
            Self::TimeIsNan { position } => write!(f, "input_times[{position}] is NaN"),
        }
    }
}

impl std::error::Error for SeedError {}

impl Seeds {
    /// Check every ID against `num_nodes` — the graph's node count, or the
    /// seed node type's count for heterogeneous sampling.
    ///
    /// # Errors
    /// [`SeedError::OutOfRange`] naming the first ID at or past `num_nodes`.
    pub fn new(ids: Vec<NodeId>, num_nodes: usize) -> Result<Self, SeedError> {
        if let Some(position) = ids.iter().position(|&id| id as usize >= num_nodes) {
            return Err(SeedError::OutOfRange {
                position,
                seed: ids[position],
                num_nodes,
            });
        }
        Ok(Self {
            ids,
            times: None,
            num_nodes,
        })
    }

    /// Bound each seed in time: a temporal draw reaches only edges before
    /// `times[i]` from seed `i`. Without times every seed is unbounded.
    ///
    /// # Errors
    /// [`SeedError::TimesLength`] unless there is one time per seed, and
    /// [`SeedError::TimeIsNan`] for the first NaN.
    pub fn with_times(mut self, times: Vec<f64>) -> Result<Self, SeedError> {
        if times.len() != self.ids.len() {
            return Err(SeedError::TimesLength {
                seeds: self.ids.len(),
                times: times.len(),
            });
        }
        if let Some(position) = times.iter().position(|t| t.is_nan()) {
            return Err(SeedError::TimeIsNan { position });
        }
        self.times = Some(times);
        Ok(self)
    }

    /// The checked IDs, in input order (duplicates preserved).
    #[inline]
    pub fn ids(&self) -> &[NodeId] {
        &self.ids
    }

    /// One time bound per seed, or `None` when every seed is unbounded.
    #[inline]
    pub fn times(&self) -> Option<&[f64]> {
        self.times.as_deref()
    }

    /// The node count the IDs were checked against.
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Whether a sampler over `num_nodes` nodes can take this batch.
    pub(crate) fn fit(&self, num_nodes: usize, temporal: bool) -> Result<(), SampleError> {
        if self.num_nodes > num_nodes {
            return Err(SampleError::SeedsExceedGraph {
                checked_against: self.num_nodes,
                num_nodes,
            });
        }
        if self.times.is_some() && !temporal {
            return Err(SampleError::TimesWithoutTemporalDraw);
        }
        Ok(())
    }
}
