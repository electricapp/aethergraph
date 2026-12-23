//! Splitting whole-graph passes over scoped threads.

use std::ops::Range;

/// Below this many elements one thread finishes before others would start.
const MIN_PARALLEL: usize = 1 << 20;

/// Threads worth using for a pass over `work` elements.
pub(crate) fn threads_for(work: usize) -> usize {
    if work < MIN_PARALLEL {
        return 1;
    }
    std::thread::available_parallelism().map_or(1, |n| n.get().min(16))
}

/// Run `f` on every item, one thread each. A single item runs inline.
pub(crate) fn for_each<T: Send>(items: Vec<T>, f: impl Fn(T) + Sync) {
    if items.len() <= 1 {
        return items.into_iter().for_each(f);
    }
    std::thread::scope(|s| {
        for item in items {
            s.spawn(|| f(item));
        }
    });
}

/// Partition the vertices of a CSR into `parts` contiguous ranges of about
/// equal edge count, so one hub-heavy stretch doesn't serialize the pass.
pub(crate) fn split_by_edges(offsets: &[u64], parts: usize) -> Vec<Range<usize>> {
    let vertices = offsets.len() - 1;
    let edges = offsets[vertices];
    let mut start = 0;
    (1..=parts)
        .map(|p| {
            let end = if p == parts {
                vertices
            } else {
                let target = (u128::from(edges) * p as u128 / parts as u128) as u64;
                offsets
                    .partition_point(|&o| o < target)
                    .clamp(start, vertices)
            };
            std::mem::replace(&mut start, end)..end
        })
        .collect()
}

/// Cut `slice` into consecutive pieces of the given lengths.
pub(crate) fn split_lengths<T>(
    mut slice: &mut [T],
    lengths: impl IntoIterator<Item = usize>,
) -> Vec<&mut [T]> {
    lengths
        .into_iter()
        .map(|n| slice.split_off_mut(..n).expect("lengths fit the slice"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edge_split_covers_every_vertex_once() {
        for degrees in [
            vec![],
            vec![0, 0, 0],
            vec![1_000_000, 1, 1],
            vec![1, 1, 1_000_000],
            (0..100).collect::<Vec<u64>>(),
        ] {
            let mut offsets = vec![0u64];
            for d in &degrees {
                offsets.push(offsets.last().unwrap() + d);
            }
            for parts in 1..9 {
                let ranges = split_by_edges(&offsets, parts);
                assert_eq!(ranges.len(), parts);
                let covered: Vec<usize> = ranges.into_iter().flatten().collect();
                assert!(covered.into_iter().eq(0..degrees.len()));
            }
        }
    }
}
