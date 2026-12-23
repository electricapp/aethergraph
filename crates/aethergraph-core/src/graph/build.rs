//! Counting-sort CSR construction, shared by edge lists and transposes.
//!
//! Degrees are counted straight into the offsets array, and the fill walks
//! the edges backwards while decrementing row ends in place, so a build
//! needs no memory beside its input and output. The fill splits the rows
//! into ranges of equal edge count; each task scans the whole input and
//! writes only its own rows, which keeps the sort stable and every output
//! slice exclusively owned.

use super::csr::{
    Csr, CsrParts, EdgeOffset, MAX_NODES, NodeId, PARALLEL_EDGES, Section, alloc_hinted, as_atomic,
    check_weights, first_nan,
};
use anyhow::Result;
use rayon::prelude::*;
use std::ops::Range;
use std::sync::atomic::Ordering;

/// Most tasks a fill splits into. Each one rereads the whole input, so more
/// tasks add memory traffic without adding write parallelism.
const MAX_FILL_TASKS: usize = 16;

/// Edges in the caller's order, with optional per-edge columns.
///
/// Every array has one entry per edge, weights are finite and non-negative,
/// and no timestamp is NaN. Endpoints are checked when a graph is built.
#[derive(Debug, Clone, Copy)]
pub struct EdgeList<'a> {
    src: &'a [NodeId],
    dst: &'a [NodeId],
    weights: Option<&'a [f32]>,
    timestamps: Option<&'a [f64]>,
}

impl<'a> EdgeList<'a> {
    pub fn new(
        src: &'a [NodeId],
        dst: &'a [NodeId],
        weights: Option<&'a [f32]>,
        timestamps: Option<&'a [f64]>,
    ) -> Result<Self> {
        for (name, len) in [
            ("dst", Some(dst.len())),
            ("weights", weights.map(<[f32]>::len)),
            ("timestamps", timestamps.map(<[f64]>::len)),
        ] {
            if let Some(len) = len {
                anyhow::ensure!(
                    len == src.len(),
                    "{name} length {len} doesn't match src length {}",
                    src.len()
                );
            }
        }
        if let Some(w) = weights {
            check_weights(w, false)?;
        }
        if let Some(edge) = timestamps.and_then(|ts| first_nan(ts, false)) {
            anyhow::bail!("timestamp of edge {edge} is NaN");
        }
        Ok(Self {
            src,
            dst,
            weights,
            timestamps,
        })
    }

    fn columns(&self) -> Columns<'a> {
        Columns {
            weights: self.weights,
            timestamps: self.timestamps,
        }
    }
}

/// Per-edge input columns, indexed like the edges they belong to.
#[derive(Clone, Copy, Default)]
struct Columns<'a> {
    weights: Option<&'a [f32]>,
    timestamps: Option<&'a [f64]>,
}

/// Edges that can be walked from last to first as `(index, row, column)`.
trait ReverseEdges: Sync {
    fn rev(&self, visit: impl FnMut(usize, NodeId, NodeId));
}

/// An edge list read through index accessors.
struct Coo<S, D> {
    len: usize,
    src: S,
    dst: D,
}

impl<S, D> ReverseEdges for Coo<S, D>
where
    S: Fn(usize) -> NodeId + Sync,
    D: Fn(usize) -> NodeId + Sync,
{
    #[inline(always)]
    fn rev(&self, mut visit: impl FnMut(usize, NodeId, NodeId)) {
        for i in (0..self.len).rev() {
            visit(i, (self.src)(i), (self.dst)(i));
        }
    }
}

/// The edges of a CSR with both ends swapped.
struct Reversed<'a>(&'a Csr);

impl ReverseEdges for Reversed<'_> {
    #[inline(always)]
    fn rev(&self, mut visit: impl FnMut(usize, NodeId, NodeId)) {
        let view = self.0.csr_view();
        for u in (0..view.num_nodes() as NodeId).rev() {
            for e in view.neighbor_range(u).rev() {
                visit(e, view.edges()[e], u);
            }
        }
    }
}

/// Output arrays of a build, in CSR order.
struct Filled {
    edges: Vec<NodeId>,
    weights: Option<Vec<f32>>,
    timestamps: Option<Vec<f64>>,
    order: Option<Vec<u64>>,
}

impl Filled {
    fn alloc(num_edges: usize, columns: &Columns<'_>, want_order: bool) -> Self {
        Self {
            edges: alloc_hinted(num_edges),
            weights: columns.weights.map(|_| alloc_hinted(num_edges)),
            timestamps: columns.timestamps.map(|_| alloc_hinted(num_edges)),
            order: want_order.then(|| alloc_hinted(num_edges)),
        }
    }

    fn into_csr(self, offsets: Vec<EdgeOffset>, num_dst_nodes: usize) -> (Csr, Option<Vec<u64>>) {
        let csr = CsrParts {
            num_dst_nodes,
            offsets: offsets.into(),
            edges: self.edges.into(),
            weights: self.weights.map(Section::from),
            timestamps: self.timestamps.map(Section::from),
        }
        .trusted();
        (csr, self.order)
    }
}

/// One fill task: the rows `lo..lo + ends.len()` and their output slices.
struct RowTask<'o> {
    lo: usize,
    /// First edge slot of the task's rows.
    base: EdgeOffset,
    /// Each row's end, decremented to its start as the row fills.
    ends: &'o mut [EdgeOffset],
    edges: &'o mut [NodeId],
    weights: Option<&'o mut [f32]>,
    timestamps: Option<&'o mut [f64]>,
    order: Option<&'o mut [u64]>,
}

/// Split the first `n` elements off the front of `rest`.
fn take_front<'o, T>(rest: &mut &'o mut [T], n: usize) -> &'o mut [T] {
    let (head, tail) = std::mem::take(rest).split_at_mut(n);
    *rest = tail;
    head
}

/// Stable scatter of `input` into rows. On entry `offsets[r + 1]` is row
/// `r`'s end; on return `offsets` is the finished CSR offsets array.
fn scatter(
    offsets: &mut [EdgeOffset],
    input: &impl ReverseEdges,
    columns: &Columns<'_>,
    out: &mut Filled,
) {
    let rows = offsets.len() - 1;
    let num_edges = out.edges.len() as EdgeOffset;
    let parts = if out.edges.len() > PARALLEL_EDGES {
        rayon::current_num_threads().clamp(1, MAX_FILL_TASKS)
    } else {
        1
    };

    let mut tasks = Vec::with_capacity(parts);
    {
        let mut ends = &mut offsets[1..];
        let mut edges = &mut out.edges[..];
        let mut weights = out.weights.as_deref_mut();
        let mut timestamps = out.timestamps.as_deref_mut();
        let mut order = out.order.as_deref_mut();
        let (mut lo, mut base) = (0, 0);
        for part in 1..=parts as EdgeOffset {
            let target = num_edges * part / parts as EdgeOffset;
            // Rows ending at or before this task's share of the edges.
            let count = if part == parts as EdgeOffset {
                rows - lo
            } else {
                ends.partition_point(|&end| end <= target)
            };
            let ends = take_front(&mut ends, count);
            let Some(&end) = ends.last() else { continue };
            let n = (end - base) as usize;
            tasks.push(RowTask {
                lo,
                base,
                ends,
                edges: take_front(&mut edges, n),
                weights: weights.as_mut().map(|w| take_front(w, n)),
                timestamps: timestamps.as_mut().map(|t| take_front(t, n)),
                order: order.as_mut().map(|o| take_front(o, n)),
            });
            (lo, base) = (lo + count, end);
        }
    }

    let fill = |mut task: RowTask<'_>| {
        let count = task.ends.len();
        input.rev(|i, row, col| {
            let r = (row as usize).wrapping_sub(task.lo);
            if r >= count {
                return;
            }
            task.ends[r] -= 1;
            let slot = (task.ends[r] - task.base) as usize;
            task.edges[slot] = col;
            if let (Some(out), Some(w)) = (&mut task.weights, columns.weights) {
                out[slot] = w[i];
            }
            if let (Some(out), Some(ts)) = (&mut task.timestamps, columns.timestamps) {
                out[slot] = ts[i];
            }
            if let Some(out) = &mut task.order {
                out[slot] = i as u64;
            }
        });
    };
    if tasks.len() > 1 {
        tasks.into_par_iter().for_each(fill);
    } else {
        tasks.into_iter().for_each(fill);
    }

    // Row starts sit one slot to the right of where a CSR keeps them.
    offsets.copy_within(1.., 0);
    offsets[rows] = num_edges;
}

/// Turn per-row counts in `offsets[1..]` into row ends.
fn prefix_sum(offsets: &mut [EdgeOffset]) {
    for i in 1..offsets.len() {
        offsets[i] += offsets[i - 1];
    }
}

/// Check both endpoints of every edge and count each row into `counts`,
/// one atomic add per run of equal sources so a hub's edges do not contend
/// on its counter. Returns whether the input is already grouped by source.
fn count_rows<S, D>(
    counts: &mut [EdgeOffset],
    num_dst_nodes: usize,
    input: &Coo<S, D>,
) -> Result<bool>
where
    S: Fn(usize) -> NodeId + Sync,
    D: Fn(usize) -> NodeId + Sync,
{
    let num_nodes = counts.len();
    let counts = as_atomic(counts);
    let (len, src_at, dst_at) = (input.len, &input.src, &input.dst);
    // The first bad edge in the range, and whether the range is grouped.
    let scan = |range: Range<usize>| -> (Option<usize>, bool) {
        let mut grouped = range.start == 0 || src_at(range.start - 1) <= src_at(range.start);
        let (mut row, mut run) = (0, 0);
        for i in range {
            let s = src_at(i);
            if (s as usize) >= num_nodes || (dst_at(i) as usize) >= num_dst_nodes {
                return (Some(i), false);
            }
            if s != row {
                if run > 0 {
                    counts[row as usize].fetch_add(run, Ordering::Relaxed);
                }
                grouped &= row <= s;
                (row, run) = (s, 0);
            }
            run += 1;
        }
        if run > 0 {
            counts[row as usize].fetch_add(run, Ordering::Relaxed);
        }
        (None, grouped)
    };
    let (first_bad, grouped) = if len > PARALLEL_EDGES {
        let chunk = len.div_ceil(rayon::current_num_threads() * 4);
        (0..len.div_ceil(chunk))
            .into_par_iter()
            .map(|c| scan(c * chunk..((c + 1) * chunk).min(len)))
            .reduce(
                || (None, true),
                |a, b| {
                    let first = match (a.0, b.0) {
                        (Some(x), Some(y)) => Some(x.min(y)),
                        (x, y) => x.or(y),
                    };
                    (first, a.1 && b.1)
                },
            )
    } else {
        scan(0..len)
    };
    if let Some(i) = first_bad {
        let (s, d) = (src_at(i), dst_at(i));
        if (s as usize) >= num_nodes {
            anyhow::bail!("source node {s} exceeds num_nodes {num_nodes} (edge {i})");
        }
        anyhow::bail!("destination node {d} exceeds num_nodes {num_dst_nodes} (edge {i})");
    }
    Ok(grouped)
}

/// Copy `src` into `dst`, in parallel for large arrays.
fn copy_into<T: Copy + Send + Sync>(dst: &mut [T], src: &[T]) {
    fill_with(dst, |i| src[i]);
}

/// Set `dst[i] = value(i)`, in parallel for large arrays.
fn fill_with<T: Send>(dst: &mut [T], value: impl Fn(usize) -> T + Sync) {
    if dst.len() > PARALLEL_EDGES {
        dst.par_iter_mut()
            .enumerate()
            .for_each(|(i, out)| *out = value(i));
    } else {
        for (i, out) in dst.iter_mut().enumerate() {
            *out = value(i);
        }
    }
}

fn build<S, D>(
    num_nodes: usize,
    num_dst_nodes: usize,
    input: &Coo<S, D>,
    columns: &Columns<'_>,
    want_order: bool,
) -> Result<(Csr, Option<Vec<u64>>)>
where
    S: Fn(usize) -> NodeId + Sync,
    D: Fn(usize) -> NodeId + Sync,
{
    anyhow::ensure!(
        num_nodes <= MAX_NODES,
        "num_nodes {num_nodes} exceeds the u32 node-id limit {MAX_NODES}"
    );
    anyhow::ensure!(
        num_dst_nodes <= MAX_NODES,
        "destination id space {num_dst_nodes} exceeds the u32 node-id limit {MAX_NODES}"
    );
    let mut offsets: Vec<EdgeOffset> = alloc_hinted(num_nodes + 1);
    let grouped = count_rows(&mut offsets[1..], num_dst_nodes, input)?;
    prefix_sum(&mut offsets);

    let mut out = Filled::alloc(input.len, columns, want_order);
    if grouped {
        // Grouped by source: CSR order is input order.
        fill_with(&mut out.edges, &input.dst);
        if let (Some(out), Some(w)) = (&mut out.weights, columns.weights) {
            copy_into(out, w);
        }
        if let (Some(out), Some(ts)) = (&mut out.timestamps, columns.timestamps) {
            copy_into(out, ts);
        }
        if let Some(order) = &mut out.order {
            fill_with(order, |i| i as u64);
        }
    } else {
        scatter(&mut offsets, input, columns, &mut out);
    }
    Ok(out.into_csr(offsets, num_dst_nodes))
}

fn coo<'a>(
    edges: &EdgeList<'a>,
) -> Coo<impl Fn(usize) -> NodeId + Sync + 'a, impl Fn(usize) -> NodeId + Sync + 'a> {
    let (src, dst) = (edges.src, edges.dst);
    Coo {
        len: src.len(),
        src: move |i| src[i],
        dst: move |i| dst[i],
    }
}

/// Build a CSR with one row per source in `0..num_nodes`.
pub(super) fn from_edge_list(
    num_nodes: usize,
    num_dst_nodes: usize,
    edges: &EdgeList<'_>,
) -> Result<Csr> {
    let (csr, _) = build(
        num_nodes,
        num_dst_nodes,
        &coo(edges),
        &edges.columns(),
        false,
    )?;
    Ok(csr)
}

/// [`from_edge_list`], also returning each CSR position's input index.
pub(super) fn from_edge_list_with_order(
    num_nodes: usize,
    num_dst_nodes: usize,
    edges: &EdgeList<'_>,
) -> Result<(Csr, Vec<u64>)> {
    let (csr, order) = build(
        num_nodes,
        num_dst_nodes,
        &coo(edges),
        &edges.columns(),
        true,
    )?;
    Ok((csr, order.unwrap_or_default()))
}

/// Build a CSR with one row per destination in `0..num_dst_nodes`, listing
/// the sources of the edges into it.
pub(super) fn incoming_from_edge_list(
    num_nodes: usize,
    num_dst_nodes: usize,
    edges: &EdgeList<'_>,
) -> Result<Csr> {
    let reversed = EdgeList {
        src: edges.dst,
        dst: edges.src,
        ..*edges
    };
    from_edge_list(num_dst_nodes, num_nodes, &reversed)
}

/// Build a homogeneous CSR from `(source, destination)` tuples.
pub(super) fn from_tuples(
    num_nodes: usize,
    edges: &[(NodeId, NodeId)],
    weights: Option<&[f32]>,
) -> Result<Csr> {
    if let Some(w) = weights {
        anyhow::ensure!(
            w.len() == edges.len(),
            "weights length {} doesn't match edges length {}",
            w.len(),
            edges.len()
        );
        check_weights(w, false)?;
    }
    let input = Coo {
        len: edges.len(),
        src: |i: usize| edges[i].0,
        dst: |i: usize| edges[i].1,
    };
    let columns = Columns {
        weights,
        timestamps: None,
    };
    let (csr, _) = build(num_nodes, num_nodes, &input, &columns, false)?;
    Ok(csr)
}

/// See [`Csr::transpose`].
pub(super) fn transpose(csr: &Csr, rows: usize, num_dst_nodes: usize) -> Csr {
    let columns = Columns {
        weights: csr.weights(),
        timestamps: csr.timestamps(),
    };
    transpose_with(csr, rows, num_dst_nodes, &columns)
}

/// [`Csr::transpose`] of the edges alone.
pub(super) fn transpose_topology(csr: &Csr) -> Csr {
    let columns = Columns::default();
    transpose_with(csr, csr.num_dst_nodes(), csr.num_nodes(), &columns)
}

fn transpose_with(csr: &Csr, rows: usize, num_dst_nodes: usize, columns: &Columns<'_>) -> Csr {
    let mut offsets: Vec<EdgeOffset> = alloc_hinted(rows + 1);
    {
        let counts = as_atomic(&mut offsets[1..]);
        let count = |&d: &NodeId| {
            counts[d as usize].fetch_add(1, Ordering::Relaxed);
        };
        if csr.num_edges() > PARALLEL_EDGES {
            csr.edges().par_iter().for_each(count);
        } else {
            csr.edges().iter().for_each(count);
        }
    }
    prefix_sum(&mut offsets);
    let mut out = Filled::alloc(csr.num_edges(), columns, false);
    scatter(&mut offsets, &Reversed(csr), columns, &mut out);
    out.into_csr(offsets, num_dst_nodes).0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Graph;

    /// Pseudo-random `(src, dst)` pairs over `n` nodes.
    fn scrambled(n: u32, m: u64) -> (Vec<u32>, Vec<u32>) {
        (0..m)
            .map(|i| {
                let s = (i.wrapping_mul(2_654_435_761) >> 7) % u64::from(n);
                let d = (i.wrapping_mul(40_503) >> 3) % u64::from(n);
                (s as u32, d as u32)
            })
            .unzip()
    }

    /// Weights, timestamps and the order all follow their edge, on both the
    /// serial and the partitioned fill.
    #[test]
    fn columns_and_order_follow_their_edges() {
        for m in [50, 300_000] {
            let (src, dst) = scrambled(997, m);
            let w: Vec<f32> = (0..m).map(|i| i as f32).collect();
            let ts: Vec<f64> = (0..m).map(|i| i as f64 * 0.5).collect();
            let list = EdgeList::new(&src, &dst, Some(&w), Some(&ts)).unwrap();
            let (g, order) = Graph::from_edge_list_with_order(997, &list).unwrap();
            let mut seen = vec![false; m as usize];
            for u in 0..997 {
                let mut prev = None;
                for e in g.csr_view().neighbor_range(u) {
                    let i = order[e] as usize;
                    assert_eq!((src[i], dst[i]), (u, g.edges()[e]));
                    assert_eq!(g.weights().unwrap()[e], w[i]);
                    assert_eq!(g.timestamps().unwrap()[e], ts[i]);
                    assert!(prev < Some(i), "row {u} lost its input order");
                    prev = Some(i);
                    seen[i] = true;
                }
            }
            assert!(seen.iter().all(|&s| s));
        }
    }

    #[test]
    fn grouped_input_keeps_its_order() {
        let list = EdgeList::new(&[0, 0, 2], &[2, 1, 0], None, Some(&[3.0, 1.0, 2.0])).unwrap();
        let (g, order) = Graph::from_edge_list_with_order(3, &list).unwrap();
        assert_eq!(order, [0, 1, 2]);
        assert_eq!(g.timestamps(), Some(&[3.0, 1.0, 2.0][..]));
    }

    /// One row owns nearly every edge, so most fill tasks get no rows.
    #[test]
    fn hub_rows_fill_completely() {
        let m = 200_000u32;
        let src: Vec<u32> = (0..m).map(|i| if i % 1000 == 0 { 3 } else { 1 }).collect();
        let dst: Vec<u32> = (0..m).map(|i| i % 5).collect();
        let g = Graph::from_src_dst(5, &src, &dst, None).unwrap();
        assert_eq!(g.degree(3), 200);
        let expect: Vec<u32> = (0..m).filter(|i| i % 1000 != 0).map(|i| i % 5).collect();
        assert_eq!(g.neighbors(1), &expect[..]);
    }

    #[test]
    fn transpose_reverses_edges_with_their_columns() {
        for m in [40, 300_000] {
            let (src, dst) = scrambled(499, m);
            let w: Vec<f32> = (0..m).map(|i| i as f32).collect();
            let ts: Vec<f64> = (0..m).map(|i| i as f64).collect();
            let list = EdgeList::new(&src, &dst, Some(&w), Some(&ts)).unwrap();
            let g = Graph::from_edge_list(499, &list).unwrap();
            let t = g.transpose(499, 499);
            let triples = |c: &Csr, swap: bool| {
                let mut all: Vec<(u32, u32, u32, u64)> = (0..499)
                    .flat_map(|u| c.csr_view().neighbor_range(u).map(move |e| (u, e)))
                    .map(|(u, e)| {
                        let v = c.edges()[e];
                        let (a, b) = if swap { (v, u) } else { (u, v) };
                        let (w, t) = (c.weights().unwrap()[e], c.timestamps().unwrap()[e]);
                        (a, b, w.to_bits(), t.to_bits())
                    })
                    .collect();
                all.sort_unstable();
                all
            };
            assert_eq!(triples(&g, false), triples(&t, true));
            for v in 0..499 {
                assert!(t.neighbors(v).is_sorted());
            }
        }
    }

    #[test]
    fn edge_list_rejects_bad_columns() {
        let (s, d) = ([0u32, 1], [1u32, 0]);
        assert!(EdgeList::new(&s, &d[..1], None, None).is_err());
        assert!(EdgeList::new(&s, &d, Some(&[1.0]), None).is_err());
        assert!(EdgeList::new(&s, &d, None, Some(&[1.0])).is_err());
        assert!(EdgeList::new(&s, &d, None, Some(&[1.0, f64::NAN])).is_err());
        for bad in [f32::NAN, f32::INFINITY, -1.0] {
            let err = EdgeList::new(&s, &d, Some(&[1.0, bad]), None).unwrap_err();
            assert!(err.to_string().contains("edge 1"), "got: {err}");
            assert!(Graph::from_edges(2, &[(0, 1), (1, 0)], Some(&[1.0, bad])).is_err());
        }
        assert!(EdgeList::new(&s, &d, Some(&[0.0, -0.0]), None).is_ok());
    }
}
