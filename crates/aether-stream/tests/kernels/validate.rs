use aether_stream::gpu::kernels::SeqlockValidator;
use aether_stream::gpu::kernels::harness::cuda_or_skip;
use aether_stream::gpu::kernels::validate::StagingRegion;
use aether_stream::rdma::layout::{RowState, SlotGeometry};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtrMut};
use std::sync::Arc;

const FEAT: usize = aethergraph_core::FEATURE_SLOT_HEAD_BYTES;

/// One slot as the table's writer leaves it, at the production stride, so
/// staging matches what the gather's vector loads assume.
fn pack_slot(version: u64, features: &[f32]) -> Vec<u8> {
    let dim = features.len();
    let mut out = vec![0u8; aethergraph_core::feature_slot_stride(dim)];
    out[0..8].copy_from_slice(&version.to_le_bytes());
    for (i, f) in features.iter().enumerate() {
        out[FEAT + i * 4..FEAT + (i + 1) * 4].copy_from_slice(&f.to_le_bytes());
    }
    let sum = aethergraph_core::feature_payload_sum(features.chunks(2).map(|p| {
        u64::from(p[0].to_bits()) | p.get(1).map_or(0, |hi| u64::from(hi.to_bits()) << 32)
    }));
    let tail_at = aethergraph_core::feature_slot_tail_offset(dim);
    let stamp = aethergraph_core::feature_stamp(version, sum);
    out[tail_at..tail_at + 8].copy_from_slice(&stamp.to_le_bytes());
    out
}

fn row(seed: usize, dim: usize) -> Vec<f32> {
    (0..dim).map(|i| (seed * dim + i) as f32 * 0.5).collect()
}

/// Stage `slots` back to back, returning their base address. The returned
/// slice keeps the allocation alive.
fn stage(stream: &Arc<CudaStream>, slots: &[Vec<u8>]) -> (CudaSlice<u8>, u64) {
    let host = slots.concat();
    let mut dev = stream.alloc_zeros::<u8>(host.len()).expect("alloc");
    stream.memcpy_htod(&host, &mut dev).expect("H2D");
    let base = {
        let (p, _) = dev.device_ptr_mut(stream);
        p
    };
    (dev, base)
}

/// Round-trip clean rows of `dim` features and check every value. Callers
/// pick `dim` to hit each of the gather's three shapes: whole in-flight
/// groups, a vector remainder, and the scalar-only path.
fn compacts_exactly(dim: usize) {
    let Some((ctx, stream)) = cuda_or_skip() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    const ROWS: usize = 6;
    let want: Vec<Vec<f32>> = (0..ROWS).map(|r| row(r, dim)).collect();
    let slots: Vec<Vec<u8>> = want.iter().map(|f| pack_slot(2, f)).collect();
    let stride = aethergraph_core::feature_slot_stride(dim);

    let (_dev, base) = stage(&stream, &slots);
    let geometry = SlotGeometry::new(dim, stride).unwrap();
    let mut v = SeqlockValidator::new(&ctx, &stream, ROWS, &geometry).expect("nvrtc");
    // SAFETY: `_dev` holds ROWS slots at `stride`.
    let staging = unsafe { StagingRegion::new(base, ROWS, geometry) }.unwrap();
    let mut out = stream.alloc_zeros::<f32>(ROWS * dim).unwrap();
    assert_eq!(
        v.validate(&staging, ROWS, &mut out).unwrap(),
        0,
        "dim {dim}"
    );

    let mut got = vec![0f32; ROWS * dim];
    stream.memcpy_dtoh(&out, &mut got).unwrap();
    for r in 0..ROWS {
        assert_eq!(
            &got[r * dim..(r + 1) * dim],
            &want[r][..],
            "dim {dim} row {r}"
        );
    }
}

#[test]
fn compacts_whole_in_flight_groups() {
    // 384 = 3 rounds of 128, exactly one AETHER_GATHER_IN_FLIGHT group.
    compacts_exactly(384);
}

#[test]
fn compacts_vector_body_plus_remainder() {
    // 200 = one 128-element round then a 72-element scalar tail; 4 | 200 so
    // the destination row is still 16-byte aligned.
    compacts_exactly(200);
}

#[test]
fn compacts_scalar_only_row() {
    // 130 % 4 != 0, so output rows are not 16-aligned and the whole row
    // takes the scalar path.
    compacts_exactly(130);
}

#[test]
fn compacts_row_shorter_than_one_round() {
    compacts_exactly(4);
}

#[test]
fn compacts_odd_rows() {
    // The last lane pairs with zero, not with the padding behind it.
    compacts_exactly(1);
    compacts_exactly(131);
}

#[test]
fn flags_a_stale_lane_in_the_vector_body() {
    let Some((ctx, stream)) = cuda_or_skip() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    const DIM: usize = 384;
    const ROWS: usize = 5;
    let stride = aethergraph_core::feature_slot_stride(DIM);

    let mut slots: Vec<Vec<u8>> = (0..ROWS).map(|r| pack_slot(2, &row(r, DIM))).collect();
    // Row 1's last lane is from another write, caught by the final in-flight
    // group; row 2's first, caught by the opening one; row 3 was never written.
    slots[1][FEAT + (DIM - 1) * 4..FEAT + DIM * 4].copy_from_slice(&(-1f32).to_le_bytes());
    slots[2][FEAT..FEAT + 4].copy_from_slice(&(-1f32).to_le_bytes());
    slots[3].fill(0);

    let (_dev, base) = stage(&stream, &slots);
    let geometry = SlotGeometry::new(DIM, stride).unwrap();
    let mut v = SeqlockValidator::new(&ctx, &stream, ROWS, &geometry).expect("nvrtc");
    // SAFETY: `_dev` holds ROWS slots at `stride`.
    let staging = unsafe { StagingRegion::new(base, ROWS, geometry) }.unwrap();
    let mut out = stream.alloc_zeros::<f32>(ROWS * DIM).unwrap();
    assert_eq!(v.validate(&staging, ROWS, &mut out).unwrap(), 3);
    assert_eq!(
        v.rejected_rows(ROWS).unwrap(),
        [
            (1, RowState::Contended),
            (2, RowState::Contended),
            (3, RowState::Unwritten)
        ]
    );
}

#[test]
fn rejects_staging_that_breaks_the_vector_alignment_contract() {
    let Some((ctx, stream)) = cuda_or_skip() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    const DIM: usize = 128;
    let (_dev, base) = stage(&stream, &[pack_slot(2, &row(0, DIM))]);
    // A compact slot size is 8-aligned but not 16-aligned, so slot n's
    // payload would land off a vector boundary: no geometry admits it.
    let compact = aethergraph_core::feature_slot_size(DIM);
    assert_eq!(compact % 16, 8, "the case this contract exists for");
    assert!(SlotGeometry::new(DIM, compact).is_err());

    let geometry = SlotGeometry::packed(DIM).unwrap();
    // SAFETY: construction is refused before the pointer is ever used.
    assert!(unsafe { StagingRegion::new(base + 8, 1, geometry) }.is_err());

    // Staging laid out for another dim, or shorter than the batch, is
    // refused at the launch site rather than read out of bounds.
    let mut v = SeqlockValidator::new(&ctx, &stream, 4, &geometry).expect("nvrtc");
    let other = SlotGeometry::packed(DIM + 4).unwrap();
    // SAFETY: `_dev` holds one slot; neither staging is launched.
    let wrong_dim = unsafe { StagingRegion::new(base, 1, other) }.unwrap();
    let mut out = stream.alloc_zeros::<f32>(4 * DIM).unwrap();
    assert!(v.validate(&wrong_dim, 1, &mut out).is_err());
    // SAFETY: as above.
    let one_row = unsafe { StagingRegion::new(base, 1, geometry) }.unwrap();
    assert!(v.validate(&one_row, 2, &mut out).is_err());
    // An output too short for the batch is refused too.
    let mut short = stream.alloc_zeros::<f32>(DIM - 1).unwrap();
    assert!(v.validate(&one_row, 1, &mut short).is_err());
}
