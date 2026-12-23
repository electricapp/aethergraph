//! CUDA row validation kernel — torn-slot detection by stamp.
//!
//! Stages slots in VRAM and runs the `validate_and_compact` kernel directly (no
//! RDMA, no GpuGatherBuffer). Asserts that a row is compacted into the output
//! tensor only when its version is even and its stamp covers exactly the
//! version and payload staged, and that every other row is reported with why.
//!
//! Requires CUDA + `gpudirect` feature so the kernel module compiles.

#![cfg(all(target_os = "linux", feature = "gpudirect"))]

use aether_stream::gpu::kernels::SeqlockValidator;
use aether_stream::gpu::kernels::validate::StagingRegion;
use aether_stream::rdma::layout::{RowState, SlotGeometry};
use cudarc::driver::{CudaContext, CudaSlice, DevicePtrMut};

/// feature_dim chosen small so the test is easy to read. Geometry comes from
/// the same helpers the table uses, so the staging stride matches what the
/// device gather's vector loads assume.
const FEATURE_DIM: usize = 4;
const SLOT_SIZE: usize = aethergraph_core::feature_slot_stride(FEATURE_DIM);
const FEAT: usize = aethergraph_core::FEATURE_SLOT_HEAD_BYTES;
const TAIL: usize = aethergraph_core::feature_slot_tail_offset(FEATURE_DIM);
const BATCH: usize = 4;

fn stamp(version: u64, f: [f32; FEATURE_DIM]) -> u64 {
    let pair = |lo: f32, hi: f32| u64::from(lo.to_bits()) | u64::from(hi.to_bits()) << 32;
    let sum =
        aethergraph_core::feature_payload_sum([pair(f[0], f[1]), pair(f[2], f[3])].into_iter());
    aethergraph_core::feature_stamp(version, sum)
}

fn pack_slot(head: u64, features: [f32; FEATURE_DIM], tail: u64) -> [u8; SLOT_SIZE] {
    let mut out = [0u8; SLOT_SIZE];
    out[0..8].copy_from_slice(&head.to_le_bytes());
    for (i, f) in features.iter().enumerate() {
        out[FEAT + i * 4..FEAT + (i + 1) * 4].copy_from_slice(&f.to_le_bytes());
    }
    out[TAIL..TAIL + 8].copy_from_slice(&tail.to_le_bytes());
    out
}

#[test]
fn kernel_flags_torn_and_compacts_valid() {
    let ctx = CudaContext::new(0).expect("CUDA init — check nvidia-smi + driver");
    let stream = ctx.default_stream();

    let (old, new) = ([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]);
    let slots: Vec<[u8; SLOT_SIZE]> = vec![
        pack_slot(2, old, stamp(2, old)),
        // A write under way.
        pack_slot(3, old, stamp(2, old)),
        // The new version and stamp arrived with one lane still old: every
        // counter in the slot looks settled, only the stamp disagrees.
        pack_slot(4, [5.0, 6.0, 3.0, 8.0], stamp(4, new)),
        // Never written.
        [0; SLOT_SIZE],
    ];
    assert_eq!(slots.len(), BATCH);
    let host = slots.concat();

    // Stage in VRAM. Plain CudaSlice<u8>, no RDMA registration — the kernel
    // only needs the raw device pointer.
    let mut staging: CudaSlice<u8> = stream.alloc_zeros(host.len()).expect("alloc VRAM staging");
    stream.memcpy_htod(&host, &mut staging).expect("H2D memcpy");
    let staging_ptr = {
        let (p, _g) = staging.device_ptr_mut(&stream);
        p
    };

    let geometry = SlotGeometry::new(FEATURE_DIM, SLOT_SIZE).expect("slot geometry");
    // SAFETY: `staging` holds BATCH slots at SLOT_SIZE and outlives every
    // validate below.
    let region =
        unsafe { StagingRegion::new(staging_ptr, BATCH, geometry) }.expect("staging region");
    let mut validator = SeqlockValidator::new(&ctx, &stream, BATCH, &geometry)
        .expect("SeqlockValidator nvrtc compile");

    let mut output: CudaSlice<f32> = stream
        .alloc_zeros(FEATURE_DIM * BATCH)
        .expect("alloc output");
    let rejected = validator
        .validate(&region, BATCH, &mut output)
        .expect("kernel launch");
    assert_eq!(rejected, 3);
    assert_eq!(
        validator.rejected_rows(BATCH).expect("verdict readback"),
        [
            (1, RowState::Contended),
            (2, RowState::Contended),
            (3, RowState::Unwritten)
        ]
    );

    // Rejected rows' output is undefined, so only the valid one is asserted.
    let mut host_out = vec![0.0f32; FEATURE_DIM * BATCH];
    stream
        .memcpy_dtoh(&output, &mut host_out)
        .expect("D2H output readback");
    assert_eq!(
        &host_out[..FEATURE_DIM],
        &[1.0, 2.0, 3.0, 4.0],
        "valid slot not compacted correctly"
    );
}

/// One captured graph must serve batches that differ in size, contents and
/// output buffer, and agree with a direct launch on each.
#[test]
fn a_replayed_graph_serves_every_batch() {
    let ctx = CudaContext::new(0).expect("CUDA init — check nvidia-smi + driver");
    // Capture needs a real stream; the legacy default stream cannot be
    // captured.
    let stream = ctx.new_stream().expect("stream");

    // Row 2 is torn: its stamp belongs to other features.
    let host: Vec<u8> = (0..BATCH)
        .flat_map(|r| {
            let row = [r as f32, 2.0, 3.0, 4.0];
            let stamped = if r == 2 { [9.0; 4] } else { row };
            pack_slot(2, row, stamp(2, stamped))
        })
        .collect();

    let mut staging: CudaSlice<u8> = stream.alloc_zeros(host.len()).expect("alloc VRAM staging");
    stream.memcpy_htod(&host, &mut staging).expect("H2D memcpy");
    let staging_ptr = {
        let (p, _g) = staging.device_ptr_mut(&stream);
        p
    };

    let geometry = SlotGeometry::new(FEATURE_DIM, SLOT_SIZE).expect("slot geometry");
    // SAFETY: `staging` holds BATCH slots at SLOT_SIZE and outlives every
    // validate below.
    let region =
        unsafe { StagingRegion::new(staging_ptr, BATCH, geometry) }.expect("staging region");
    let mut validator = SeqlockValidator::new(&ctx, &stream, BATCH, &geometry)
        .expect("SeqlockValidator nvrtc compile");
    assert!(!validator.has_captured_graph(), "direct launch by default");

    for graph in [false, true] {
        validator.set_use_graph(graph).expect("graph capture");
        assert_eq!(validator.has_captured_graph(), graph);
        for batch in [2, BATCH, 1, 3] {
            let mut out: CudaSlice<f32> = stream.alloc_zeros(batch * FEATURE_DIM).expect("alloc");
            let torn = validator
                .validate(&region, batch, &mut out)
                .expect("validate");
            let torn_rows: &[usize] = if batch > 2 { &[2] } else { &[] };
            assert_eq!(torn, torn_rows.len(), "graph {graph} batch {batch}");
            let rejected = validator.rejected_rows(batch).expect("verdicts");
            assert!(rejected.iter().map(|(r, _)| r).eq(torn_rows));
            let mut got = vec![0f32; batch * FEATURE_DIM];
            stream.memcpy_dtoh(&out, &mut got).expect("D2H");
            for r in (0..batch).filter(|r| !torn_rows.contains(r)) {
                let want = [r as f32, 2.0, 3.0, 4.0];
                assert_eq!(
                    got[r * FEATURE_DIM..][..FEATURE_DIM],
                    want,
                    "graph {graph} row {r}"
                );
            }
        }
    }
}

#[test]
fn the_legacy_stream_cannot_be_captured() {
    let ctx = CudaContext::new(0).expect("CUDA init — check nvidia-smi + driver");
    let geometry = SlotGeometry::new(FEATURE_DIM, SLOT_SIZE).expect("slot geometry");
    let mut validator = SeqlockValidator::new(&ctx, &ctx.default_stream(), BATCH, &geometry)
        .expect("SeqlockValidator nvrtc compile");
    assert!(validator.set_use_graph(true).is_err());
    assert!(!validator.has_captured_graph());
}
