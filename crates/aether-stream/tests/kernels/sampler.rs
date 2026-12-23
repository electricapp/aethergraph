use aether_stream::gpu::kernels::harness::cuda_or_skip;
use aether_stream::gpu::kernels::{DeviceCsr, SAMPLE_PAD, SampleBatch, SampleRequest, WarpSampler};
use aethergraph_core::reservoir_sample;

#[test]
fn sampler_matches_cpu_reservoir_oracle() {
    let Some((ctx, stream)) = cuda_or_skip() else {
        eprintln!("skipping: no CUDA device");
        return;
    };

    // One node with degree 10; fanout 4 → Algorithm R.
    let offsets: Vec<u64> = vec![0, 10];
    let neighbors: Vec<u32> = (100..110).collect();
    let fanout = 4usize;
    let req = SampleRequest { seed: 7, layer: 1 };

    let expect = reservoir_sample(&neighbors, fanout, req.seed, req.layer, 0);

    let csr = DeviceCsr::upload(&stream, &offsets, &neighbors).unwrap();
    let mut d_seeds = stream.alloc_zeros::<u64>(1).unwrap();
    stream.memcpy_htod(&[0u64], &mut d_seeds).unwrap();
    let mut out = SampleBatch::new(&stream, 1, fanout).unwrap();

    let sampler = WarpSampler::new(&ctx, &stream).expect("nvrtc");
    sampler.sample(&csr, &d_seeds, &mut out, req).unwrap();
    stream.synchronize().unwrap();
    let mut got = vec![0u32; fanout];
    stream.memcpy_dtoh(&out.neighbors(), &mut got).unwrap();
    assert_eq!(
        got, expect,
        "GPU reservoir must match CPU Philox Algorithm R"
    );
    let mut count = [0u32];
    stream.memcpy_dtoh(&out.counts(), &mut count).unwrap();
    assert_eq!(count, [fanout as u32]);
}

/// Short rows report how much they hold and pad the rest, so neither a
/// low-degree seed, an isolated one, nor one outside the graph reads as
/// edges to node 0.
#[test]
fn sampler_counts_and_pads_short_rows() {
    let Some((ctx, stream)) = cuda_or_skip() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    // Node 0: degree 2. Node 1: degree 0. Node 2: degree 6.
    let offsets: Vec<u64> = vec![0, 2, 2, 8];
    let neighbors: Vec<u32> = vec![5, 6, 10, 11, 12, 13, 14, 15];
    let fanout = 4usize;
    let seeds: Vec<u64> = vec![0, 1, 2, 99];

    let csr = DeviceCsr::upload(&stream, &offsets, &neighbors).unwrap();
    let mut d_seeds = stream.alloc_zeros::<u64>(seeds.len()).unwrap();
    stream.memcpy_htod(&seeds, &mut d_seeds).unwrap();
    let mut out = SampleBatch::new(&stream, seeds.len(), fanout).unwrap();
    let sampler = WarpSampler::new(&ctx, &stream).expect("nvrtc");
    sampler
        .sample(
            &csr,
            &d_seeds,
            &mut out,
            SampleRequest { seed: 3, layer: 0 },
        )
        .unwrap();
    stream.synchronize().unwrap();

    let mut counts = vec![0u32; seeds.len()];
    stream.memcpy_dtoh(&out.counts(), &mut counts).unwrap();
    assert_eq!(counts, vec![2, 0, 4, 0]);
    let mut got = vec![0u32; seeds.len() * fanout];
    stream.memcpy_dtoh(&out.neighbors(), &mut got).unwrap();
    assert_eq!(&got[0..4], &[5, 6, SAMPLE_PAD, SAMPLE_PAD]);
    assert_eq!(&got[4..8], &[SAMPLE_PAD; 4]);
    assert!(got[8..12].iter().all(|n| (10..16).contains(n)));
    assert_eq!(&got[12..16], &[SAMPLE_PAD; 4]);
}

/// Every degree from isolated to hub, at every fanout Algorithm R serves,
/// against the CPU oracle.
#[test]
fn sampler_matches_the_oracle_across_degrees() {
    let Some((ctx, stream)) = cuda_or_skip() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let degrees = [0usize, 1, 5, 31, 32, 33, 64, 127, 128, 129, 1000, 100_000];
    let mut offsets = vec![0u64];
    let mut neighbors = Vec::new();
    for (node, &degree) in degrees.iter().enumerate() {
        neighbors.extend((0..degree as u32).map(|i| i * 13 + node as u32));
        offsets.push(neighbors.len() as u64);
    }
    let csr = DeviceCsr::upload(&stream, &offsets, &neighbors).unwrap();
    let seeds: Vec<u64> = (0..degrees.len() as u64).collect();
    let mut d_seeds = stream.alloc_zeros::<u64>(seeds.len()).unwrap();
    stream.memcpy_htod(&seeds, &mut d_seeds).unwrap();
    let sampler = WarpSampler::new(&ctx, &stream).expect("nvrtc");
    for fanout in [1usize, 2, 10, 15, 31, 32] {
        let req = SampleRequest { seed: 99, layer: 2 };
        let mut out = SampleBatch::new(&stream, seeds.len(), fanout).unwrap();
        sampler.sample(&csr, &d_seeds, &mut out, req).unwrap();
        stream.synchronize().unwrap();
        let mut got = vec![0u32; seeds.len() * fanout];
        stream.memcpy_dtoh(&out.neighbors(), &mut got).unwrap();
        for (node, row) in got.chunks_exact(fanout).enumerate() {
            let list = &neighbors[offsets[node] as usize..offsets[node + 1] as usize];
            let mut expect = reservoir_sample(list, fanout, req.seed, req.layer, node as u64);
            expect.resize(fanout, SAMPLE_PAD);
            assert_eq!(row, expect, "fanout {fanout} degree {}", degrees[node]);
        }
    }
}

/// A reused batch shows only the rows its last sample wrote.
#[test]
fn a_reused_batch_exposes_only_its_last_sample() {
    let Some((ctx, stream)) = cuda_or_skip() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let csr = DeviceCsr::upload(&stream, &[0, 2, 4], &[1, 2, 3, 4]).unwrap();
    let sampler = WarpSampler::new(&ctx, &stream).expect("nvrtc");
    let mut out = SampleBatch::new(&stream, 8, 2).unwrap();
    assert_eq!((out.rows(), out.capacity()), (0, 8));
    for seeds in [vec![0u64, 1, 0, 1], vec![1]] {
        let mut d_seeds = stream.alloc_zeros::<u64>(seeds.len()).unwrap();
        stream.memcpy_htod(&seeds, &mut d_seeds).unwrap();
        let req = SampleRequest { seed: 1, layer: 0 };
        sampler.sample(&csr, &d_seeds, &mut out, req).unwrap();
        assert_eq!(out.rows(), seeds.len());
        let mut counts = vec![0u32; seeds.len()];
        stream.memcpy_dtoh(&out.counts(), &mut counts).unwrap();
        assert_eq!(counts, vec![2; seeds.len()]);
    }
}

#[test]
fn device_csr_rejects_malformed_offsets() {
    let Some((_ctx, stream)) = cuda_or_skip() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let neighbors = [1u32, 2, 3];
    assert!(DeviceCsr::upload(&stream, &[], &neighbors).is_err());
    assert!(DeviceCsr::upload(&stream, &[1, 3], &neighbors).is_err());
    assert!(DeviceCsr::upload(&stream, &[0, 2, 1, 3], &neighbors).is_err());
    assert!(DeviceCsr::upload(&stream, &[0, 4], &neighbors).is_err());
    assert!(DeviceCsr::upload(&stream, &[0, 1, 3], &neighbors).is_ok());
}
