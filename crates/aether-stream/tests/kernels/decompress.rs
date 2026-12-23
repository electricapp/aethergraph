use aether_stream::gpu::kernels::harness::cuda_or_skip;
use aether_stream::gpu::kernels::{
    EliasFanoDecoder, EliasFanoDeviceParts, StreamVByteDecoder, StreamVByteDevice,
};
use aethergraph_core::{EliasFano, StreamVByte};

/// Mixes 1- to 4-byte deltas and wraps, as `encode_deltas` allows.
fn streamvbyte_matches_cpu(len: usize) {
    let Some((ctx, stream)) = cuda_or_skip() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let values: Vec<u32> = (0..len as u32)
        .scan(5u32, |acc, i| {
            *acc = acc.wrapping_add(1 << (i % 32));
            Some(*acc)
        })
        .collect();
    let svb = StreamVByte::encode_deltas(&values);
    let expect = svb.decode();

    let src = StreamVByteDevice::upload(&stream, &svb).unwrap();
    let mut dec = StreamVByteDecoder::new(&ctx, &stream, values.len()).unwrap();
    dec.decode(&src).unwrap();
    stream.synchronize().unwrap();
    let mut got = vec![0u32; values.len()];
    stream
        .memcpy_dtoh(&dec.output().slice(0..values.len()), &mut got)
        .unwrap();
    assert_eq!(got, expect, "len {len}");
}

/// Around a 32-delta wave, around a 4096-delta block, and past the number of
/// blocks one scan wave takes.
#[test]
fn streamvbyte_device_matches_cpu() {
    for len in [1, 2, 33, 100, 4096, 4097, 4098, 8193, 200_000] {
        streamvbyte_matches_cpu(len);
    }
}

fn elias_fano_matches_cpu(values: &[u64]) {
    let Some((ctx, stream)) = cuda_or_skip() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let ef = EliasFano::encode(values);
    let expect = ef.to_vec();
    let parts = EliasFanoDeviceParts::upload(&stream, &ef).unwrap();
    let mut dec = EliasFanoDecoder::new(&ctx, &stream, values.len()).unwrap();
    dec.decode_all(&parts).unwrap();
    stream.synchronize().unwrap();
    let mut got = vec![0u64; values.len()];
    stream
        .memcpy_dtoh(&dec.output().slice(0..values.len()), &mut got)
        .unwrap();
    assert_eq!(got, expect);
}

#[test]
fn elias_fano_device_matches_to_vec() {
    elias_fano_matches_cpu(&[0, 1, 1, 4, 7, 10, 25]);
    // CSR-offset shaped, with far more high words than one block of threads.
    let offsets: Vec<u64> = (0..200_000u64).map(|i| i * 37 + i % 5).collect();
    elias_fano_matches_cpu(&offsets);
    // Mostly empty high words between far-apart values.
    let sparse: Vec<u64> = (0..300u64).map(|i| i * i * i * 1_000_003).collect();
    elias_fano_matches_cpu(&sparse);
}
