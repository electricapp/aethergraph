use aether_stream::gpu::kernels::harness::cuda_or_skip;
use aether_stream::gpu::kernels::rows::{RowCopier, RowPairs};
use aether_stream::gpu::{FeaturePool, PoolReader, PoolRows};
use cudarc::driver::{CudaStream, DevicePtr, DevicePtrMut, DeviceSlice, sys};
use std::sync::Arc;

fn copies_rows_to_their_positions(dim: usize) {
    let Some((ctx, stream)) = cuda_or_skip() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let host: Vec<f32> = (0..6 * dim).map(|i| i as f32).collect();
    let mut src = stream.alloc_zeros::<f32>(host.len()).unwrap();
    stream.memcpy_htod(&host, &mut src).unwrap();
    let mut dst = stream.alloc_zeros::<f32>(host.len()).unwrap();
    let mut pairs = RowPairs::default();
    for (from, to) in [(5, 0), (0, 3), (2, 4)] {
        pairs.push(from, to);
    }
    let copier = RowCopier::new(&ctx, &stream, dim * 4).unwrap();
    {
        let (from, _read) = src.device_ptr(&stream);
        let (to, _written) = dst.device_ptr_mut(&stream);
        // SAFETY: both hold six rows of `dim` on this stream; destination
        // rows are distinct.
        unsafe { copier.copy(from, to, &pairs) }.unwrap();
    }
    let mut got = vec![0f32; host.len()];
    stream.memcpy_dtoh(&dst, &mut got).unwrap();
    let mut want = vec![0f32; host.len()];
    for (from, to) in pairs.iter() {
        let (from, to) = (from as usize * dim, to as usize * dim);
        want[to..to + dim].copy_from_slice(&host[from..from + dim]);
    }
    assert_eq!(got, want, "dim {dim}");
}

#[test]
fn row_copy_moves_whole_rows() {
    // Vector rows, short and past one round; and rows it must copy by word.
    for dim in [4, 100, 384, 3, 130] {
        copies_rows_to_their_positions(dim);
    }
}

const DIM: usize = 8;

/// Stand-in for the remote table: node `n` at `version` is all `n + version`.
fn write_rows(stream: &Arc<CudaStream>, nodes: &[u32], version: f32, out: &mut PoolRows<'_>) {
    let host: Vec<f32> = nodes
        .iter()
        .flat_map(|&n| [n as f32 + version; DIM])
        .collect();
    assert_eq!(out.len(), host.len());
    stream.memcpy_htod(&host, out).unwrap();
}

/// Read `rows` rows at `ptr` back to the host.
fn read_rows(stream: &Arc<CudaStream>, ptr: sys::CUdeviceptr, rows: usize) -> Vec<f32> {
    let mut host = vec![0f32; rows * DIM];
    // SAFETY: `ptr` holds `rows` rows; the synchronize ends the copy.
    let res = unsafe {
        sys::cuMemcpyDtoHAsync_v2(
            host.as_mut_ptr().cast(),
            ptr,
            size_of_val(host.as_slice()),
            stream.cu_stream(),
        )
    };
    res.result().unwrap();
    stream.synchronize().unwrap();
    host
}

#[test]
fn staged_rows_are_fetched_once_and_land_in_batch_order() {
    let Some((ctx, _)) = cuda_or_skip() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let stream = ctx.new_stream().unwrap();
    let mut pool = FeaturePool::reserve(&ctx, ctx.cu_device(), 8, DIM * 4).unwrap();
    pool.with_staging(100, &stream).unwrap();

    // (batch, version of the remote rows, what must be fetched)
    let steps: [(&[u32], f32, &[u32]); 4] = [
        (&[7, 250, 99], 0.0, &[7, 250, 99]),
        // 7 and 99 are held; 250 is past the tier; 3 is repeated.
        (&[3, 99, 250, 7, 3], 0.25, &[3, 250, 3]),
        // All held: nothing is fetched.
        (&[99, 3, 7], 0.5, &[]),
        (&[], 0.5, &[]),
    ];
    let first_seen = |node: u32, now: f32| match node {
        7 | 99 => 0.0,
        3 => 0.25,
        _ => now,
    };
    for (i, (batch, version, fetched)) in steps.into_iter().enumerate() {
        let mut asked = Vec::new();
        let generation = pool
            .gather(batch, &stream, |nodes, out| {
                asked = nodes.to_vec();
                write_rows(&stream, nodes, version, out);
                Ok(())
            })
            .unwrap();
        assert_eq!(generation, i as u64 + 1);
        assert_eq!(asked, fetched, "step {i}");
        let want: Vec<f32> = batch
            .iter()
            .flat_map(|&n| [n as f32 + first_seen(n, version); DIM])
            .collect();
        assert_eq!(
            read_rows(&stream, pool.rows_ptr(), batch.len()),
            want,
            "step {i}"
        );
    }

    // A failed fetch admits nothing, and an invalidated tier holds nothing.
    let failed = pool.gather(&[50], &stream, |_, _| Err("unreachable".into()));
    assert!(failed.is_err());
    pool.staging_mut().unwrap().invalidate();
    let mut asked = Vec::new();
    pool.gather(&[50, 7], &stream, |nodes, out| {
        asked = nodes.to_vec();
        write_rows(&stream, nodes, 1.0, out);
        Ok(())
    })
    .unwrap();
    assert_eq!(asked, [50, 7]);
}

#[test]
fn a_peer_rejects_a_batch_the_owner_was_replacing() {
    let Some((ctx, _)) = cuda_or_skip() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let stream = ctx.new_stream().unwrap();
    let peer_stream = ctx.new_stream().unwrap();
    let mut pool = FeaturePool::reserve(&ctx, ctx.cu_device(), 8, DIM * 4).unwrap();
    pool.ensure_rows(8).unwrap();
    let (fd, size) = pool.export_fd(&stream).unwrap();
    // SAFETY: straight from `export_fd` on a pool of these rows.
    let reader = unsafe { PoolReader::import(&peer_stream, fd, size, DIM * 4) }.unwrap();
    assert!(reader.rows() >= 8);
    let read = |ptr| Ok(read_rows(&peer_stream, ptr, 2));
    assert!(reader.read_batch(read).unwrap().is_none(), "nothing yet");

    let mut write = |version: f32| {
        pool.gather(&[1, 2], &stream, |nodes, out| {
            // Mid-write, the previous batch is gone and this one is not
            // there. Stamps are stream-ordered; wait for this one.
            stream.synchronize().unwrap();
            assert!(reader.read_batch(read).unwrap().is_none());
            write_rows(&stream, nodes, version, out);
            Ok(())
        })
        .unwrap()
    };
    assert_eq!(write(0.0), 1);
    stream.synchronize().unwrap();
    let (generation, rows) = reader.read_batch(read).unwrap().expect("a whole batch");
    assert_eq!(generation, 1);
    assert_eq!(rows, [[1f32; DIM], [2f32; DIM]].concat());
    // Replaced between the reader's two looks at the stamp.
    let overtaken = reader.read_batch(|ptr| {
        let rows = read(ptr);
        write(0.5);
        rows
    });
    assert!(overtaken.unwrap().is_none());
}
