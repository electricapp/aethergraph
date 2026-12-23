//! KERNELS.md Tier A device kernels (NVRTC `include_str!`) plus Tier B GPU
//! helpers (IBGDA post, coherent advise).
//!
//! Layout:
//! - [`validate`] — K5.0 graphs + K5.6 `ld.cs` compaction
//! - [`seqlock`] — K5.3 PTX acquire reader
//! - [`sampler`] — K5.2 warp reservoir
//! - [`decompress`] — K5.5 StreamVByte / Elias-Fano (topology)
//! - [`quant`] — K5.5 block-scaled int8 feature rows (payload)
//! - [`rows`] — indexed row copies between VRAM and the staging tier
//! - [`persistent`] — K5.1 work-ring drain
//! - [`tma`] — K5.4 dense aggregation
//! - [`ibgda`] — K2.1 GPU WQE poster
//! - [`coherent`] — K3.3 placement hints
//! - [`harness`] — skip-friendly CUDA helpers for tests/benches

use cudarc::driver::{CudaContext, CudaModule, LaunchConfig};
use cudarc::nvrtc::{CompileError, CompileOptions, Ptx};
use std::sync::Arc;

pub mod coherent;
pub mod decompress;
pub mod harness;
pub mod ibgda;
pub mod persistent;
pub mod quant;
pub mod rows;
pub mod sampler;
pub mod seqlock;
pub mod tma;
pub mod validate;

pub use coherent::apply_coherent_placement;
pub use decompress::{
    EliasFanoDecoder, EliasFanoDeviceParts, StreamVByteDecoder, StreamVByteDevice,
    cpu_streamvbyte_delta_decode,
};
pub use ibgda::{IbgdaPoster, UarMapping};
pub use persistent::{PersistentWork, PersistentWorkKind, PersistentWorker};
pub use quant::{FeatureDequantizer, QuantizedRowsDevice};
pub use rows::RowCopier;
pub use sampler::{DeviceCsr, SAMPLE_PAD, SampleBatch, SampleRequest, WarpSampler, philox};
pub use seqlock::SeqlockSnapshotReader;
pub use tma::{TensorTileShape, TensorTileStage, TmaAggregator};
pub use validate::SeqlockValidator;

/// Lowest virtual architecture every unit here compiles for; set by
/// `__nanosleep` in `persistent.cu` and `ld.acquire.sys` in
/// `seqlock_reader.cu`. Device-free tests compile against it.
pub const NVRTC_ARCH_FLOOR: &str = "compute_70";

/// Compile a unit for the architecture of the device behind `ctx`.
///
/// `cudarc::nvrtc::compile_ptx` sends no `--gpu-architecture`, so NVRTC
/// targets its own default — a floor below any supported GPU, which rejects
/// newer instructions and caps the rest. Naming the device's `compute_XY` is
/// what makes a runtime compile worth its cost. An NVRTC older than the GPU
/// does not know that name; the unit then compiles at [`NVRTC_ARCH_FLOOR`],
/// whose PTX every later device runs.
pub fn compile_for_device(
    ctx: &Arc<CudaContext>,
    src: &str,
) -> Result<Ptx, Box<dyn std::error::Error>> {
    let (major, minor) = ctx.compute_capability()?;
    Ok(at_device_or_floor(
        &format!("compute_{major}{minor}"),
        |arch| {
            cudarc::nvrtc::compile_ptx_with_opts(
                src,
                CompileOptions {
                    options: vec![format!("--gpu-architecture={arch}")],
                    ..Default::default()
                },
            )
        },
    )?)
}

/// `compile` at `device_arch`, else at [`NVRTC_ARCH_FLOOR`]. When both fail
/// the source is at fault and the device's error is the one returned.
fn at_device_or_floor<T>(
    device_arch: &str,
    compile: impl Fn(&str) -> Result<T, CompileError>,
) -> Result<T, CompileError> {
    compile(device_arch).or_else(|device_err| match compile(NVRTC_ARCH_FLOOR) {
        Ok(unit) => {
            tracing::warn!(
                device_arch,
                floor = NVRTC_ARCH_FLOOR,
                error = %device_err,
                "NVRTC cannot target this device; compiled the kernel for the floor"
            );
            Ok(unit)
        }
        Err(_) => Err(device_err),
    })
}

/// Compile a unit for `ctx`'s device and load it.
fn load_unit(
    ctx: &Arc<CudaContext>,
    src: &str,
) -> Result<Arc<CudaModule>, Box<dyn std::error::Error>> {
    Ok(ctx.load_module(compile_for_device(ctx, src)?)?)
}

/// Lanes in a warp.
const WARP: usize = 32;
/// Threads per block of a one-warp-per-row launch.
const ROW_BLOCK_THREADS: usize = 256;

/// The grid that gives each of `rows` its own warp, capped at `max_blocks`;
/// the kernels grid-stride over whatever the cap leaves.
fn warp_per_row(rows: usize, max_blocks: u32) -> LaunchConfig {
    let blocks = rows.div_ceil(ROW_BLOCK_THREADS / WARP);
    LaunchConfig {
        grid_dim: (
            u32::try_from(blocks)
                .unwrap_or(max_blocks)
                .clamp(1, max_blocks),
            1,
            1,
        ),
        block_dim: (ROW_BLOCK_THREADS as u32, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Every NVRTC translation unit in this module, as `(name, source)`.
///
/// `cargo` never reads a `.cu` file, so `nvrtc_compiles_every_unit` and
/// `ptxas_assembles_every_unit` gate them instead. Both need the toolkit but
/// no device.
#[must_use]
pub fn nvrtc_units() -> &'static [(&'static str, &'static str)] {
    &[
        ("validate", validate::KERNEL_SRC),
        ("seqlock", seqlock::KERNEL_SRC),
        ("sampler", sampler::KERNEL_SRC),
        ("decompress", decompress::KERNEL_SRC),
        ("quant", quant::KERNEL_SRC),
        ("rows", rows::KERNEL_SRC),
        ("persistent", persistent::KERNEL_SRC),
        ("tma", tma::KERNEL_SRC),
        ("ibgda", ibgda::KERNEL_SRC),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use cudarc::nvrtc::result::NvrtcError;
    use cudarc::nvrtc::sys::nvrtcResult;
    use std::cell::RefCell;

    fn rejects(options: &str) -> CompileError {
        CompileError::CompileError {
            nvrtc: NvrtcError(nvrtcResult::NVRTC_ERROR_INVALID_OPTION),
            options: vec![options.to_owned()],
            log: c"unsupported architecture".to_owned(),
        }
    }

    #[test]
    fn an_unknown_device_architecture_compiles_at_the_floor() {
        let tried = RefCell::new(Vec::new());
        let got = at_device_or_floor("compute_100", |arch| {
            tried.borrow_mut().push(arch.to_owned());
            if arch == NVRTC_ARCH_FLOOR {
                Ok(arch.to_owned())
            } else {
                Err(rejects(arch))
            }
        });
        assert_eq!(got.unwrap(), NVRTC_ARCH_FLOOR);
        assert_eq!(tried.into_inner(), ["compute_100", NVRTC_ARCH_FLOOR]);
    }

    #[test]
    fn a_known_device_architecture_is_the_only_one_tried() {
        let got = at_device_or_floor("compute_86", |arch| Ok(arch.to_owned()));
        assert_eq!(got.unwrap(), "compute_86");
    }

    #[test]
    fn a_broken_source_reports_the_device_error() {
        let got = at_device_or_floor::<()>("compute_86", |arch| Err(rejects(arch)));
        let CompileError::CompileError { options, .. } = got.unwrap_err() else {
            panic!("the compile error itself");
        };
        assert_eq!(options, ["compute_86"]);
    }

    #[test]
    fn grids_give_each_row_a_warp_up_to_the_cap() {
        let blocks = |rows, cap| warp_per_row(rows, cap).grid_dim.0;
        assert_eq!(blocks(0, 4096), 1);
        assert_eq!(blocks(8, 4096), 1);
        assert_eq!(blocks(9, 4096), 2);
        assert_eq!(blocks(1 << 20, 4096), 4096);
        assert_eq!(blocks(usize::MAX, 4096), 4096);
    }
}
