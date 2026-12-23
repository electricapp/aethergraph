//! KERNELS.md Tier A integration tests (require `--features gpudirect`).
//!
//! Skip cleanly when no CUDA device is present.

#![cfg(all(target_os = "linux", feature = "gpudirect"))]

mod decompress;
mod persistent;
mod pool;
mod quant;
mod sampler;
mod tma;
mod validate;

use aether_stream::gpu::kernels::harness::cuda_or_skip;
use aether_stream::gpu::kernels::{NVRTC_ARCH_FLOOR, nvrtc_units};
use cudarc::nvrtc::{CompileOptions, Ptx};
use std::process::Command;

#[test]
fn cuda_device_probe() {
    match cuda_or_skip() {
        Some(_) => eprintln!("CUDA device 0 available"),
        None => eprintln!("skipping: no CUDA device"),
    }
}

/// Report a missing toolkit: a skip on a workstation, a failure where CI
/// says it is installed.
fn toolkit_missing(what: &str) {
    assert!(
        std::env::var_os("AETHER_REQUIRE_CUDA_TOOLKIT").is_none(),
        "AETHER_REQUIRE_CUDA_TOOLKIT is set, but there is {what}"
    );
    eprintln!("skipping: {what}");
}

/// Compile one unit at [`NVRTC_ARCH_FLOOR`], or say why NVRTC rejects it;
/// `None` when this box has no NVRTC to compile with.
fn compile_at_floor(name: &str, src: &str) -> Option<Result<Ptx, String>> {
    let opts = CompileOptions {
        options: vec![format!("--gpu-architecture={NVRTC_ARCH_FLOOR}")],
        ..Default::default()
    };
    match cudarc::nvrtc::compile_ptx_with_opts(src, opts) {
        Ok(ptx) => Some(Ok(ptx)),
        Err(e) => {
            let text = e.to_string();
            // No toolkit on this box: skip rather than fail, the same way
            // the device tests do.
            if text.contains("NVRTC_ERROR_BUILTIN_OPERATION_FAILURE")
                || text.contains("library not found")
                || text.contains("cannot open shared object")
            {
                toolkit_missing(&format!("no nvrtc ({text})"));
                return None;
            }
            // The compiler's log arrives debug-escaped.
            let text = text.replace("\\n", "\n");
            Some(Err(format!(
                "nvrtc rejected {name} at {NVRTC_ARCH_FLOOR}: {text}"
            )))
        }
    }
}

/// Whether libnvrtc can be loaded. cudarc panics on first use otherwise.
fn nvrtc_present() -> bool {
    // SAFETY: only looks for the library; no symbol is called.
    let present = unsafe { cudarc::nvrtc::sys::is_culib_present() };
    if !present {
        toolkit_missing("no libnvrtc");
    }
    present
}

/// Compile every `.cu` unit. NVRTC needs no device, so this catches a broken
/// kernel source on any box with the toolkit rather than on the next box
/// with a GPU.
#[test]
fn nvrtc_compiles_every_unit() {
    if !nvrtc_present() {
        return;
    }
    let mut rejected = Vec::new();
    for (name, src) in nvrtc_units() {
        match compile_at_floor(name, src) {
            None => return,
            Some(Ok(_)) => eprintln!("nvrtc ok: {name}"),
            Some(Err(why)) => rejected.push(why),
        }
    }
    assert!(rejected.is_empty(), "{}", rejected.join("\n"));
}

/// Assemble every unit's PTX with `ptxas`.
///
/// NVRTC copies inline `asm` bodies through verbatim and cudarc only asks it
/// for PTX, so a typo'd mnemonic clears both the clang parse and the NVRTC
/// compile and surfaces as `CUDA_ERROR_INVALID_PTX` at driver JIT. `ptxas` is
/// that assembler, and needs no device.
#[test]
fn ptxas_assembles_every_unit() {
    let arch = NVRTC_ARCH_FLOOR.replace("compute_", "sm_");
    if Command::new("ptxas").arg("--version").output().is_err() {
        toolkit_missing("no ptxas on PATH");
        return;
    }
    if !nvrtc_present() {
        return;
    }
    let dir = std::env::temp_dir().join("aethergraph-ptxas");
    std::fs::create_dir_all(&dir).expect("ptxas scratch dir");
    let mut rejected = Vec::new();
    for (name, src) in nvrtc_units() {
        let ptx = match compile_at_floor(name, src) {
            None => return,
            Some(Ok(ptx)) => ptx,
            Some(Err(why)) => {
                rejected.push(why);
                continue;
            }
        };
        let path = dir.join(format!("{name}.ptx"));
        std::fs::write(&path, ptx.to_src()).expect("write ptx");
        let out = Command::new("ptxas")
            .arg(format!("--gpu-name={arch}"))
            .arg("--output-file")
            .arg(dir.join(format!("{name}.cubin")))
            .arg(&path)
            .output()
            .expect("run ptxas");
        if out.status.success() {
            eprintln!("ptxas ok: {name}");
        } else {
            rejected.push(format!(
                "ptxas rejected {name} at {arch}:\n{}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
    }
    assert!(rejected.is_empty(), "{}", rejected.join("\n"));
}
