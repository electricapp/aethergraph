#!/usr/bin/env bash
# Check every Tier A CUDA unit with clang++: parse it for the device, then
# run it on the CPU.
#
# NVRTC compiles the kernels from source strings at runtime, so a typo in a
# .cu file is invisible to cargo. The parse runs the same concatenation the
# Rust modules build (common.cuh + the unit) through clang, with
# scripts/cu_host_shim.hpp standing in for the CUDA builtins. It targets
# nvptx64-nvidia-cuda, which is what makes clang accept the PTX register
# constraints (`l`, `r`, `f`); a host target rejects every one. The
# `static_assert`s on structs shared with the host are checked here too.
#
# The run compiles the same units for this machine, a thread per GPU thread,
# and compares each kernel with a sequential version of it
# (crates/aether-stream/tests/kernels/host_exec.cpp).
#
# Neither sees the inline PTX: a bad opcode needs ptxas
# (`ptxas_assembles_every_unit`), and memory ordering needs a GPU.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KERNELS="$REPO_ROOT/crates/aether-stream/src/gpu/kernels"
HOST_EXEC="$REPO_ROOT/crates/aether-stream/tests/kernels/host_exec.cpp"
SHIM="$REPO_ROOT/scripts/cu_host_shim.hpp"

if ! command -v clang++ >/dev/null 2>&1; then
  if [ -n "${CI:-}" ]; then
    echo "error: clang++ not on PATH" >&2
    exit 1
  fi
  echo "skipping: clang++ not on PATH"
  exit 0
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

FAILED=()
for unit in "$KERNELS"/*/*.cu; do
  name="$(basename "$unit")"
  out="$WORK/$name.cpp"
  {
    echo "#include \"$SHIM\""
    cat "$KERNELS/common.cuh"
    echo
    cat "$unit"
  } >"$out"
  if clang++ -std=c++17 -fsyntax-only -nostdinc++ -ffreestanding \
      --target=nvptx64-nvidia-cuda \
      -Wno-unused-function -Wno-pragma-once-outside-header \
      "$out" 2>"$WORK/$name.err"; then
    echo "ok   $name"
  else
    echo "FAIL $name"
    sed 's/^/     /' "$WORK/$name.err"
    FAILED+=("$name")
  fi
done

if [ ${#FAILED[@]} -gt 0 ]; then
  echo
  echo "CUDA syntax check failed: ${FAILED[*]}"
  exit 1
fi
echo "All CUDA units parse."

echo
clang++ -std=c++17 -O1 -pthread -DAETHER_HOST_EXEC \
  -include "$SHIM" -I "$KERNELS" -Wno-pragma-once-outside-header \
  "$HOST_EXEC" -o "$WORK/host_exec"
"$WORK/host_exec"
echo "All CUDA units compute what they should."
