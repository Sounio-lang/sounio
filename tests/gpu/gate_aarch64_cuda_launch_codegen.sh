#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

export SOUNIO_STDLIB_PATH="$ROOT_DIR/stdlib"
ulimit -s unlimited 2>/dev/null || ulimit -s 1048576 2>/dev/null || true

COMPILER="${MADAROS_RAW_BIN:-${SOUNIO_MADAROS_BIN:-${SOUC_BIN:-}}}"
if [ -z "$COMPILER" ]; then
  if [ -x "$ROOT_DIR/artifacts/self-hosted/madaros" ]; then
    COMPILER="$ROOT_DIR/artifacts/self-hosted/madaros"
  elif [ -x "$ROOT_DIR/bin/madaros" ]; then
    COMPILER="$ROOT_DIR/bin/madaros"
  elif [ -x "$ROOT_DIR/bin/souc" ]; then
    COMPILER="$ROOT_DIR/bin/souc"
  else
    echo "FAIL: no compiler binary found" >&2
    exit 1
  fi
fi

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

echo "[gate_aarch64_cuda_launch] compiler=$COMPILER"

# 1. Pure static AArch64 ELF must remain static (no PT_INTERP / PT_DYNAMIC)
STATIC_OUT="$WORK_DIR/hello.arm64"
"$COMPILER" compile "$ROOT_DIR/examples/aarch64_blackwell/hello_strings_and_ints.sio" \
  --target aarch64-unknown-linux-gnu -o "$STATIC_OUT"
readelf -h "$STATIC_OUT" | grep -q "AArch64"
if readelf -l "$STATIC_OUT" | grep -q "INTERP"; then
  echo "FAIL: pure CPU AArch64 binary unexpectedly has PT_INTERP" >&2
  exit 1
fi
echo "[gate_aarch64_cuda_launch] static_arm64=OK"

# 2. Phase 4 GPU test compiled to aarch64-unknown-linux-gnu
GPU_A64="$WORK_DIR/kretikos_ssm_pure_sounio_train.arm64"
"$COMPILER" compile "$ROOT_DIR/tests/gpu/kretikos_ssm_pure_sounio_train.sio" \
  --target aarch64-unknown-linux-gnu -o "$GPU_A64"

readelf -h "$GPU_A64" | grep -q "AArch64"
readelf -l "$GPU_A64" | grep -q "/lib/ld-linux-aarch64.so.1"
DYN_OUT="$(readelf -d "$GPU_A64")"
for need in "libdl.so.2" "libc.so.6" "HASH" "STRTAB" "SYMTAB" "RELA"; do
  echo "$DYN_OUT" | grep -q "$need" || { echo "FAIL: missing DT entry $need" >&2; exit 1; }
done
RELA_OUT="$(readelf -r "$GPU_A64")"
for sym in "dlopen" "dlsym" "getenv"; do
  echo "$RELA_OUT" | grep -q "R_AARCH64_GLOB_DA.*$sym" || {
    echo "FAIL: missing R_AARCH64_GLOB_DAT for $sym" >&2
    exit 1
  }
done

STRS="$(strings "$GPU_A64")"
for marker in \
  libdl.so.2 \
  libcuda.so.1 \
  SOUNIO_GPU_FORCE_CPU \
  cuInit \
  cuDeviceGet \
  cuCtxCreate_v2 \
  cuModuleLoadData \
  cuModuleGetFunction \
  cuMemAlloc_v2 \
  cuMemcpyHtoD_v2 \
  cuMemcpyDtoH_v2 \
  cuLaunchKernel \
  cuCtxSynchronize \
  cuMemFree_v2; do
  echo "$STRS" | grep -q "$marker" || {
    echo "FAIL: missing CUDA Driver launch symbol/marker $marker" >&2
    exit 1
  }
done
echo "[gate_aarch64_cuda_launch] gpu_phase4_arm64_elf=OK"

# 3. Quad-Arch Chiral-PIREUS-TTT GB10 binary compiled to aarch64-unknown-linux-gnu
QUAD_A64="$WORK_DIR/chiral_pireus_ttt_quadarch_gb10.arm64"
"$COMPILER" compile "$ROOT_DIR/examples/aarch64_blackwell/chiral_pireus_ttt_quadarch_gb10.sio" \
  --target aarch64-unknown-linux-gnu -o "$QUAD_A64"
readelf -h "$QUAD_A64" | grep -q "AArch64"
readelf -l "$QUAD_A64" | grep -q "/lib/ld-linux-aarch64.so.1"
readelf -r "$QUAD_A64" | grep -q "R_AARCH64_GLOB_DA"
echo "[gate_aarch64_cuda_launch] quadarch_gb10_arm64_elf=OK"

# 4. Host x86-64 compile + CPU-fallback parity verification (digests 373ef72f38d2463f & 3a2aba8094f876f5)
PTX_FILE="/home/devsounio/projects/sounio/evals/2026-12-10-pireus-round5-ttt/chiral_pireus_ttt_d_sm89.ptx"
if [ ! -f "$PTX_FILE" ] && [ -f "$ROOT_DIR/chiral_pireus_ttt_d_sm89.ptx" ]; then
  PTX_FILE="$ROOT_DIR/chiral_pireus_ttt_d_sm89.ptx"
fi
if [ -f "$PTX_FILE" ]; then
  QUAD_X86="$WORK_DIR/chiral_pireus_ttt_quadarch_gb10.x86_64"
  "$COMPILER" compile "$ROOT_DIR/examples/aarch64_blackwell/chiral_pireus_ttt_quadarch_gb10.sio" \
    -o "$QUAD_X86"
  chmod +x "$QUAD_X86"
  X86_LOG="$WORK_DIR/x86_cpu_fallback.log"
  SOUNIO_GPU_FORCE_CPU=1 "$QUAD_X86" "$PTX_FILE" --allow-cpu | tee "$X86_LOG"
  grep -q "QUADARCH_WORKLOAD_A steps=1000000 fwd_words=16000000 fwd_hash=373ef72f38d2463f max_leak=0 seed_diff=0" "$X86_LOG"
  grep -q "QUADARCH_WORKLOAD_B_CPU chains=250 ood_steps=250 post_words=4000 post_hash=3a2aba8094f876f5 base_forget=0 rollback_diff=0" "$X86_LOG"
  grep -q "QUADARCH_GPU_FALLBACK_CPU=1" "$X86_LOG"
  echo "[gate_aarch64_cuda_launch] x86_cpu_fallback_parity=OK"
fi

echo "GATE_AARCH64_CUDA_LAUNCH_CODEGEN_PASS"
