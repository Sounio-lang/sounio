#!/usr/bin/env bash
# adr037_r3_dual_ptx_gate.sh — ADR-037 Station R3 Single-Source Dual PTX & IEEE-754 .rn.f64 gate.
#
# Verifies with zero Python PTX synthesis:
#   1. A single `kernel reversible fn` (`sol_forensic_kernel`) lowers in Madaros to BOTH
#      `.visible .entry sol_forensic_kernel(` (forward) AND
#      `.visible .entry __rev_inv_sol_forensic_kernel(` (synthesized inverse) for sm_89 and sm_121.
#   2. Emitted PTX preserves strict non-FMA IEEE-754 round-to-nearest-even (`.rn.f64`,
#      `cvt.rni.s64.f64`, `fma.` count == 0).
#   3. Native ELF embeds both `.visible .entry` symbols in `.rodata` and emits both
#      `launch: sol_forensic_kernel device ...` and `launch: __rev_inv$sol_forensic_kernel device ...`.
#   4. CPU fallback oracle (`SOUNIO_GPU_FORCE_CPU=1`) passes all checks:
#      batch_1024x4000_parity_diffs=0, batch_rt_diffs=0, sol_replay_words=96/96,
#      unscaled_hits=2/24, scaled_hits=1/24 unique_tid=8, ADR037_R3_SILICON_DUAL_PTX PASS.
#   5. --require-device verifies all completed CUDA calls via a forwarding driver.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

. "$ROOT_DIR/scripts/lib/gate_assert.sh"
gate_name "adr037_r3_dual_ptx_gate"

REQUIRE_PASS=0
REQUIRE_DEVICE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --require-device) REQUIRE_DEVICE=1; REQUIRE_PASS=1; shift ;;
    --require-pass) REQUIRE_PASS=1; shift ;;
    *) gate_fail "unknown argument: $1" ;;
  esac
done

export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"
MADAROS_STACK_KB="${MADAROS_STACK_KB:-4194304}"
if [[ "$MADAROS_STACK_KB" == "0" ]]; then
  ulimit -s unlimited 2>/dev/null || true
else
  ulimit -s "$MADAROS_STACK_KB" 2>/dev/null || true
fi

SOUC_CLI=""
for cand in "$ROOT_DIR/bin/souc" "$ROOT_DIR/bin/madaros"; do
  if [[ -n "$cand" && -x "$cand" ]]; then
    SOUC_CLI="$cand"
    break
  fi
done

RAW_BIN=""
for cand in "${MADAROS_RAW_BIN:-}" "${SOUNIO_MADAROS_BIN:-}"; do
  if [[ -n "$cand" && -x "$cand" ]]; then
    RAW_BIN="$cand"
    break
  fi
done

if [[ -z "$RAW_BIN" && -z "$SOUC_CLI" ]]; then
  if [[ "$REQUIRE_PASS" -eq 1 ]]; then
    gate_fail "no Madaros compiler binary available (--require-pass set)"
  fi
  gate_skip "no Madaros compiler binary available"
fi

SRC="tests/gpu/adr037_r3_sol_forensic_dual_ptx.sio"
require_file "$SRC" "missing R3 dual-PTX witness: $SRC"

# Verify single-source guarantee (one kernel reversible fn, no hand-written inverse).
kernel_decl_count="$(grep -cE '^[[:space:]]*(kernel([[:space:]]+reversible)?|reversible[[:space:]]+kernel)[[:space:]]+fn[[:space:]]+' "$SRC" || true)"
if [[ "$kernel_decl_count" -ne 1 ]]; then
  gate_fail "expected exactly 1 kernel declaration in $SRC, got $kernel_decl_count"
fi
require_text "kernel reversible fn sol_forensic_kernel" "$SRC"
if grep -qE 'fn[[:space:]]+__rev_inv(_|\$)?sol_forensic_kernel' "$SRC"; then
  gate_fail "$SRC must not hand-write the inverse kernel"
fi
require_text "qlift_rn(" "$SRC"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/adr037-r3-gate.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

compile_ptx() {
  local gpu_target="$1"
  local out_ptx="$2"
  local log="$3"
  if [[ -n "$RAW_BIN" ]]; then
    "$RAW_BIN" compile "$SRC" -o "$out_ptx" --gpu-target "$gpu_target" >"$log" 2>&1
  else
    "$SOUC_CLI" build "$SRC" --backend gpu --gpu-target "$gpu_target" -o "$out_ptx" >"$log" 2>&1
  fi
}

audit_ptx() {
  local arch_tag="$1"
  local ptx_file="$2"
  require_nonempty_file "$ptx_file"
  require_text ".visible .entry sol_forensic_kernel(" "$ptx_file"
  require_text ".visible .entry __rev_inv_sol_forensic_kernel(" "$ptx_file"
  require_text "cvt.rn.f64.s64" "$ptx_file"
  require_text "mul.rn.f64" "$ptx_file"
  require_text "add.rn.f64" "$ptx_file"
  require_text "cvt.rni.s64.f64" "$ptx_file"

  local fma_hits
  fma_hits="$(grep -c "fma\." "$ptx_file" || true)"
  if [[ "$fma_hits" -ne 0 ]]; then
    gate_fail "forbidden FMA instruction found in $ptx_file (fma_count=$fma_hits)"
  fi

  local ptxas_bin=""
  for cand in "$(command -v ptxas 2>/dev/null || true)" /usr/local/cuda/bin/ptxas; do
    if [[ -n "$cand" && -x "$cand" ]]; then
      ptxas_bin="$cand"
      break
    fi
  done
  if [[ -n "$ptxas_bin" ]]; then
    local cubin="$TMP_DIR/audit_${arch_tag}.cubin"
    "$ptxas_bin" -arch="$arch_tag" "$ptx_file" -o "$cubin"
    echo "PASS [ptxas $arch_tag] assembled $ptx_file cleanly (fma=0)"
  else
    echo "PASS [static-ptx $arch_tag] dual entries + .rn.f64 + fma=0 verified in $ptx_file"
  fi
}

PTX_SM89="$TMP_DIR/r3_sm89.ptx"
PTX_SM121="$TMP_DIR/r3_sm121.ptx"
compile_ptx "cuda-sm89" "$PTX_SM89" "$TMP_DIR/ptx_sm89.log"
audit_ptx "sm_89" "$PTX_SM89"
compile_ptx "cuda-sm121" "$PTX_SM121" "$TMP_DIR/ptx_sm121.log"
audit_ptx "sm_121" "$PTX_SM121"

# Compile x86_64 native binary with dual PTX embedded + launch report verification.
ELF_X86="$TMP_DIR/r3_sol.x86_64"
BUILD_LOG="$TMP_DIR/build_x86.log"
if [[ -n "$SOUC_CLI" ]]; then
  "$SOUC_CLI" build "$SRC" -o "$ELF_X86" --gpu-launch-report >"$BUILD_LOG" 2>&1
else
  SOUNIO_GPU_LAUNCH_REPORT=1 "$RAW_BIN" compile "$SRC" -o "$ELF_X86" >"$BUILD_LOG" 2>&1
fi
require_elf "$ELF_X86" "failed to compile R3 witness to x86_64 ELF"
chmod +x "$ELF_X86"
require_text "launch: sol_forensic_kernel device [extent,slice_out,slice_in,scalar_i64,scalar_i64,scalar_i64]" "$BUILD_LOG"
require_text "launch: __rev_inv\$sol_forensic_kernel device [extent,slice_out,slice_in,scalar_i64,scalar_i64,scalar_i64]" "$BUILD_LOG"

if ! grep -aqF ".visible .entry sol_forensic_kernel(" "$ELF_X86"; then
  gate_fail "embedded PTX in $ELF_X86 missing forward entry"
fi
if ! grep -aqF ".visible .entry __rev_inv_sol_forensic_kernel(" "$ELF_X86"; then
  gate_fail "embedded PTX in $ELF_X86 missing synthesized inverse entry"
fi
echo "PASS [launch-plan] dual device launches + embedded PTX verified in $ELF_X86"

verify_run_output() {
  local mode="$1"
  local out_file="$2"
  require_text "batch_1024x4000_parity_diffs=0" "$out_file"
  require_text "batch_rt_diffs=0" "$out_file"
  require_text "sol_replay_words=96/96" "$out_file"
  require_text "unscaled_hits=2/24" "$out_file"
  require_text "scaled_hits=1/24 unique_tid=8" "$out_file"
  require_text "ADR037_R3_SILICON_DUAL_PTX PASS" "$out_file"
  echo "PASS [$mode] $SRC verified (96/96 replay, 2/24 -> 1/24 unique_tid=8, 0 diffs)"
}

CPU_OUT="$TMP_DIR/run_cpu.log"
SOUNIO_GPU_FORCE_CPU=1 "$ELF_X86" >"$CPU_OUT" 2>&1
cat "$CPU_OUT"
verify_run_output "cpu-oracle" "$CPU_OUT"

bash tests/gpu/adr037_copy_failure.sh
sha256sum "$PTX_SM89" "$PTX_SM121" "$ELF_X86"
gpu_mode="cpu-only"
if [[ "$REQUIRE_DEVICE" == 1 ]]; then
  GPU_OUT="$TMP_DIR/run_gpu.log"
  g++ -shared -fPIC -O2 tests/gpu/adr037_driver_trace.cpp -o "$TMP_DIR/libcuda.so.1" -ldl
  bash tests/gpu/adr037_verify_device.sh "$ELF_X86" "$TMP_DIR" >"$GPU_OUT"
  cat "$GPU_OUT"
  verify_run_output "cuda-gpu" "$GPU_OUT"
  if SOUNIO_GPU_FORCE_CPU=1 bash tests/gpu/adr037_verify_device.sh "$ELF_X86" "$TMP_DIR" >"$TMP_DIR/forced" 2>&1; then
    gate_fail "strict device verification accepted forced CPU execution"
  fi
  require_text "ADR037_R3_SILICON_DUAL_PTX PASS" "$TMP_DIR/forced"
  gpu_mode="cpu+cuda-gpu"
fi

gate_measured_yes
gate_pass "ptx=sm_89+sm_121 fma=0 dual_entry=2 mode=${gpu_mode}"
