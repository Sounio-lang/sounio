#!/usr/bin/env bash
# NATR-SSM (Non-Associative Time-Reversible Sedenion SSM) CI Gate:
#   1. Compile-fail E345 (vanished associator [e1,e2,e3] = 0)
#   2. Compile-fail E346 (dark-forgetting leak e5 = 2)
#   3. Compile-fail E347 (reserved __sounio_natr_step_certified_i64 entry point)
#   4. Compile-fail E347 variants (path expression, bare ident capture, redefinition)
#   5. Run-pass natr_sedenion_reversible_hierarchy.sio (Psi-1, Psi-2, zero-tape BPTT, certified vs indirect)
#   6. CPU-only PTX 7.5 assembly verification via ptxas (sm_80 and sm_89)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"
source "$ROOT_DIR/scripts/lib/classify_compile.sh"

MADAROS="${MADAROS_RAW_BIN:-${SOUC:-$ROOT_DIR/bin/madaros}}"
PTXAS="${PTXAS_BIN:-}"
if [ -z "$PTXAS" ]; then
  for cand in "$(command -v ptxas 2>/dev/null || true)" \
              "/data/devsounio/cuda-conda/bin/ptxas" \
              "/orangefs/training/h15-natr-sedenion-ssm/ptxas" \
              "/usr/local/cuda/bin/ptxas"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
      PTXAS="$cand"
      break
    fi
  done
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/sounio-natr-gate.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

fail() {
  echo "[natr-sedenion-gate] FAIL: $*" >&2
  exit 1
}

check_compile_fail() {
  local src="$1"
  local pattern="$2"
  local label="$3"
  local log="$WORK/${label}.log"
  local out="$WORK/${label}.elf"
  local rc=0
  sounio_capture_rc rc "$log" -- "$MADAROS" build "$src" -o "$out"
  if [[ "$rc" -eq 0 ]]; then
    cat "$log" >&2
    fail "$label unexpectedly compiled: $src"
  fi
  if ! sounio_expect_refusal "$rc" "$log" "$out" "$pattern"; then
    echo "--- $label log ---" >&2
    cat "$log" >&2
    fail "$label is not a clean refusal carrying '$pattern': $(sounio_refusal_reason)"
  fi
  echo "[natr-sedenion-gate] PASS compile-fail $label"
}

echo "=== 1. Compile-fail certification tests (E345, E346, E347) ==="
check_compile_fail "tests/compile-fail/natr_associator_vanished_e345.sio" \
  "sedenion associator vanished: [e1, e2, e3] = 0" "e345_vanished_associator"

check_compile_fail "tests/compile-fail/natr_dark_forgetting_leak_e346.sio" \
  "reversible dark-forgetting leak: e5 = 2" "e346_dark_leak"

check_compile_fail "tests/compile-fail/natr_reserved_internal_e347.sio" \
  "internal certified NATR entry point is reserved to ssm/natr_sedenion" "e347_direct_call"

cat >"$WORK/e347_path.sio" <<'SIO'
use ssm::natr_sedenion::{NatrStateI64}
fn main() -> i32 with Mut, Panic, Div {
    let f = ssm::natr_sedenion::__sounio_natr_step_certified_i64
    var h = NatrStateI64 { c: [0; 16] }
    if f(&!h, 1, 2, 1, 7, 0 - 2, 32832, 0, 64, 32768) { return 1 }
    0
}
SIO
check_compile_fail "$WORK/e347_path.sio" \
  "internal certified NATR entry point is reserved to ssm/natr_sedenion" "e347_path_expr"

cat >"$WORK/e347_capture.sio" <<'SIO'
use ssm::natr_sedenion::{NatrStateI64}
fn main() -> i32 {
    let f = __sounio_natr_step_certified_i64
    let _g = f
    0
}
SIO
check_compile_fail "$WORK/e347_capture.sio" \
  "internal certified NATR entry point is reserved to ssm/natr_sedenion" "e347_bare_capture"

cat >"$WORK/e347_redef.sio" <<'SIO'
use ssm::natr_sedenion::{NatrStateI64}
fn __sounio_natr_step_certified_i64(h: &!NatrStateI64, u_val: i64, v_val: i64, fg: i64, ai: i64, aa: i64, vp: i64, vn: i64, dp: i64, dn: i64) -> bool {
    false
}
fn main() -> i32 { 0 }
SIO
check_compile_fail "$WORK/e347_redef.sio" \
  "internal certified NATR entry point is reserved to ssm/natr_sedenion" "e347_redefinition"

echo "=== 2. Run-pass Psi-1 + Psi-2 + Zero-Tape BPTT + Certified vs Indirect ==="
"$MADAROS" build "tests/run-pass/natr_sedenion_reversible_hierarchy.sio" -o "$WORK/natr_hier.elf" >"$WORK/hier_build.log" 2>&1 || {
  cat "$WORK/hier_build.log" >&2
  fail "natr_sedenion_reversible_hierarchy.sio failed to build"
}
chmod +x "$WORK/natr_hier.elf"
"$WORK/natr_hier.elf" --benchmark >"$WORK/hier_run.log" 2>&1 || {
  cat "$WORK/hier_run.log" >&2
  fail "natr_sedenion_reversible_hierarchy.sio failed at runtime"
}
cat "$WORK/hier_run.log"
grep -Eq "^CERTIFIED_NS=[1-9][0-9]* INDIRECT_NS=[1-9][0-9]* SPEEDUP=" "$WORK/hier_run.log" || fail "missing timing measurements"
grep -Fq "NATR_SEDENION_REVERSIBLE_HIERARCHY_PASS" "$WORK/hier_run.log" || fail "missing pass sentinel"
grep -Fq "MAX_BIT_ERROR=0" "$WORK/hier_run.log" || fail "expected MAX_BIT_ERROR=0"
grep -Fq "ZERO_TAPE_STATES=0" "$WORK/hier_run.log" || fail "expected ZERO_TAPE_STATES=0"

echo "=== 3. Verify lowered IR eliminates runtime associator/annihilation on direct call ==="
cat >"$WORK/direct_ir_probe.sio" <<'SIO'
use ssm::natr_sedenion::{NatrStateI64, natr_step_forward_i64}
fn run_step(h: &!NatrStateI64, u: i64, v: i64, fg: i64) -> bool with Mut, Panic, Div {
    natr_step_forward_i64(h, u, v, fg, 1032, 0, 32832, 0, 64, 32768, 1, 2, 4)
}
fn main() -> i32 with Mut, Panic, Div {
    var h = NatrStateI64 { c: [0; 16] }
    if !run_step(&!h, 3, 5, 1) { return 1 }
    0
}
SIO
SOUNIO_NV2_IR_TRACE=1 "$MADAROS" build "$WORK/direct_ir_probe.sio" -o "$WORK/direct_ir_probe.elf" >"$WORK/ir_probe.log" 2>&1 || {
  cat "$WORK/ir_probe.log" >&2
  fail "direct_ir_probe build failed"
}
grep -Fq "__sounio_natr_step_certified_i64" "$WORK/ir_probe.log" || fail "direct certified call did not lower to __sounio_natr_step_certified_i64"
echo "[natr-sedenion-gate] PASS IR lowering routes direct call to __sounio_natr_step_certified_i64"

echo "=== 4. PTX 7.5 GPU kernel extraction + CPU-only ptxas (sm_80, sm_89) ==="
cat >"$WORK/dump_ptx.sio" <<'SIO'
use ssm::natr_sedenion::{natr_reversible_associator_ptx}
fn main() -> i32 with IO {
    print(natr_reversible_associator_ptx())
    0
}
SIO
"$MADAROS" build "$WORK/dump_ptx.sio" -o "$WORK/dump_ptx.elf" >"$WORK/dump_ptx_build.log" 2>&1 || {
  cat "$WORK/dump_ptx_build.log" >&2
  fail "dump_ptx.sio build failed"
}
chmod +x "$WORK/dump_ptx.elf"
"$WORK/dump_ptx.elf" >"$WORK/natr_kernel.ptx"
grep -Fq ".version 7.5" "$WORK/natr_kernel.ptx" || fail "missing .version 7.5 in PTX"
grep -Fq ".target sm_75" "$WORK/natr_kernel.ptx" || fail "missing .target sm_75 in PTX"
grep -Fq ".visible .entry natr_reversible_associator_step" "$WORK/natr_kernel.ptx" || fail "missing entry in PTX"
if [ -n "${PTXAS:-}" ] && [ -x "$PTXAS" ]; then
  "$PTXAS" --gpu-name=sm_80 "$WORK/natr_kernel.ptx" -o "$WORK/natr_kernel.sm_80.cubin"
  "$PTXAS" --gpu-name=sm_89 "$WORK/natr_kernel.ptx" -o "$WORK/natr_kernel.sm_89.cubin"
  echo "[natr-sedenion-gate] PASS ptxas sm_80 & sm_89 ($("$PTXAS" --version | tr '\n' ' '))"
elif [ "${REQUIRE_PTXAS:-0}" = "1" ]; then
  fail "ptxas required but not found"
else
  echo "[natr-sedenion-gate] INFO ptxas unavailable in this environment; PTX 7.5 structure verified"
fi

echo "MADAROS_NATR_SEDENION_SSM_GATE_PASS"
