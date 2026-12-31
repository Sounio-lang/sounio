#!/usr/bin/env bash
# Master gate for Year-2 Wave-2 Four Pillars (V + VI + VII + VIII):
#   - Pillar V:   Executable Convergence Detector (blind ZD4 <-> H_7 ⊔ K_1 replay)
#   - Pillar VI:  XorConvolution(bits, twist) + Native Madaros Zero of Encounter
#   - Pillar VII: Generic PathKnowledge<T, P> & HMAC-SHA256 Epistemic Fermentation
#   - Pillar VIII: Spark Pair Arbiter & x86-64 <-> ARM64 GB10 Kulisch136 fusion
#
# Passes optional --live-slurm-spark through to spark_arbiter_cross_arch_gate.sh.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/year2-wave2-master.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

fail() {
  echo "[year2-wave2] FAIL: $*" >&2
  exit 1
}

# Selftest: verify sounio-lint accepts fixed-size array syntax and trailing comments.
cat >"$TMP_DIR/lint_ok.sio" <<'SIO'
fn helper(a: [i32; 4]) -> i32 { // trailing; comment
    var b: [i32; 4] = [0; 4]
    b[0] = a[0]
    b[0]
}
SIO
python3 "$ROOT_DIR/scripts/dev/sounio-lint.py" --errors-only "$TMP_DIR/lint_ok.sio" >"$TMP_DIR/lint_ok.out" 2>&1 \
  || { cat "$TMP_DIR/lint_ok.out" >&2; fail "sounio-lint selftest failed on valid [T; N] syntax"; }
[[ -s "$TMP_DIR/lint_ok.out" ]] || fail "vacuous sounio-lint selftest output"

cat >"$TMP_DIR/lint_bad.sio" <<'SIO'
fn bad() -> i32 {
    let x: i32 = 1;
    x
}
SIO
if python3 "$ROOT_DIR/scripts/dev/sounio-lint.py" --errors-only "$TMP_DIR/lint_bad.sio" >"$TMP_DIR/lint_bad.out" 2>&1; then
  fail "sounio-lint selftest missed bare semicolon" # refusal-classifier-exempt: non-compiler python linter selftest
fi

echo "== Pillar V: Executable Convergence Detector =="
bash "$ROOT_DIR/scripts/ci/convergence_detector_blind_gate.sh"

echo "== Pillar VI: XorConvolution + Native Zero of Encounter =="
bash "$ROOT_DIR/scripts/ci/xor_zero_encounter_native_gate.sh"

echo "== Pillar VII: Generic PathKnowledge<T, P> & HMAC-SHA256 Epistemic Fermentation =="
bash "$ROOT_DIR/scripts/ci/epistemic_fermentation_sealed_gate.sh"

echo "== Pillar VIII: Spark Pair Arbiter & Cross-Arch Kulisch136 Fusion =="
bash "$ROOT_DIR/scripts/ci/spark_arbiter_cross_arch_gate.sh" "$@"

echo "[year2-wave2] PASS: all four Wave-2 pillars (V, VI, VII, VIII) verified"
