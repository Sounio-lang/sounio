#!/usr/bin/env bash
# Master gate for Year-2 Wave-3 Four Pillars (IX + X + XI + XII):
#   - Pillar IX:  Tri-Root Cross-ISA Thompson Triangle (Root-A/B/C)
#   - Pillar X:   Hostile-Reviewer Metrological Compilation Arena
#   - Pillar XI:  Associators for Evidence Synthesis (NMA) + Anti-Hype Falsifier
#   - Pillar XII: Garden Weather Radar & Anti-Overclaim Promotion Ledger
#
# Passes optional --live-slurm-spark through to tri_root_cross_isa_trust_gate.sh.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/year2-wave3-master.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

fail() {
  echo "[year2-wave3] FAIL: $*" >&2
  exit 1
}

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

echo "== Pillar IX: Tri-Root Cross-ISA Thompson Triangle =="
bash "$ROOT_DIR/scripts/ci/tri_root_cross_isa_trust_gate.sh" "$@"

echo "== Pillar X: Hostile-Reviewer Metrological Compilation Arena =="
bash "$ROOT_DIR/scripts/ci/metrological_compilation_arena_gate.sh"

echo "== Pillar XI: Associators for Evidence Synthesis (NMA) =="
bash "$ROOT_DIR/scripts/ci/nma_associator_benchmark_gate.sh"

echo "== Pillar XII: Garden Weather Radar & Anti-Overclaim Promotion Ledger =="
bash "$ROOT_DIR/scripts/ci/garden_weather_radar_gate.sh"

echo "[year2-wave3] PASS: all four Wave-3 pillars (IX, X, XI, XII) verified"
