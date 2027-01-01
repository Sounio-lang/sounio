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
fn helper(a: [i32; 4], m: [[f64; 2]; 2]) -> i32 { // trailing; comment
    var b: [i32; 4] = [0; 4]
    let r = [b[0]; 4]
    let g: [[f64; 2]; 2] = [[0.0; 2]; 2]
    b[0] = a[0] + r[0]
    let _ = m[0][0] + g[0][0]
    b[0]
}
SIO
python3 "$ROOT_DIR/scripts/dev/sounio-lint.py" --errors-only "$TMP_DIR/lint_ok.sio" >"$TMP_DIR/lint_ok.out" 2>&1 \
  || { cat "$TMP_DIR/lint_ok.out" >&2; fail "sounio-lint selftest failed on valid nested [T; N] syntax"; }
[[ -s "$TMP_DIR/lint_ok.out" ]] || fail "vacuous sounio-lint selftest output"

python3 "$ROOT_DIR/scripts/dev/sounio-lint.py" --json --errors-only \
  "$ROOT_DIR/tests/run-pass/madaros_nested_float_array_rank.sio" >"$TMP_DIR/lint_nested.json" 2>&1 \
  || true
python3 - "$TMP_DIR/lint_nested.json" <<'PY' || fail "sounio-lint reported no_semicolons on madaros_nested_float_array_rank.sio"
import json, sys
data = json.load(open(sys.argv[1]))
if any(d.get("rule") == "no_semicolons" for d in data.get("diagnostics", [])):
    print(data, file=sys.stderr)
    sys.exit(1)
PY

cat >"$TMP_DIR/lint_bad.sio" <<'SIO'
fn bad() -> i32 {
    let x: i32 = 1;
    x
}
SIO
if python3 "$ROOT_DIR/scripts/dev/sounio-lint.py" --errors-only "$TMP_DIR/lint_bad.sio" >"$TMP_DIR/lint_bad.out" 2>&1; then
  fail "sounio-lint selftest missed bare semicolon" # refusal-classifier-exempt: non-compiler python linter selftest
fi

cat >"$TMP_DIR/lint_bad_block.sio" <<'SIO'
fn bad_block() -> i32 {
    let a = [{ let x = 1; x }]
    a[0]
}
SIO
if python3 "$ROOT_DIR/scripts/dev/sounio-lint.py" --errors-only "$TMP_DIR/lint_bad_block.sio" >"$TMP_DIR/lint_bad_block.out" 2>&1; then
  fail "sounio-lint selftest missed semicolon inside [{ ... }]" # refusal-classifier-exempt: non-compiler python linter selftest
fi

cat >"$TMP_DIR/lint_bad_nested_trail.sio" <<'SIO'
fn bad_nested_trail() -> i32 {
    let g: [[f64; 2]; 2] = [[0.0; 2]; 2];
    0
}
SIO
if python3 "$ROOT_DIR/scripts/dev/sounio-lint.py" --json --errors-only "$TMP_DIR/lint_bad_nested_trail.sio" >"$TMP_DIR/lint_bad_nested_trail.json" 2>&1; then
  fail "sounio-lint selftest missed trailing semicolon after nested array literal" # refusal-classifier-exempt: non-compiler python linter selftest
fi
python3 - "$TMP_DIR/lint_bad_nested_trail.json" <<'PY' || fail "sounio-lint reported wrong column for trailing semicolon"
import json, sys
data = json.load(open(sys.argv[1]))
want_col = len("    let g: [[f64; 2]; 2] = [[0.0; 2]; 2];")
errs = [d for d in data.get("diagnostics", []) if d.get("rule") == "no_semicolons"]
if not errs or errs[0].get("col") != want_col:
    print(f"want col={want_col}, got {errs}", file=sys.stderr)
    sys.exit(1)
PY

echo "== Pillar IX: Tri-Root Cross-ISA Thompson Triangle (selftest + gate) =="
bash "$ROOT_DIR/scripts/ci/tri_root_cross_isa_trust_gate.sh" --selftest
bash "$ROOT_DIR/scripts/ci/tri_root_cross_isa_trust_gate.sh" "$@"

echo "== Pillar X: Hostile-Reviewer Metrological Compilation Arena =="
bash "$ROOT_DIR/scripts/ci/metrological_compilation_arena_gate.sh"

echo "== Pillar XI: Associators for Evidence Synthesis (NMA) =="
bash "$ROOT_DIR/scripts/ci/nma_associator_benchmark_gate.sh"

echo "== Pillar XII: Garden Weather Radar & Anti-Overclaim Promotion Ledger =="
bash "$ROOT_DIR/scripts/ci/garden_weather_radar_gate.sh"

echo "[year2-wave3] PASS: all four Wave-3 pillars (IX, X, XI, XII) verified"
