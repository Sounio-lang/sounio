#!/usr/bin/env bash
# Master Gate (Year-2): Runs all four audacious pillars end-to-end:
#   - sounio-lint.py regression check ([T; N] accepted, trailing `;` rejected) + lint on all 5 .sio files
#   - Pillar I:   scripts/ci/pharos_loss_ledger_gate.sh, only with --pharos-madaros PATH.
#                 Since Pharos Live the Pillar I gate verifies ledgers that the
#                 compiler itself emits, so it needs a Madaros built from this
#                 tree; a prebuilt that predates --emit-loss-ledger ignores the
#                 flag and writes none. Without the option Pillar I is not run
#                 here and the final line says so. CI runs it on the
#                 source-built compiler through scripts/ci/sounio_pharos_live_gate.sh.
#   - Pillar II:  scripts/ci/root_ddc_and_boot_tmr_gate.sh (--fast default, --full optional)
#   - Pillar III: scripts/ci/unknown_typed_by_cause_gate.sh
#   - Pillar IV:  scripts/ci/silicon_syndrome_adr053_vertical_gate.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

. "${SCRIPT_DIR}/../lib/gate_assert.sh"
gate_name "sounio_year2_four_pillars_gate"

DDC_MODE="--fast"
P4_ARGS=()
PHAROS_MADAROS=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --full) DDC_MODE="--full"; shift ;;
    --ci) P4_ARGS+=(--skip-lean-kernel-if-unavailable); shift ;;
    --pharos-madaros) PHAROS_MADAROS="$2"; shift 2 ;;
    *) gate_fail "unknown argument: $1" ;;
  esac
done

TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

# 0. Discriminating regression test for scripts/dev/sounio-lint.py Rule 1 ([T; N] vs trailing `;`)
cat > "${TMP}/arr_ok.sio" <<'EOF'
fn f() -> i64 {
    var a: [f64; 4] = [0.0; 4]
    let _b = a[0] // comment with ; allowed
    0
}
EOF
cat > "${TMP}/semi_bad.sio" <<'EOF'
fn f() -> i64 {
    let x: i64 = 1;
    x
}
EOF
python3 scripts/dev/sounio-lint.py --errors-only "${TMP}/arr_ok.sio" > "${TMP}/lint_ok.log" 2>&1 \
  || { cat "${TMP}/lint_ok.log" >&2; gate_fail "sounio-lint rejected valid [T; N] array syntax"; }
rc_bad=0
python3 scripts/dev/sounio-lint.py --errors-only "${TMP}/semi_bad.sio" > "${TMP}/lint_bad.log" 2>&1 || rc_bad=$?
[[ "${rc_bad}" -eq 1 ]] || gate_fail "sounio-lint did not reject trailing semicolon (rc=${rc_bad})"  # refusal-classifier-exempt: selftest of python linter sounio-lint.py, not souc compiler
grep -q "no_semicolons" "${TMP}/lint_bad.log" || gate_fail "sounio-lint missing no_semicolons diagnostic"

for f in \
  tools/pharos/pharos_ledger.sio \
  demos/year2_four_pillars/pharos_calibrated_crime.sio \
  demos/year2_four_pillars/unknown_typed_by_cause.sio \
  demos/year2_four_pillars/silicon_syndrome_clinical_krnl.sio \
  demos/year2_four_pillars/silicon_syndrome_adr053_cohort.sio; do
  python3 scripts/dev/sounio-lint.py --errors-only "${f}" > "${TMP}/lint_f.log" 2>&1 \
    || { cat "${TMP}/lint_f.log" >&2; gate_fail "sounio-lint failed on ${f}"; }
done

pillar_i="not-run-here"
if [[ -n "${PHAROS_MADAROS}" ]]; then
  bash scripts/ci/pharos_loss_ledger_gate.sh --madaros "${PHAROS_MADAROS}"
  pillar_i="run"
else
  echo "PILLAR_I_NOT_RUN_HERE: pharos_loss_ledger_gate.sh needs a Madaros built from this tree (--pharos-madaros PATH); it runs under scripts/ci/sounio_pharos_live_gate.sh"
fi
bash scripts/ci/root_ddc_and_boot_tmr_gate.sh "${DDC_MODE}"
bash scripts/ci/unknown_typed_by_cause_gate.sh
bash scripts/ci/silicon_syndrome_adr053_vertical_gate.sh "${P4_ARGS[@]}"

echo "SOUNIO_YEAR2_FOUR_PILLARS_GATE_OK pillar_i=${pillar_i}"
gate_pass "sounio_year2_four_pillars_gate"
