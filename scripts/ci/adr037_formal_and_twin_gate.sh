#!/usr/bin/env bash
# ADR-037 Station R4 formal Lean 4 + C++23 twin gate.
#
# Verifies:
#   1. `formal/SCRev.lean` builds cleanly via Lake and every `Sounio.SCRev.*`
#      theorem in `formal/AxiomReport.lean` uses only `{propext, Quot.sound}`
#      with zero `sorryAx` and zero `Classical.choice` (`lean_axiom_report.sh`).
#   2. `docs/audit/ADR_037_ORACLES/adr037_rev_oracle.cpp` compiles cleanly with
#      `-std=c++23 -O2 -Wall -Wextra -Werror -ffp-contract=off` (non-FMA `.rn`
#      IEEE-754 contract) and passes:
#        - 100,000-step randomized `clinical_pk_step` + `invert` roundtrip (`0` diffs)
#        - Sol's 6-step clinical sequence replay (`96/96` words + tamper control)
#        - Deadband collision (`2/24`) collapsing to unique Day-4 `[21,23]` (`1/24`)
#        - Core Lint pass vs Semantic Refinement fail discriminant (ADR-032 D4)
set -euo pipefail

TWIN_ONLY=0
if [[ "${1:-}" == "--twin-only" ]]; then
  TWIN_ONLY=1
elif [[ -n "${1:-}" ]]; then
  echo "usage: $0 [--twin-only]" >&2
  exit 2
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

if [[ -d "${HOME}/.elan/bin" ]]; then
  export PATH="${HOME}/.elan/bin:${PATH}"
fi

OUT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/adr037-formal-twin.XXXXXX")"
trap 'rm -rf -- "$OUT_DIR"' EXIT

if (( TWIN_ONLY == 0 )); then
  AXIOM_LOG="$OUT_DIR/axiom_report.log"
  echo "== [1/2] Running Lean 4 axiom report (including formal/SCRev.lean) =="
  bash "$ROOT_DIR/scripts/ci/lean_axiom_report.sh" | tee "$AXIOM_LOG"

  # Enforce strict {propext, Quot.sound} policy on all Sounio.SCRev theorems.
  SC_REV_LINES="$(grep "^'Sounio\.SCRev\." "$AXIOM_LOG" || true)"
  [[ -n "$SC_REV_LINES" ]] || { echo "FAIL: no Sounio.SCRev theorems in axiom report" >&2; exit 1; }
  SC_REV_COUNT="$(printf '%s\n' "$SC_REV_LINES" | wc -l)"
  if printf '%s\n' "$SC_REV_LINES" | grep -vqE "depends on axioms: \[(propext(, Quot\.sound)?|Quot\.sound)\]|does not depend on any axioms"; then
    echo "FAIL: Sounio.SCRev theorem uses disallowed axiom:" >&2
    printf '%s\n' "$SC_REV_LINES" | grep -vE "depends on axioms: \[(propext(, Quot\.sound)?|Quot\.sound)\]|does not depend on any axioms" >&2
    exit 1
  fi
  echo "PASS: $SC_REV_COUNT Sounio.SCRev theorems verified strictly within {propext, Quot.sound}"
fi

echo "== [2/2] Building and running ADR-037 C++23 reference oracle =="
CXX_BIN="${CXX:-g++}"
ORACLE_SRC="$ROOT_DIR/docs/audit/ADR_037_ORACLES/adr037_rev_oracle.cpp"
ORACLE_BIN="$OUT_DIR/adr037_rev_oracle"
ORACLE_LOG="$OUT_DIR/oracle.log"

"$CXX_BIN" --version | head -n 1
"$CXX_BIN" -std=c++23 -O2 -Wall -Wextra -Werror -ffp-contract=off "$ORACLE_SRC" -o "$ORACLE_BIN"
"$ORACLE_BIN" | tee "$ORACLE_LOG"

grep -Fxq 'CHECK1_100K_PK_ROUNDTRIP_PASS steps=100000 mismatches=0 counterfactual_restored=16/16' "$ORACLE_LOG"
grep -Fxq 'CHECK2_SOL_6STEP_REPLAY_PASS recovered_words=96/96 tamper_control=1' "$ORACLE_LOG"
grep -Fxq 'CHECK3_DEADBAND_COLLAPSE_PASS unscaled=2/24 lifted=1/24 unique_day=4_[21,23]' "$ORACLE_LOG"
grep -Fxq 'CHECK4_LINT_VS_REFINEMENT_DISCRIMINANT_PASS core_lint=1 semantic_bijection=0' "$ORACLE_LOG"
grep -Fxq 'ADR037_CPP23_ORACLE_ALL_PASS' "$ORACLE_LOG"

echo "ADR037_FORMAL_AND_TWIN_GATE_PASS"
