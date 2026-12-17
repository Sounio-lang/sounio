#!/usr/bin/env bash
# lean_axiom_report.sh -- print `#print axioms` for the headline theorems.
#
# Runs formal/AxiomReport.lean (package formal/, toolchain formal/lean-toolchain)
# and formal/lean4/AxiomReport.lean (package formal/lean4/); with --bootstrap, runs
# formal/Bootstrap/AxiomReport.lean instead (the CI Bootstrap Proofs job). The output is the
# authoritative list that formal/AXIOM_INVENTORY.md refers to; the inventory
# generator (scripts/dev/gen_axiom_inventory.sh) does not run Lean.
#
# Fails when: a module does not build, a report does not run, a theorem named in
# a report produces no `#print axioms` line, or ANY theorem footprint includes
# an axiom outside `{"propext", "Classical.choice", "Quot.sound"}` (catching
# `sorryAx`, `Lean.ofReduceBool`, `Lean.trustCompiler`, synthetic
# `._native.native_decide.ax_*` axioms, and custom axioms — ADR-050).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -d "${HOME}/.elan/bin" ]]; then export PATH="${HOME}/.elan/bin:${PATH}"; fi
command -v lake >/dev/null 2>&1 || { echo "FAIL: lake not found" >&2; exit 1; }

fail() { echo "FAIL: $*" >&2; exit 1; }
REPORT="$(mktemp)"
trap 'rm -f "$REPORT"' EXIT

run_report() {
  local dir="$1" report="$2"; shift 2
  local log
  log="$(mktemp)"
  echo "== ${dir#"$REPO_ROOT"/}: lake build $*"
  (cd "$dir" && lake build "$@") >"$log" 2>&1 || { cat "$log" >&2; rm -f "$log"; fail "lake build $* in $dir"; }
  (cd "$dir" && lake env lean "$report") >"$log" 2>&1 || { cat "$log" >&2; rm -f "$log"; fail "lake env lean $report in $dir"; }
  cat "$log" | tee -a "$REPORT"
  local want got n26
  want="$(grep -c '^#print axioms ' "$dir/$report")"
  if [[ "$dir/$report" == "$REPO_ROOT/formal/AxiomReport.lean" ]]; then
    n26="$(sed -nE 's/^(.*info: )?N-26 theorem count: ([0-9]+)$/\2/p' "$log")"
    [[ "$n26" =~ ^[1-9][0-9]*$ ]] || fail "$dir/$report: missing or invalid N-26 theorem count"
    want=$((want + n26))
  fi
  got="$(grep -cE "depends on axioms|does not depend on any axioms" "$log" || true)"
  rm -f "$log"
  [[ "$want" == "$got" ]] || fail "$dir/$report: $want #print axioms commands, $got results"
}

case "${1:-}" in
  --bootstrap)
    run_report "$REPO_ROOT/formal" Bootstrap/AxiomReport.lean Bootstrap.SporosX1Comp Sporos.LabelsSound Sporos.ShadowSub
    ;;
  "")
    run_report "$REPO_ROOT/formal" AxiomReport.lean OntologyELPlusClosureComplete ElfLinker TypeChecker TrustSemiring EpistemicSafety EpistemicStat EpistemicJoint SCCore SCRev SCSelective SCAnytimeRung3Num SCNonCommutativeTriad SCCyberneticLoop SCReversibleAffineDoob SCSpatialReproducibleFpga NonAssocHessian SCStructureConstantCert SCLinearEffectMultiplicity SCTriadIntegrity SCZeroAxiomDotSyndrome SCEpistemicSiliconTriad SCPureKernelTCB SCSyndromeSelectiveEpistemic Epistemic HessianAD SecondOrderGUM TypeCheckerSoundness OctonionAlgebra FreeConvolveRTransform GradientTopologyBridge N26FactorModel N26Certificate N26GroupModel
    run_report "$REPO_ROOT/formal/lean4" AxiomReport.lean SounioHydrogenPbox SounioGradedModal Det SounioForceFieldComplex SounioModulePrivacy SounioPrivateOperands SounioPrivateExecution SounioRawCallStack SounioExportPermissions SounioHeapWT SounioModuleWTReview SounioImpossibilityChain SounioErdos90UnitSpectrum SounioIEEE754Spec SounioFloatInstance SounioPBoxSemantics SounioTacrolimusDDI
    ;;
  *) fail "usage: $0 [--bootstrap]" ;;
esac

python3 - "$REPORT" <<'PY' || fail "non-standard axiom detected in headline theorem footprint"
import re
import sys

report_path = sys.argv[1]
allowed = {"propext", "Classical.choice", "Quot.sound"}
with open(report_path, "r", encoding="utf-8") as f:
    lines = f.read().splitlines()

parsed = 0
bad = []
i = 0
while i < len(lines):
    m_none = re.match(r"^'([^']+)' does not depend on any axioms", lines[i])
    if m_none:
        parsed += 1
        i += 1
        continue
    m_dep = re.match(r"^'([^']+)' depends on axioms: \[(.*)$", lines[i])
    if m_dep:
        thm = m_dep.group(1)
        buf = m_dep.group(2)
        while "]" not in buf and i + 1 < len(lines):
            i += 1
            buf += " " + lines[i]
        if "]" not in buf:
            sys.stderr.write(f"FAIL: unterminated axiom list for {thm}\n")
            sys.exit(1)
        axs = [a.strip() for a in buf.split("]", 1)[0].split(",") if a.strip()]
        disallowed = [a for a in axs if a not in allowed]
        if disallowed:
            bad.append((thm, disallowed))
        parsed += 1
    i += 1

if parsed == 0:
    sys.stderr.write("FAIL: parsed 0 theorems from axiom report\n")
    sys.exit(1)

if bad:
    for thm, dis in bad[:20]:
        sys.stderr.write(f"FAIL: {thm} depends on disallowed axioms: {dis}\n")
    sys.stderr.write(f"FAIL: {len(bad)} theorem(s) violated pure-kernel allowlist {sorted(allowed)}\n")
    sys.exit(1)
PY

if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
  {
    echo "### #print axioms for headline theorems"
    echo '```'
    cat "$REPORT"
    echo '```'
  } >>"$GITHUB_STEP_SUMMARY"
fi
echo "PASS: axiom report produced for $(grep -cE 'depends on axioms|does not depend on any axioms' "$REPORT") theorems"
