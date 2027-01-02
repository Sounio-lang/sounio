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
# a report produces no `#print axioms` line, or any footprint contains `sorryAx`.
# The N-26 report also enforces the standard axiom allowlist on every theorem.
# Other reports inventory the footprint, including intentional domain axioms.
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
    run_report "$REPO_ROOT/formal" AxiomReport.lean OntologyELPlusClosureComplete ElfLinker TypeChecker TrustSemiring EpistemicSafety EpistemicStat EpistemicJoint SCCore SCRev SCSelective SCAnytimeRung3Num SCNonCommutativeTriad SCCyberneticLoop SCReversibleAffineDoob SCSpatialReproducibleFpga SCPersistentF32 SCServiceInformation SCWordInformation SCInformationContract SCInformationInverse SCInformationAffine SCInformationRecovery SCInformationPipeline SCInformationPacked SCInformationForward SCInformationFrame NonAssocHessian SCStructureConstantCert SCLinearEffectMultiplicity SCTriadIntegrity SCZeroAxiomDotSyndrome SCEpistemicSiliconTriad SCPureKernelTCB SCSyndromeSelectiveEpistemic SCTriRootCrossISATrust SCMetrologicalCompilationArena SCAssociatorEvidenceSynthesis SCGardenPromotionLattice Epistemic HessianAD SecondOrderGUM CorrelationPSD TypeCheckerSoundness OctonionAlgebra OctonionGraph FreeConvolveRTransform GradientTopologyBridge N26FactorModel N26Certificate N26GroupModel
    run_report "$REPO_ROOT/formal/lean4" AxiomReport.lean SounioHydrogenPbox SounioGradedModal Det SounioForceFieldComplex SounioModulePrivacy SounioPrivateOperands SounioPrivateExecution SounioRawCallStack SounioExportPermissions SounioHeapWT SounioModuleWTReview SounioImpossibilityChain SounioErdos90UnitSpectrum SounioIEEE754Spec SounioFloatInstance SounioPBoxSemantics SounioTacrolimusDDI
    ;;
  *) fail "usage: $0 [--bootstrap]" ;;
esac

if grep -q 'sorryAx' "$REPORT"; then
  grep 'sorryAx' "$REPORT" >&2
  fail "a headline theorem depends on sorryAx"
fi

if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
  {
    echo "### #print axioms for headline theorems"
    echo '```'
    cat "$REPORT"
    echo '```'
  } >>"$GITHUB_STEP_SUMMARY"
fi
echo "PASS: axiom report produced for $(grep -cE 'depends on axioms|does not depend on any axioms' "$REPORT") theorems"
