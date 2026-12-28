#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CLASSIFIER="$ROOT_DIR/scripts/ci/classify_ci_impact.sh"
DECISION="$ROOT_DIR/scripts/ci/evaluate_ci_decision.py"

expect() {
  local output="$1" key="$2" value="$3"
  grep -Fxq "$key=$value" <<<"$output" || {
    echo "impact-ci-selftest: expected $key=$value" >&2
    echo "$output" >&2
    exit 1
  }
}

classify_pr() {
  CI_EVENT_NAME=pull_request "$CLASSIFIER" "$@"
}

docs="$(classify_pr docs/internal/concepts/README.md)"
expect "$docs" docs true
expect "$docs" compiler false
expect "$docs" lean false

# llms.txt is model context, the same class as the README. Leaving it
# unrecognized used to mark `full`, and the changelog gate then demanded a
# fragment for a docs-only edit.
llms_only="$(classify_pr llms.txt)"
expect "$llms_only" docs true
expect "$llms_only" website false
expect "$llms_only" compiler false
expect "$llms_only" full false
llms_with_site="$(classify_pr llms.txt README.md .github/copilot-instructions.md website/src/pages/about/index.astro)"
expect "$llms_with_site" docs true
expect "$llms_with_site" website true
expect "$llms_with_site" compiler false
expect "$llms_with_site" full false

for robust_input in bin/souc bin/madaros bin/madaros-linux-x86_64.gz bin/madaros-linux-x86_64.sha256 scripts/lib/resolve_souc.sh scripts/lib/resolve_madaros.sh scripts/lib/materialize_madaros_prebuilt.sh scripts/lib/gate_assert.sh self-hosted/check/robust_precision.sio tests/compiler/robust_many/solver.sio scripts/ci/robust_many_gate.sh formal/RobustMany.lean; do
    expect "$(classify_pr "$robust_input")" lean true
done
expect "$(classify_pr self-hosted/check/robust_precision.sio)" compiler true
for source in scripts/ci/{arm64_indirect,linear_refill}_gate.sh formal/LinearRefill.lean tests/compiler/linear_refill/nested.sio; do
  expect "$(classify_pr "$source")" compiler true
done
expect "$(classify_pr scripts/ci/evidence_rules_gate.sh)" compiler true
expect "$(classify_pr scripts/ci/evidence_workers_gate.sh)" compiler true
expect "$(classify_pr formal/EvidenceArithmetic.lean)" compiler true
expect "$(classify_pr formal/EvidenceReach.lean)" compiler true
expect "$(classify_pr formal/EvidenceTransport.lean)" compiler true
expect "$(classify_pr formal/LiveCancellation.lean)" compiler true
expect "$(classify_pr formal/OperationalPayload.lean)" compiler true
expect "$(classify_pr formal/ParallelEvidence.lean)" compiler true
expect "$(classify_pr formal/WorkerGroup.lean)" compiler true
expect "$(classify_pr tests/compiler/finite_evidence.txt)" compiler true
expect "$(classify_pr tests/compiler/evidence_families.txt)" compiler true
expect "$(classify_pr scripts/ci/history_polynomial_gate.sh)" compiler true
expect "$(classify_pr formal/HistoryPolynomial.lean)" compiler true
expect "$(classify_pr scripts/ci/evidence_records_gate.sh)" compiler true
expect "$(classify_pr formal/AtomicRecord.lean)" compiler true
expect "$(classify_pr formal/BuiltinRecord.lean)" compiler true
expect "$(classify_pr scripts/ci/runtime_study_gate.sh)" compiler true
expect "$(classify_pr formal/RuntimeStudy.lean)" compiler true
expect "$(classify_pr scripts/ci/study_route_gate.sh)" compiler true
expect "$(classify_pr formal/StudyRoute.lean)" compiler true
expect "$(classify_pr scripts/ci/source_models_gate.sh)" compiler true
expect "$(classify_pr formal/SourceModels.lean)" compiler true
expect "$(classify_pr formal/SourceRecord.lean)" compiler true
expect "$(classify_pr scripts/ci/model_composition_gate.sh)" compiler true
expect "$(classify_pr formal/Arm64LabelFixups.lean)" compiler true
expect "$(classify_pr formal/ModelComposition.lean)" compiler true
expect "$(classify_pr scripts/ci/arm64_relocations_gate.sh)" compiler true
expect "$(classify_pr scripts/ci/linear_pattern_gate.sh)" compiler true
expect "$(classify_pr formal/LinearEvidencePattern.lean)" compiler true
expect "$(classify_pr scripts/ci/linear_projection_gate.sh)" compiler true
expect "$(classify_pr formal/LinearEvidenceProjection.lean)" compiler true
expect "$(classify_pr scripts/ci/linear_forward_alias_gate.sh)" compiler true
expect "$(classify_pr formal/LinearForwardAlias.lean)" compiler true
expect "$(classify_pr formal/LinearCalleeAlias.lean)" compiler true
expect "$(classify_pr formal/LinearCalleeChoice.lean)" compiler true
expect "$(classify_pr formal/LinearForwardScope.lean)" compiler true
expect "$(classify_pr formal/LinearForwardUpdate.lean)" compiler true
expect "$(classify_pr formal/LinearReborrow.lean)" compiler true
expect "$(classify_pr formal/LinearForwardOrigin.lean)" compiler true
expect "$(classify_pr formal/BorrowSlots.lean)" compiler true
expect "$(classify_pr scripts/ci/lexical_scopes_gate.sh)" compiler true
expect "$(classify_pr formal/LexicalScopes.lean)" compiler true
expect "$(classify_pr scripts/ci/const_history_gate.sh)" compiler true
expect "$(classify_pr formal/ConstHistory.lean)" compiler true
expect "$(classify_pr formal/MutableFacts.lean)" compiler true
expect "$(classify_pr formal/PossibleTargets.lean)" compiler true
expect "$(classify_pr formal/LoopFacts.lean)" compiler true
expect "$(classify_pr formal/CallbackPaths.lean)" compiler true
expect "$(classify_pr formal/CallbackLocals.lean)" compiler true
expect "$(classify_pr formal/CallbackTuples.lean)" compiler true
expect "$(classify_pr formal/CallbackRecords.lean)" compiler true
expect "$(classify_pr formal/CallbackMatch.lean)" compiler true
expect "$(classify_pr formal/CallbackSums.lean)" compiler true
expect "$(classify_pr formal/VariantOwners.lean)" compiler true
expect "$(classify_pr formal/ModuleEnumOwners.lean)" compiler true
expect "$(classify_pr formal/EnumTemplateOrder.lean)" compiler true
expect "$(classify_pr formal/EnumModuleKey.lean)" compiler true
expect "$(classify_pr formal/BoundObservations.lean)" compiler true
expect "$(classify_pr formal/SampleWindow.lean)" compiler true
expect "$(classify_pr formal/SampleConsumption.lean)" compiler true
expect "$(classify_pr formal/AcquisitionIdentity.lean)" compiler true
expect "$(classify_pr formal/AcquisitionDirectory.lean)" compiler true
expect "$(classify_pr scripts/ci/evidence_clock_gate.sh)" compiler true
expect "$(classify_pr formal/EvidenceClock.lean)" compiler true
expect "$(classify_pr scripts/ci/publication_event_gate.sh)" compiler true
expect "$(classify_pr formal/PublicationEvent.lean)" compiler true
expect "$(classify_pr scripts/ci/clock_history_gate.sh)" compiler true
expect "$(classify_pr formal/ClockHistory.lean)" compiler true
expect "$(classify_pr scripts/ci/arm64_str_slice_gate.sh)" compiler true
expect "$(classify_pr scripts/ci/clock_checkpoint_gate.sh)" compiler true
expect "$(classify_pr formal/ClockCheckpoint.lean)" compiler true
expect "$(classify_pr formal/ClockReference.lean)" compiler true
expect "$(classify_pr scripts/ci/open_study_gate.sh)" compiler true
expect "$(classify_pr formal/OpenStudy.lean)" compiler true
expect "$(classify_pr scripts/ci/study_fold_gate.sh)" compiler true
expect "$(classify_pr formal/StudyFold.lean)" compiler true
expect "$(classify_pr scripts/ci/study_bootstrap_gate.sh)" compiler true
expect "$(classify_pr scripts/ci/dependent_normalization_gate.sh)" compiler true
expect "$(classify_pr formal/DependentNormalization.lean)" compiler true
expect "$(classify_pr scripts/ci/filtration_prefix_gate.sh)" compiler true
expect "$(classify_pr scripts/ci/filtration_prefix_gate.sh)" lean true
expect "$(classify_pr scripts/ci/temporal_precision_gate.sh)" compiler true
expect "$(classify_pr scripts/ci/temporal_precision_gate.sh)" lean true

lean="$(classify_pr formal/lean4/SounioGradedModal.lean)"
expect "$lean" lean true
expect "$lean" bootstrap false

# The Det.Binary32 silicon driver lives under tests/ but is run by the Lean Proofs job.
b32="$(classify_pr tests/oracles/binary32_det/x86_ftz_daz_vectors.cpp)"
expect "$b32" lean true
expect "$b32" full false
b32gate="$(classify_pr scripts/ci/binary32_det_silicon_gate.sh)"
expect "$b32gate" lean true
expect "$b32gate" full false

# The gfx1201 encoder gate needs the Madaros prebuilt: Native Linux Regressions (compiler, tests).
gfx="$(classify_pr scripts/ci/gfx1201_encoder_gate.sh tests/oracles/gfx1201/corpus.tsv)"
expect "$gfx" compiler true
expect "$gfx" tests true
expect "$gfx" full false

# The bootstrap Lean model and the Sporos semantics are Bootstrap Proofs only; the rest of
# formal/ is Lean Proofs only; the package files and the toolchain select both.
boot_lean="$(classify_pr formal/Bootstrap/X86Vm.lean formal/Sporos/DagRun.lean formal/Bootstrap/AxiomReport.lean)"
expect "$boot_lean" bootstrap true
expect "$boot_lean" lean false
expect "$boot_lean" full false
formal_top="$(classify_pr formal/ElfLinker.lean formal/AxiomReport.lean)"
expect "$formal_top" lean true
expect "$formal_top" bootstrap false
for shared in formal/lakefile.lean formal/lean-toolchain scripts/ci/lean_axiom_report.sh; do
  both="$(classify_pr "$shared")"
  expect "$both" lean true
  expect "$both" bootstrap true
done
expect "$lean" math true
expect "$lean" compiler false

# The Sporos C++ interpreter and its differential belong to the Bootstrap Proofs job.
sporos="$(classify_pr bootstrap/model/sporos_fast.cpp)"
expect "$sporos" bootstrap true
expect "$sporos" lean false
expect "$sporos" full false

# The x86 CPU differential harness belongs to the Bootstrap Proofs job.
x86diff="$(classify_pr bootstrap/model/x86diff_cpu.cpp bootstrap/model/x86int_diff_gate.sh)"
expect "$x86diff" bootstrap true
expect "$x86diff" lean false
expect "$x86diff" full false

# The bootstrap model gates belong to the Bootstrap Proofs job, not to Lean Proofs.
boot_gates="$(classify_pr bootstrap/model/tmr_fault_gate.sh bootstrap/model/x86env_diff_gate.sh bootstrap/model/x86dec_fuzz_gate.sh bootstrap/model/x86uni_diff_gate.sh bootstrap/model/x86vm_diff_gate.sh bootstrap/model/aarch64_phys_gate.sh bootstrap/model/sporos_provlen_gate.sh bootstrap/model/sporos_vm_gate.sh bootstrap/model/sporos_vm_proofs.sh bootstrap/model/tmr_burst_straddle_gate.sh bootstrap/model/root_c_seed_gate.sh)"
expect "$boot_gates" bootstrap true
expect "$boot_gates" lean false
expect "$boot_gates" full false

compiler="$(classify_pr self-hosted/compiler/main.sio)"
expect "$compiler" compiler true
expect "$compiler" sio true

# Exact SCO fixture boundary selects source-built gates, without widening every example.
sco="$(classify_pr examples/sco_corpus/v3_observe/v3_main.sio)"
expect "$sco" tests true
expect "$sco" sio true
expect "$sco" compiler false
expect "$sco" full false
sco_expected="$(classify_pr examples/sco_corpus/v3_observe/expected.txt)"
expect "$sco_expected" tests true
expect "$sco_expected" sio false
expect "$sco_expected" full false
ordinary_example="$(classify_pr examples/hello.sio)"
expect "$ordinary_example" tests false
expect "$ordinary_example" sio true
expect "$ordinary_example" full false
mq_sco="$(CI_EVENT_NAME=merge_group "$CLASSIFIER" examples/sco_corpus/strategy_probe/probe_nonassoc.sio)"
expect "$mq_sco" tests true
expect "$mq_sco" full false

unknown="$(classify_pr newly-introduced/build.graph)"

for manifest_path in eeg_temporal_manifest.tsv artifacts/research/eeg_hessian/eeg_temporal_manifest.tsv chaos_sensitivity_manifest.tsv artifacts/research/chaos/chaos_sensitivity_manifest.tsv; do
  manifest="$(classify_pr "$manifest_path")"
  expect "$manifest" full true
  expect "$manifest" compiler true
done

expect "$unknown" full true
expect "$unknown" compiler true
expect "$unknown" lean true
expect "$unknown" bootstrap true

root_build="$(classify_pr Makefile)"
expect "$root_build" full true

workflow="$(classify_pr .github/workflows/ci.yml)"
for key in docs website compiler runtime stdlib tests lean bootstrap math ontology clinical sio full; do
  expect "$workflow" "$key" true
done

non_pr="$(CI_EVENT_NAME=push $CLASSIFIER)"
expect "$non_pr" full true
expect "$non_pr" compiler true

# merge_group is diff-classified like the PR it carries (not forced full).
mq_docs="$(CI_EVENT_NAME=merge_group "$CLASSIFIER" docs/internal/concepts/README.md)"
expect "$mq_docs" docs true
expect "$mq_docs" compiler false
expect "$mq_docs" full false
mq_compiler="$(CI_EVENT_NAME=merge_group "$CLASSIFIER" self-hosted/ir/opt_cleanup.sio)"
expect "$mq_compiler" compiler true
mq_workflow="$(CI_EVENT_NAME=merge_group "$CLASSIFIER" .github/workflows/ci.yml)"
expect "$mq_workflow" full true
# ...and refuses a merge group with no base, instead of an all-false matrix.
if (cd "$ROOT_DIR" && CI_EVENT_NAME=merge_group CI_BASE_SHA= "$CLASSIFIER" >/dev/null 2>&1); then
  echo "impact-ci-selftest: classifier accepted a merge_group with no base SHA" >&2
  exit 1
fi

# A failed `git diff` used to be invisible through process substitution:
# paths=(), every output false, exit 0 -- a run downstream reads identically
# to "no jobs needed" (silent skip of the whole matrix). Same for an empty
# PR diff. Both must now refuse. Regression guards for the diff-status
# capture in classify_ci_impact.sh.
if (cd "$ROOT_DIR" && CI_EVENT_NAME=pull_request \
      CI_BASE_SHA=0000000000000000000000000000000000000000 \
      CI_HEAD_SHA=HEAD "$CLASSIFIER" >/dev/null 2>&1); then
  echo "impact-ci-selftest: classifier accepted a failing git diff (all-false matrix, exit 0)" >&2
  exit 1
fi
if (cd "$ROOT_DIR" && CI_EVENT_NAME=pull_request \
      CI_BASE_SHA=HEAD CI_HEAD_SHA=HEAD "$CLASSIFIER" >/dev/null 2>&1); then
  echo "impact-ci-selftest: classifier accepted an empty PR diff (every job would silently skip)" >&2
  exit 1
fi
# Positive control: the guards must not over-fire -- a real, non-empty diff
# still classifies through the guarded path.
root_commit="$(cd "$ROOT_DIR" && git rev-list --max-parents=0 HEAD | tail -1)"
live="$(cd "$ROOT_DIR" && CI_EVENT_NAME=pull_request \
      CI_BASE_SHA="$root_commit" CI_HEAD_SHA=HEAD "$CLASSIFIER")"
expect "$live" full true

# Out-of-date PR (with strict branch-up-to-date off) and its merge_group entry:
# main advancing with a compiler change must not leak into a docs-only PR's
# diff classification, and merge_group classifies merge(main_now, pr_head).
mq_diff_dir="$(mktemp -d)"
(
  set -e
  cd "$mq_diff_dir"
  G=(-c user.name=t -c user.email=t@t)
  git init -q -b main .
  mkdir -p self-hosted docs
  echo 'fn main() {}' >self-hosted/c.sio
  echo 'doc v1' >docs/d.md
  git add -A; git "${G[@]}" commit -q -m base
  base=$(git rev-parse HEAD)
  git checkout -q -b pr "$base"
  echo 'doc v2' >docs/d.md
  git add -A; git "${G[@]}" commit -q -m pr-docs
  pr_head=$(git rev-parse HEAD)
  git checkout -q main
  echo 'fn main() { 1 }' >self-hosted/c.sio
  git add -A; git "${G[@]}" commit -q -m main-compiler
  main_now=$(git rev-parse HEAD)
  pr_out="$(CI_EVENT_NAME=pull_request CI_BASE_SHA="$main_now" CI_HEAD_SHA="$pr_head" CI_REUSE_DISABLE=1 "$CLASSIFIER")"
  expect "$pr_out" docs true
  expect "$pr_out" compiler false
  expect "$pr_out" policy_compiler false
  expect "$pr_out" full false
  git checkout -q --detach "$main_now"
  git "${G[@]}" merge -q --no-ff -m "Merge queue" "$pr_head"
  mq_head=$(git rev-parse HEAD)
  mq_out="$(CI_EVENT_NAME=merge_group CI_BASE_SHA="$main_now" CI_HEAD_SHA="$mq_head" "$CLASSIFIER")"
  expect "$mq_out" docs true
  expect "$mq_out" compiler false
  expect "$mq_out" policy_compiler false
  expect "$mq_out" full false
)
rm -rf "$mq_diff_dir"

# Optional shell-only boundary leaves the default evaluator tests intact.
if [[ "${1:-}" == "--classifier-only" ]]; then
  echo "impact-ci-selftest: classifier controls PASS"
  exit 0
fi

# Derive one needs-fixture from another by replacing a job's result.
#
# This used to be done with `${var/pattern/replacement}`, which bash terminates
# at the first unescaped `}` -- and every pattern here contains one, inside
# {"result":"..."}. The substitution matched a prefix and produced malformed
# JSON, so two of the negative controls below ("decision accepted failed
# contracts", "decision accepted failed selected Madaros witness gate") were
# passing because the evaluator crashed on a JSON parse error, NOT because it
# rejected the failed job. They would have kept passing if the evaluator had
# stopped checking those jobs entirely.
#
# `sed` has no such brace rule. The JSON validity assertion is what stops the
# class from coming back silently: a fixture that stops being a fixture must
# fail loudly here rather than counting as a rejection downstream.
json_sub() {
  local subject="$1" from="$2" to="$3" out
  out="$(printf '%s' "$subject" | sed "s|${from}|${to}|")"
  if [[ "$out" == "$subject" ]]; then
    echo "impact-ci-selftest: fixture substitution matched nothing: $from" >&2
    exit 1
  fi
  printf '%s' "$out" | python3 -c 'import json,sys; json.load(sys.stdin)' || {
    echo "impact-ci-selftest: fixture substitution produced malformed JSON: $from" >&2
    exit 1
  }
  printf '%s' "$out"
}

good_needs='{"impact":{"outputs":{"compiler":"false","runtime":"false","stdlib":"false","tests":"false","sio":"false","lean":"false","website":"false","full":"false"}},"information-recovery":{"result":"success"},"contracts":{"result":"success"},"fast-checks":{"result":"success"},"gen2-merge-lane-gate":{"result":"success"},"native-selfhost-linux-x86_64":{"result":"skipped"},"native-linux-regressions":{"result":"skipped"},"source-bootstrap-selfhost-linux-x86_64":{"result":"skipped"},"source-bootstrap-regressions":{"result":"skipped"},"scientific-reference-controls":{"result":"skipped"},"epistemic-current-source":{"result":"skipped"},"current-source-madaros":{"result":"skipped"},"sco-current-source":{"result":"skipped"},"madaros-current-source-deref-f64":{"result":"skipped"},"native-selfhost-macos-arm64":{"result":"skipped"},"full-test-suite":{"result":"skipped"},"madaros-witness-gate":{"result":"skipped"},"madaros-corpus-regression":{"result":"skipped"},"gate-wave-0":{"result":"skipped"},"sounio-lint":{"result":"skipped"},"lean-proofs":{"result":"skipped"},"bootstrap-proofs":{"result":"skipped"},"website":{"result":"skipped"},"r6-corpus-sweep":{"result":"skipped"},"slow-lane":{"result":"skipped"}}'
# Both nightly signals pinned, like every other check below: a skipped
# r6-corpus-sweep is only correct off the nightly cadence, and
# is_nightly() (evaluate_ci_decision.py) treats GITHUB_EVENT_NAME=schedule and
# NIGHTLY_INPUT=true as independent triggers -- pinning only one still lets a
# caller whose environment happens to carry the other flip this fixture to the
# same false failure. Left fully ambient, this fixture inherited whatever
# invoked the selftest -- on a real `schedule` run that's GITHUB_EVENT_NAME, and
# this "should PASS" fixture failed for a reason that had nothing to do with
# what it tests. Confirmed 8/8 for 2026-09-14..21: every scheduled run failed
# here, before any real job ran, and r6-corpus-sweep never executed on cadence
# in that whole window. Same fix at compiler_green_needs below (same shape).
NEEDS_JSON="$good_needs" GITHUB_EVENT_NAME=push NIGHTLY_INPUT=false python3 "$DECISION" | grep -Fq CI_DECISION_PASS

for status in failure cancelled skipped; do
  replacement=$(printf '"information-recovery":{"result":"%s"}' "$status")
  recovery_needs="$(json_sub "$good_needs" '"information-recovery":{"result":"success"}' "$replacement")"
  if message=$(NEEDS_JSON="$recovery_needs" GITHUB_EVENT_NAME=push NIGHTLY_INPUT=false python3 "$DECISION" 2>&1); then
    echo "impact-ci-selftest: decision accepted information-recovery result $status" >&2
    exit 1
  fi
  grep -Fxq "CI_DECISION_FAIL: selected job information-recovery ended as $status" <<< "$message"
done

bad_needs="$(json_sub "$good_needs" '"contracts":{"result":"success"}' '"contracts":{"result":"failure"}')"
if NEEDS_JSON="$bad_needs" python3 "$DECISION" >/dev/null 2>&1; then
  echo "impact-ci-selftest: decision accepted failed contracts" >&2
  exit 1
fi

# Bootstrap Proofs is selected by the bootstrap key alone: it must pass when selected,
# and a failure of it must fail the decision even when Lean Proofs is not selected.
boot_sel="$(json_sub "$good_needs" '"lean":"false"' '"lean":"false","bootstrap":"true"')"
boot_ok="$(json_sub "$boot_sel" '"bootstrap-proofs":{"result":"skipped"}' '"bootstrap-proofs":{"result":"success"}')"
NEEDS_JSON="$boot_ok" GITHUB_EVENT_NAME=push NIGHTLY_INPUT=false python3 "$DECISION" | grep -Fq CI_DECISION_PASS
boot_bad="$(json_sub "$boot_sel" '"bootstrap-proofs":{"result":"skipped"}' '"bootstrap-proofs":{"result":"failure"}')"
if NEEDS_JSON="$boot_bad" GITHUB_EVENT_NAME=push NIGHTLY_INPUT=false python3 "$DECISION" >/dev/null 2>&1; then
  echo "impact-ci-selftest: decision accepted a failed Bootstrap Proofs job" >&2
  exit 1
fi
if NEEDS_JSON="$boot_sel" GITHUB_EVENT_NAME=push NIGHTLY_INPUT=false python3 "$DECISION" >/dev/null 2>&1; then
  echo "impact-ci-selftest: decision accepted a selected Bootstrap Proofs job that was skipped" >&2
  exit 1
fi

compiler_needs='{"impact":{"outputs":{"compiler":"true","runtime":"false","stdlib":"false","tests":"false","sio":"true","lean":"false","website":"false","full":"false"}},"information-recovery":{"result":"success"},"contracts":{"result":"success"},"fast-checks":{"result":"success"},"gen2-merge-lane-gate":{"result":"success"},"native-selfhost-linux-x86_64":{"result":"success"},"native-linux-regressions":{"result":"success"},"source-bootstrap-selfhost-linux-x86_64":{"result":"success"},"source-bootstrap-regressions":{"result":"success"},"scientific-reference-controls":{"result":"success"},"epistemic-current-source":{"result":"success"},"current-source-madaros":{"result":"success"},"sco-current-source":{"result":"success"},"madaros-current-source-deref-f64":{"result":"failure"},"native-selfhost-macos-arm64":{"result":"success"},"full-test-suite":{"result":"success"},"madaros-witness-gate":{"result":"success"},"madaros-corpus-regression":{"result":"success"},"gate-wave-0":{"result":"success"},"sounio-lint":{"result":"success"},"lean-proofs":{"result":"skipped"},"bootstrap-proofs":{"result":"skipped"},"website":{"result":"skipped"},"r6-corpus-sweep":{"result":"skipped"},"slow-lane":{"result":"skipped"}}'
if NEEDS_JSON="$compiler_needs" python3 "$DECISION" >/dev/null 2>&1; then
  echo "impact-ci-selftest: decision accepted failed current-source Madaros gate" >&2
  exit 1
fi
compiler_green_needs="${compiler_needs/\"failure\"/\"success\"}"
# Same unpinned-event hazard as good_needs above (r6-corpus-sweep is skipped
# here too) -- both nightly signals pinned, not just GITHUB_EVENT_NAME.
NEEDS_JSON="$compiler_green_needs" GITHUB_EVENT_NAME=push NIGHTLY_INPUT=false python3 "$DECISION" | grep -Fq CI_DECISION_PASS
# ADR-027 §1: fast-checks is selected on every event; a red one fails the verdict.
fast_failed_needs="$(json_sub "$good_needs" '"fast-checks":{"result":"success"}' '"fast-checks":{"result":"failure"}')"
if NEEDS_JSON="$fast_failed_needs" GITHUB_EVENT_NAME=push NIGHTLY_INPUT=false python3 "$DECISION" >/dev/null 2>&1; then
  echo "impact-ci-selftest: decision accepted failed fast-checks" >&2
  exit 1
fi
# ADR-027 §3: macOS arm64 is event-selected. On a pull request `skipped` is
# the correct outcome even when the compiler changed; in the merge group and
# on main the same `skipped` is a failure, because the lane was selected.
mac_skipped_needs="$(json_sub "$compiler_green_needs" '"native-selfhost-macos-arm64":{"result":"success"}' '"native-selfhost-macos-arm64":{"result":"skipped"}')"
NEEDS_JSON="$mac_skipped_needs" GITHUB_EVENT_NAME=pull_request NIGHTLY_INPUT=false python3 "$DECISION" | grep -Fq CI_DECISION_PASS
for mac_event in merge_group push; do
  if NEEDS_JSON="$mac_skipped_needs" GITHUB_EVENT_NAME="$mac_event" NIGHTLY_INPUT=false python3 "$DECISION" >/dev/null 2>&1; then
    echo "impact-ci-selftest: decision accepted skipped macOS arm64 lane on $mac_event" >&2
    exit 1
  fi
done
witness_failed_needs="$(json_sub "$compiler_green_needs" '"madaros-witness-gate":{"result":"success"}' '"madaros-witness-gate":{"result":"failure"}')"
if NEEDS_JSON="$witness_failed_needs" python3 "$DECISION" >/dev/null 2>&1; then
  echo "impact-ci-selftest: decision accepted failed selected Madaros witness gate" >&2
  exit 1
fi
corpus_failed_needs="$(json_sub "$compiler_green_needs" '"madaros-corpus-regression":{"result":"success"}' '"madaros-corpus-regression":{"result":"failure"}')"
if NEEDS_JSON="$corpus_failed_needs" python3 "$DECISION" >/dev/null 2>&1; then
  echo "impact-ci-selftest: decision accepted failed selected Madaros corpus regression" >&2
  exit 1
fi

# r6-corpus-sweep is the one job selected by the EVENT rather than by impact
# classification: nightly-only, so `skipped` is the correct outcome on a pull
# request and a non-evaluation on a scheduled run. Isolating it into its own job
# (#2392) fixed a timeout there skipping the ~66 gates that followed it inside
# Contracts, but left it out of both ci-decision's needs and the evaluator, so a
# red R6 stopped reaching the verdict at all. The needs/evaluator consistency
# check below cannot catch that on its own -- absent from both sides, the two
# still agree. These four cases are what notices.
r6_skipped="$good_needs"
# Two nightly-only jobs are now selected together under is_nightly(): a fixture
# asserted PASS on a schedule event must resolve BOTH, or it fails for the
# other one's sake, not the one this fixture is naming.
r6_green="$(json_sub "$good_needs" '"r6-corpus-sweep":{"result":"skipped"}' '"r6-corpus-sweep":{"result":"success"}')"
r6_green="$(json_sub "$r6_green" '"slow-lane":{"result":"skipped"}' '"slow-lane":{"result":"success"}')"
r6_red="$(json_sub "$good_needs" '"r6-corpus-sweep":{"result":"skipped"}' '"r6-corpus-sweep":{"result":"failure"}')"

# On a scheduled run, a skipped R6 is a required gate that never ran.
if NEEDS_JSON="$r6_skipped" GITHUB_EVENT_NAME=schedule python3 "$DECISION" >/dev/null 2>&1; then
  echo "impact-ci-selftest: decision accepted a skipped R6 on a nightly run" >&2
  exit 1
fi
# On a scheduled run with R6 green, the decision passes.
NEEDS_JSON="$r6_green" GITHUB_EVENT_NAME=schedule python3 "$DECISION" | grep -Fq CI_DECISION_PASS
# On a pull request, a skipped R6 is correct and must not fail the decision.
# NIGHTLY_INPUT pinned too, same hazard as good_needs/compiler_green_needs above
# (is_nightly() ORs it with GITHUB_EVENT_NAME==schedule; an ambient NIGHTLY_INPUT=true
# left this "must PASS" case failing the same way, caught by testing the pinned
# fixtures above under every ambient combination, not just the two the fix started with).
NEEDS_JSON="$r6_skipped" GITHUB_EVENT_NAME=pull_request NIGHTLY_INPUT=false python3 "$DECISION" | grep -Fq CI_DECISION_PASS
# A red R6 fails the decision whatever the event: it ran and it failed.
if NEEDS_JSON="$r6_red" GITHUB_EVENT_NAME=pull_request python3 "$DECISION" >/dev/null 2>&1; then
  echo "impact-ci-selftest: decision accepted a failed R6" >&2
  exit 1
fi
# workflow_dispatch follows the `nightly` input, mirroring the job's own `if:`.
if NEEDS_JSON="$r6_skipped" GITHUB_EVENT_NAME=workflow_dispatch NIGHTLY_INPUT=true \
     python3 "$DECISION" >/dev/null 2>&1; then
  echo "impact-ci-selftest: decision accepted a skipped R6 on an explicit nightly dispatch" >&2
  exit 1
fi
NEEDS_JSON="$r6_skipped" GITHUB_EVENT_NAME=workflow_dispatch NIGHTLY_INPUT=false \
  python3 "$DECISION" | grep -Fq CI_DECISION_PASS

# slow-lane mirrors r6-corpus-sweep exactly: nightly-only, selected by the
# EVENT rather than by impact classification. Same four cases, same reason
# (#2392's own lesson -- absent from both needs and evaluator still "agrees").
slow_skipped="$good_needs"
slow_green="$(json_sub "$good_needs" '"slow-lane":{"result":"skipped"}' '"slow-lane":{"result":"success"}')"
slow_green="$(json_sub "$slow_green" '"r6-corpus-sweep":{"result":"skipped"}' '"r6-corpus-sweep":{"result":"success"}')"
slow_red="$(json_sub "$good_needs" '"slow-lane":{"result":"skipped"}' '"slow-lane":{"result":"failure"}')"

if NEEDS_JSON="$slow_skipped" GITHUB_EVENT_NAME=schedule python3 "$DECISION" >/dev/null 2>&1; then
  echo "impact-ci-selftest: decision accepted a skipped slow-lane on a nightly run" >&2
  exit 1
fi
NEEDS_JSON="$slow_green" GITHUB_EVENT_NAME=schedule python3 "$DECISION" | grep -Fq CI_DECISION_PASS
# NIGHTLY_INPUT pinned, same hazard as the r6-corpus-sweep equivalent above:
# is_nightly() ORs it with GITHUB_EVENT_NAME==schedule, so an ambient
# NIGHTLY_INPUT=true left this "must PASS on pull_request" case failing
# ("selected job slow-lane ended as skipped") for a reason unrelated to what
# it tests -- caught while merging the fix that added this NIGHTLY_INPUT
# hazard class in the first place.
NEEDS_JSON="$slow_skipped" GITHUB_EVENT_NAME=pull_request NIGHTLY_INPUT=false python3 "$DECISION" | grep -Fq CI_DECISION_PASS
if NEEDS_JSON="$slow_red" GITHUB_EVENT_NAME=pull_request python3 "$DECISION" >/dev/null 2>&1; then
  echo "impact-ci-selftest: decision accepted a failed slow-lane" >&2
  exit 1
fi
if NEEDS_JSON="$slow_skipped" GITHUB_EVENT_NAME=workflow_dispatch NIGHTLY_INPUT=true \
     python3 "$DECISION" >/dev/null 2>&1; then
  echo "impact-ci-selftest: decision accepted a skipped slow-lane on an explicit nightly dispatch" >&2
  exit 1
fi
NEEDS_JSON="$slow_skipped" GITHUB_EVENT_NAME=workflow_dispatch NIGHTLY_INPUT=false \
  python3 "$DECISION" | grep -Fq CI_DECISION_PASS

node "$ROOT_DIR/scripts/ci/ci_decision_contract.mjs" "$ROOT_DIR" --selftest

stdlib_needs='{"impact":{"outputs":{"compiler":"false","runtime":"false","stdlib":"true","tests":"false","sio":"true","lean":"false","website":"false","full":"false"}},"information-recovery":{"result":"success"},"contracts":{"result":"success"},"fast-checks":{"result":"success"},"gen2-merge-lane-gate":{"result":"success"},"native-selfhost-linux-x86_64":{"result":"skipped"},"native-linux-regressions":{"result":"skipped"},"source-bootstrap-selfhost-linux-x86_64":{"result":"skipped"},"source-bootstrap-regressions":{"result":"skipped"},"scientific-reference-controls":{"result":"skipped"},"epistemic-current-source":{"result":"skipped"},"current-source-madaros":{"result":"skipped"},"sco-current-source":{"result":"skipped"},"madaros-current-source-deref-f64":{"result":"skipped"},"native-selfhost-macos-arm64":{"result":"skipped"},"full-test-suite":{"result":"skipped"},"madaros-witness-gate":{"result":"success"},"madaros-corpus-regression":{"result":"success"},"sounio-lint":{"result":"success"},"lean-proofs":{"result":"skipped"},"bootstrap-proofs":{"result":"skipped"},"website":{"result":"skipped"},"r6-corpus-sweep":{"result":"skipped"},"slow-lane":{"result":"skipped"}}'
if NEEDS_JSON="$stdlib_needs" python3 "$DECISION" >/dev/null 2>&1; then
  echo "impact-ci-selftest: decision accepted stdlib suite without native compiler/full suite" >&2
  exit 1
fi

echo 'IMPACT_CI_SELFTEST_PASS'

# Newly selected producer and SCO controls must fail closed independently.
for new_job in epistemic-current-source current-source-madaros sco-current-source scientific-reference-controls native-linux-regressions source-bootstrap-regressions; do
  for state in failure cancelled skipped missing; do
    bad=$(jq --arg job "$new_job" --arg state "$state" '.[$job].result=$state' <<< "$compiler_needs")
    # Clear the original f64 negative so only the new job can cause rejection.
    bad=$(jq '.["madaros-current-source-deref-f64"].result="success"' <<< "$bad")
    if NEEDS_JSON="$bad" GITHUB_EVENT_NAME=push NIGHTLY_INPUT=false python3 "$DECISION" >/dev/null 2>&1; then
      echo "decision accepted selected $new_job as $state" >&2; exit 1
    fi
  done
done
node "$ROOT_DIR/scripts/ci/current_source_ci_contract.mjs" "$ROOT_DIR" --selftest
# Fail before a fixed-point alert can turn an artifact setup failure into a
# compiler regression. Observe the preparation step following receipt verification.
if ! awk '
  /^  madaros-current-source-deref-f64:$/ { in_job=1; next }
  /^  [^ ]/ { in_job=0 }
  in_job && /^      compiler_reached: / { output=($0 == "      compiler_reached: ${{ steps.prepared-compiler.outcome == \047success\047 }}") }
  in_job && $0 == "      - uses: ./.github/actions/current-source-madaros" { receipt=NR }
  in_job && $0 == "      - name: Prepare verified compiler for current-source f64 gates" {
    if (getline > 0 && $0 == "        id: prepared-compiler") prepared=NR
  }
  END { exit !(output && receipt && prepared > receipt) }
' "$ROOT_DIR/.github/workflows/ci.yml"; then
  echo 'fixed-point alert must follow receipt verification and compiler preparation' >&2
  exit 1
fi

# Positive stdlib-only control prevents unrelated missing jobs masking a failure.
stdlib_green=$(jq '.impact.outputs.compiler="false"|.impact.outputs.stdlib="true"' <<< "$compiler_green_needs")
NEEDS_JSON="$stdlib_green" GITHUB_EVENT_NAME=push NIGHTLY_INPUT=false python3 "$DECISION" | grep -Fq CI_DECISION_PASS
for job in epistemic-current-source current-source-madaros sco-current-source madaros-current-source-deref-f64; do
  bad=$(jq --arg job "$job" '.[$job].result="skipped"' <<< "$stdlib_green")
  if NEEDS_JSON="$bad" GITHUB_EVENT_NAME=push NIGHTLY_INPUT=false python3 "$DECISION" >/dev/null 2>&1; then
    echo "decision accepted skipped stdlib-selected $job" >&2; exit 1
  fi
done

node "$ROOT_DIR/scripts/ci/deep_science_partition_contract.mjs" "$ROOT_DIR" --selftest

# Reuse of an earlier green head (ci_reuse_green_ancestor.sh, decision
# 2026-11-26). A scratch repository reproduces the livelock: H0 changes the
# compiler and is green; main then gains website and changelog commits that are
# merged in. CI_REUSE_GREEN_SHAS stands in for the GitHub API.
reuse_dir="$(mktemp -d)"
trap 'rm -rf "$reuse_dir"' EXIT
(
  set -e
  cd "$reuse_dir"
  G=(-c user.name=t -c user.email=t@t)
  git init -q -b main .
  mkdir -p self-hosted website stdlib changelog.d
  echo a >self-hosted/c.sio; echo w >website/i.html; echo s >stdlib/s.sio
  git add -A; git "${G[@]}" commit -q -m base
  base=$(git rev-parse HEAD)
  git checkout -q -b pr
  echo b >self-hosted/c.sio; echo f >changelog.d/pr.fixed.md
  git add -A; git "${G[@]}" commit -q -m h0
  h0=$(git rev-parse HEAD)
  git checkout -q main
  mkdir -p changelog.d; echo w2 >website/i.html; echo m >changelog.d/site.internal.md
  git add -A; git "${G[@]}" commit -q -m site1
  git checkout -q pr; git "${G[@]}" merge -q --no-edit main
  h1=$(git rev-parse HEAD)
  git checkout -q main
  echo w3 >website/i.html; git "${G[@]}" commit -q -am site2
  git checkout -q pr; git "${G[@]}" merge -q --no-edit main
  h2=$(git rev-parse HEAD)
  main2=$(git rev-parse main)
  run() { CI_EVENT_NAME=pull_request CI_BASE_SHA="$main2" CI_HEAD_SHA="$1" CI_TESTED_SHA="$1" "$CLASSIFIER" 2>/dev/null; }
  ALL="docs,website,compiler,runtime,stdlib,tests,lean,bootstrap,math,ontology,clinical,sio,full"
  # 1. H1 green, HEAD = H1 + website: reuse H1, compiler not selected.
  out="$(CI_REUSE_GREEN_SHAS="$h1:$ALL" run "$h2")"
  expect "$out" reused_from "$h1"; expect "$out" compiler false; expect "$out" website true
  # 2. H1's run was cancelled, H0 green: the search continues to H0.
  out="$(CI_REUSE_GREEN_SHAS="$h0:$ALL" run "$h2")"
  expect "$out" reused_from "$h0"; expect "$out" compiler false; expect "$out" website true
  # 3. Nothing green: full classification, compiler selected.
  out="$(CI_REUSE_GREEN_SHAS="" run "$h2")"
  expect "$out" reused_from ""; expect "$out" compiler true
  # 4. Disabled: full classification even with a green ancestor.
  out="$(CI_REUSE_DISABLE=1 CI_REUSE_GREEN_SHAS="$h1:$ALL" run "$h2")"
  expect "$out" reused_from ""; expect "$out" compiler true
  # 5. A stdlib change in the delta disqualifies every candidate.
  echo s2 >stdlib/s.sio; git "${G[@]}" commit -q -am stdlib
  h3=$(git rev-parse HEAD)
  out="$(CI_REUSE_GREEN_SHAS="$h1:$ALL $h2:$ALL" run "$h3")"
  expect "$out" reused_from ""; expect "$out" compiler true; expect "$out" stdlib true
  # 6. Deleting the PR's own changelog fragment in the delta disqualifies it.
  git reset -q --hard "$h2"; git rm -q changelog.d/pr.fixed.md; git "${G[@]}" commit -q -m drop
  h4=$(git rev-parse HEAD)
  out="$(CI_REUSE_GREEN_SHAS="$h2:$ALL" run "$h4")"
  expect "$out" reused_from ""; expect "$out" compiler true
  # 7. A workflow change in the delta disqualifies it.
  git reset -q --hard "$h2"; mkdir -p .github/workflows; echo x >.github/workflows/ci.yml
  git add -A; git "${G[@]}" commit -q -m wf
  h5=$(git rev-parse HEAD)
  out="$(CI_REUSE_GREEN_SHAS="$h2:$ALL" run "$h5")"
  expect "$out" reused_from ""; expect "$out" full true
  # 1b. Policy outputs keep the full classification under reuse.
  out="$(CI_REUSE_GREEN_SHAS="$h1:$ALL" run "$h2")"
  expect "$out" policy_compiler true; expect "$out" compiler false
  # 8. Coverage: H1 green but its own run selected only docs/website (a stacked
  #    base already held the compiler change): it cannot cover HEAD.
  out="$(CI_REUSE_GREEN_SHAS="$h1:docs,website" run "$h2")"
  expect "$out" reused_from ""; expect "$out" compiler true
  # 9. A hand edit of CHANGELOG.md in the delta never qualifies, and the policy
  #    flags still see the compiler change.
  git reset -q --hard "$h2"; echo hand >CHANGELOG.md; git add -A; git "${G[@]}" commit -q -m hand
  h6=$(git rev-parse HEAD)
  out="$(CI_REUSE_GREEN_SHAS="$h2:$ALL" run "$h6")"
  expect "$out" reused_from ""; expect "$out" policy_compiler true
  echo "IMPACT_REUSE_SELFTEST_PASS controls=10"
)

# Effective tested inputs (review of #3751). R's run tested the synthetic merge of
# R into the base of that moment. A compiler change B on that base, which main
# later reverts, is absent from raw R..HEAD but present in what R's run tested.
reuse_dir2="$(mktemp -d)"
trap 'rm -rf "$reuse_dir" "$reuse_dir2"' EXIT
(
  set -e
  cd "$reuse_dir2"
  G=(-c user.name=t -c user.email=t@t)
  ALL="docs,website,compiler,runtime,stdlib,tests,lean,bootstrap,math,ontology,clinical,sio,full"
  git init -q -b main .
  mkdir -p self-hosted website
  echo a >self-hosted/a.sio; echo w >website/i.html
  git add -A; git "${G[@]}" commit -q -m base
  git checkout -q -b pr
  echo a2 >self-hosted/a.sio; git "${G[@]}" commit -q -am "R: change A"
  r=$(git rev-parse HEAD)
  git checkout -q main
  echo b >self-hosted/b.sio; git add -A; git "${G[@]}" commit -q -m "main: add B"
  main_b=$(git rev-parse HEAD)
  git rm -q self-hosted/b.sio; git "${G[@]}" commit -q -m "main: revert B"
  echo w2 >website/i.html; git "${G[@]}" commit -q -am "main: website"
  git checkout -q pr; git "${G[@]}" merge -q --no-edit main
  h=$(git rev-parse HEAD); main_now=$(git rev-parse main)
  run() { CI_EVENT_NAME=pull_request CI_BASE_SHA="$main_now" CI_HEAD_SHA="$h" CI_TESTED_SHA="$h" "$CLASSIFIER" 2>/dev/null; }
  # The raw delta R..H is website-only, as the counterexample says.
  [[ "$(git diff --name-only "$r" "$h")" == "website/i.html" ]] || { echo "impact-ci-selftest: counterexample setup" >&2; exit 1; }
  # 11. R's run tested merge(R, main_b), which held B: refused.
  out="$(CI_REUSE_GREEN_SHAS="$r:$ALL@$main_b" run)"
  expect "$out" reused_from ""; expect "$out" compiler true
  # 12. R's run tested R on the original base (no B): reused.
  out="$(CI_REUSE_GREEN_SHAS="$r:$ALL@$(git rev-parse main~3)" run)"
  expect "$out" reused_from "$r"; expect "$out" compiler false; expect "$out" policy_compiler true
  # 13. A refused candidate says why on stderr, which the Impact log keeps.
  why="$(CI_REUSE_GREEN_SHAS="$r:$ALL@$main_b" CI_EVENT_NAME=pull_request CI_BASE_SHA="$main_now" \
      CI_HEAD_SHA="$h" CI_TESTED_SHA="$h" "$CLASSIFIER" 2>&1 >/dev/null)"
  [[ "$why" == *"ci-reuse: skip ${r:0:10}: its tested tree differs"* ]] \
    || { echo "impact-ci-selftest: control 13: no skip reason for ${r:0:10}: $why" >&2; exit 1; }
  echo "IMPACT_REUSE_TESTED_TREE_SELFTEST_PASS controls=3"
)

# The API leg itself (review of #3753), through a stub `gh` on PATH. The stub
# ignores --jq and answers each endpoint with what the real filter would print.
# STUB_RUNS is the runs-query output ("<id> <prs>" lines); STUB_FAIL=runs makes
# that call exit 1. Every refusal must say why, and none may reuse a verdict.
reuse_dir3="$(mktemp -d)"
trap 'rm -rf "$reuse_dir" "$reuse_dir2" "$reuse_dir3"' EXIT
(
  set -e
  cd "$reuse_dir3"
  G=(-c user.name=t -c user.email=t@t)
  mkdir -p bin repo
  cat >bin/gh <<'STUB'
#!/usr/bin/env bash
url="$2"
case "$url" in
  *"/actions/runs?"*)
    [[ "${STUB_FAIL:-}" == runs ]] && { echo "HTTP 403: Resource not accessible by integration" >&2; exit 1; }
    printf '%s\n' "${STUB_RUNS:-}" | sed '/^$/d' ;;
  *"/jobs?"*) echo 77 ;;
  *"/actions/jobs/77/logs") cat "$STUB_LOG" ;;
  *) exit 1 ;;
esac
STUB
  chmod +x bin/gh
  cd repo
  git init -q -b main .
  mkdir -p self-hosted docs; echo a >self-hosted/a.sio
  git add -A; git "${G[@]}" commit -q -m base
  base=$(git rev-parse HEAD)
  git checkout -q -b pr
  echo a2 >self-hosted/a.sio; git "${G[@]}" commit -q -am "R"
  r=$(git rev-parse HEAD)
  echo d >docs/n.md; git add -A; git "${G[@]}" commit -q -m "H: docs only"
  h=$(git rev-parse HEAD)
  log="$reuse_dir3/impact.log"
  { echo "2026-11-27T00:00:00.0Z HEAD is now at 1234567 Merge $r into $base"
    for k in docs website compiler runtime stdlib tests lean bootstrap math ontology clinical sio full; do
      echo "2026-11-27T00:00:00.0Z $k=true"; done
    echo "2026-11-27T00:00:00.0Z reused_from="; } >"$log"
  sel() {  # sel -> "<stdout>|<stderr>"
    local o e
    e="$( { o="$(PATH="$reuse_dir3/bin:$PATH" GITHUB_REPOSITORY=o/r CI_PR_NUMBER=42 STUB_LOG="$log" \
        CI_HEAD_SHA="$h" CI_REUSE_REQUIRED="compiler docs" \
        bash "$ROOT_DIR/scripts/ci/ci_reuse_green_ancestor.sh")"; printf '%s' "$o" >"$reuse_dir3/out"; } 2>&1 )"
    printf '%s|%s' "$(cat "$reuse_dir3/out")" "$e"
  }
  want() {  # want <control> <stdout> <stderr substring>
    local got; got="$(STUB_RUNS="$STUB_RUNS" STUB_FAIL="${STUB_FAIL:-}" sel)"
    [[ "${got%%|*}" == "$2" && "${got#*|}" == *"$3"* ]] \
      || { echo "impact-ci-selftest: control $1: got stdout='${got%%|*}' stderr='${got#*|}'" >&2; exit 1; }
  }
  # 14. A green run exists but does not list this PR: refused, and named so.
  STUB_RUNS="900 " want 14 "" "green run(s) 900[prs=none] do not list PR 42"
  # 15. The runs call fails: refused, with the API's own error text.
  STUB_RUNS="" STUB_FAIL=runs want 15 "" "runs query failed: HTTP 403"
  # 16. No green run at all: refused, with a different reason than 14.
  STUB_RUNS="" want 16 "" "no successful pull_request run of ci.yml for this head"
  # 17. Every predicate holds through the API leg: R is reused.
  STUB_RUNS="$(printf '900 7\n901 42')" want 17 "$r" ""
  echo "IMPACT_REUSE_API_SELFTEST_PASS controls=4"
)
