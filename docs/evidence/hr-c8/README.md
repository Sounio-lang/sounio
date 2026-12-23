<!-- docs:meta
topic_id: repo.docs.evidence.hr-c8.readme
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.evidence.hr-c8.readme
-->

# HR-C.8 integration review

The [review on #4014](https://github.com/Sounio-lang/sounio/pull/4014#issuecomment-7936003284)
targets `ff9d63f077`. The HR train owns the corrections. Merge `7bff9ef6b3`
includes main through `d68311be93` (seven MCP and changelog paths).
The [HR-C.6 path map](../hr-c6/review.tsv) still describes its original
revision. This review adds the changes since then, including the inherited
checker, parser and lowering behavior and the tests below.

## Review findings

* **HR-I1, #3940 B1 and #3950 B1/B2.** The old executable returned 1
  on the first assertion in the [admission test](../../../tests/run-pass/hr_c8_statistical_admission.sio).
  With unit uncertainties, covariance −2 produced a negative raw variance
  that was clipped to zero. The corrected path refuses invalid covariance,
  dimensions, uncertainty or budget. A day with invalid inputs invalidates
  the ranking (`best_day = -1`, `horizon = 0`). An ordinary over-budget
  decision still has a meaningful bound. The score change measures a
  change in a Cantelli bound at fixed sensitivities. It does not estimate
  clinical benefit. GLS uses finite symmetric matrices with positive
  leading minors and checks the observed cut even for ancillary-only
  events. The numerical test covers singular two-input covariance at the
  valid boundary, an indefinite matrix, asymmetry, NaN, infinity and
  feasible and infeasible ancillary cuts. Floating-point admission is
  subject to rounding and the existing inversion tolerance.
* **HR-I2, #3952 B5 and #3960 B1.** The earlier Gen1 accepted the
  [contrast](../../../tests/compile-fail/hr_c8_e361_unchecked_contrast.sio),
  [unrelated drop](../../../tests/compile-fail/hr_c8_e361_unrelated_drop.sio),
  [literal](../../../tests/compile-fail/hr_c8_e379_literal.sio) and
  [unrelated transcript](../../../tests/compile-fail/hr_c8_e379_unrelated.sio)
  controls. Gen1 from `6764c63844` rejects all four before code generation.
  A unary assertion cannot erase a selection. A raw transcript word cannot
  certify a damped state. The [independent reading](../../../tests/run-pass/adr040_native_selective_anytime_rung3.sio)
  and [undamped value plus separate replay](../../../tests/run-pass/adr041_noncommutative_triad.sio)
  still pass. State-bound transcript certification remains future work.
* **#3937 B1 and #3950 B3.** The [mismatched guard](../../../tests/compile-fail/hr_c8_e357_wrong_inverse_guard.sio)
  returned −1 in slot 1 after a forward/inverse pair starting at zero
  under intermediate Gen1 `f8095b37b5`. The checker now requires stable
  predicate inputs and a matching optional guard. Both arms are exercised.
  The FPGA text emitter independently rejects the mismatched guard
  fixture without leaving C++. Its textual comparison alone cannot
  establish footprint disjointness. The 16-word example changed.
* **#3962 B1–B3.** Intermediate Gen1 admitted a candidate as unique,
  accepted an inverted interval and computed arrival day 3 from a day 6
  refusal. The [decoder control](../../../tests/run-pass/adr042_closed_loop_cybernetic_triad.sio)
  expects candidate code 3 for moments (2, 8), stride 100 and residual zero.
  Code 2 rejects a zero stride before division. Raw residuals carry no
  proof of replay. The checker now refuses
  [unknown](../../../tests/compile-fail/hr_c8_e382_unknown_tube.sio) and
  [inverted](../../../tests/compile-fail/hr_c8_e382_inverted_tube.sio)
  bounds at certification and [backdating](../../../tests/compile-fail/hr_c8_e384_backdated.sio).
  It checks supplied intervals and clocks. Model-derived gradient bounds
  and authenticated replay remain separate obligations.

## Earlier reviews and limits

At `91c9ee86ad`, #4013, #3952, #3960 and #3962 are ancestors.
`git merge-tree --write-tree HEAD a57e35deef` for #3950 yields the
same tree. Direct merges of #3937, #3940, #3942 and #3943 report
16, 21, 19 and 16 conflicting paths respectively. Retain their discussion.
The ADR-037 diagnostics occupy E355–E359. The current diagnostics
ratchet still records 30 collisions, 141 undocumented codes and two
orphans across the repository.

Treat #3952 B6 and #3960 B2 as open model limitations. The conditioning
helper does not verify event identity or derive conditional covariance.
The mediator helper reads status and uses caller-supplied scenarios.
Neither constitutes evidence of causal identification. For #3942,
#3943, #3950 B4 and #3960 V1, keep the original device, subset and
digest limits. A digest cannot establish equality of every state word.
The new host C++ tests do not establish device execution, numerical
equivalence for all inputs or failure atomicity. Keep the SMDC effective
import follow-up on #4012.

## Reproduction

[Bootstrap](bootstrap.sbatch) pins the source and tree for Slurm 50169.
The compiler inputs are unchanged by the subsequent test and documentation
commits. [Corpus](corpus.sbatch) uses that Gen1 with the two-arm test
from `bc14889d8f` (SHA-256
`189350db6dd669e4ff58956e3f8b0e804fa098fd7a723aa5fbc4f8b6eeedc261`).
The [focus list](focus.list) adds nine controls to HR-C.7.
Compare with the archived HR-C.6 upstream control. The intervening MCP
changes did not touch the Sio corpus or compiler inputs.

```bash
r=/var/lib/cephfs-slurm/training
d=docs/evidence/hr-c8
python3 -B "$d/compare.py" "$r/hr-c6-20261221/main/49204" "$r/hr-c8-20261222/final/50171" | cmp - "$d/comparison.json"
export MADAROS_RAW_BIN="$r/hr-c8-20261222/final/50169/gen1" MADAROS_STACK_KB=1048576
for gate in scripts/ci/adr0{37_reversible,37_fpga,38_selective,40_native,41_non,42_closed,43_rev}*gate.sh
do
    bash "$gate" --require-pass || exit 1
done
python3 -B docs/evidence/hr-c6/workflow.py
```

## Measured controls

Slurm 50171 recorded [110 focused passes with no skips](comparison.json).
The full harness exited 1. All 108 additional executed paths passed.
Every executed baseline case retained its status, including the 16
failures. The candidate contained 4,612 ordinary passes, 21 passing
vacuous baseline entries, nine tolerated vacuous entries, 20 known
failures, 16 ordinary failures and 325 skips out of 5,003 files.
The hosted stage2 suite is a different measurement.

Gen1 passed the seven gates above including 6 ADR-037, 13 ADR-040,
9 ADR-041, 12 ADR-042 and 8 ADR-043 negative cases. The FPGA host
gate refused all four negative controls. Its C++23 tests matched native
digests `36a6e0483856e833` and `2138716f0d0568a7`. The separate seven
CPU and Lean workflow steps ended in `HR_C6_CPU_STEPS_PASS`.
The HR102 accumulator and counter C++ outputs matched job 49193 byte
for byte. No bitstream, device run or new clinical evidence is claimed.
