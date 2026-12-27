# Combining uncertain XOR predictions with EL+ assay evidence

This synthetic experiment tests a selective classifier. There are no patient
records, external terminology imports or clinical claims. Run from the root
of the repository with the committed Linux Madaros compiler.

```bash
export SOUNIO_STDLIB_PATH="$PWD/stdlib" SOUC_BIN="$PWD/bin/souc"
export SOUNIO_MADAROS_AVAILABLE=1
source scripts/lib/resolve_souc.sh
"$SOUC_BIN" run examples/nn/xor_evidence_demo.sio > /tmp/xor-evidence.log
grep '^summary,' /tmp/xor-evidence.log
bash scripts/run_sio_test_suite.sh --filter-exact test_xor_evidence.sio
```

## What the evidence means

The [Laplace model](xor_laplace.md) is fitted once on the four Boolean corners.
Each row has an ID from 0 to 255 in a 16 by 16 grid of cell centers in
the unit square. Its label is the XOR of the two latent coordinates
thresholded at 0.5. Only evaluation sees the label.

Each arm replays Park-Miller seed 424242, consuming four uniforms per row.
The primary features receive additive uniform noise of half-width 0 or 0.25
without clipping. Separate readings of the same two coordinates receive
noise of half-width 0.12 and are thresholded into an auxiliary profile.
IDs divisible by four have missing profiles. The auxiliary channel carries
additional information. The comparison with A cannot isolate the benefit
of reasoning from that of having another sensor.

The EL+ closure maps a profile to a pattern and then to an assay class by
role composition. Two explicit disjoint outcomes allow a conflict query.
The ontological status concerns the relation between an observed profile
and the proposed class, conditional on these synthetic axioms. A supporting
derivation preserves the original class-one score and standard uncertainty.
The decision record links the sample, profile, rule variant and policy.
It does not contain a full proof trace.

## Reading the two CSV streams

Filter lines beginning with `row,` or `summary,` separately. Variant 0
is intact, 1 drops the composition rule, 2 reverses both class assignments.
Policies 0–3 are A (MAP threshold 0.5), B (abstain when the margin is at
most one linearized standard uncertainty), C (veto conflicts), and D (both).
Logic 0 means unknown or unqueried, 1 entailed and 2 conflict. Missing
profiles and unqueried policies can be distinguished by profile and policy.
Abstention is a separate flag. Unknown alone never forces rejection.

Coverage counts accepted rows divided by 256. Risk, Brier score and
five-bin expected calibration error use accepted rows only. ECE uses
equal-width class-one probability bins and the observed positive fraction.
Conflicts count accepted rows contradicting the intact reference rules.
The Laplace delta uncertainty covers parameter variation only. It can
underestimate nonlinear spread and provides no coverage guarantee.

## Observed counts at primary noise 0.25

| Rules | A errors/accepted | B | C | D |
|---|---:|---:|---:|---:|
| Intact | 61/256 | 0/41 | 24/208 | 0/41 |
| Missing chain | 61/256 | 0/41 | 61/256 | 0/41 |
| Reversed | 61/256 | 0/41 | 53/112 | 0/7 |

With intact rules D accepted exactly the same rows as B. Reversing the
rules increased C's risk. The prediction of higher D risk failed, as
only its coverage fell. These are paired observations on a single
deterministic grid and seed. Zero observed errors on a small selected
subset cannot establish safety or calibration.

## Conditional preservation

Run `bash scripts/ci/check_conditional_evidence.sh` from the repository
root. It rebuilds the EL+ dependencies with the pinned Lean toolchain,
audits the proof axioms and compares the Lean and Sounio decisions.

In `formal/ConditionalEvidence.lean`, a trace starts at an assumed root
concept. Each step requires a successful formal EL+ subsumption query.
Induction and `der_sound` give the implication from root to conclusion
in every model of the TBox. The sample ID, class-one score and standard
uncertainty of the premise remain attached unchanged, even without an
assumption that a model exists. No probability for the consequence is
inferred. An entailed status cannot remove a numeric veto in policy D.

The executable comparison covers three rule variants, five profiles
(including missing), four policies and all pairs of score and uncertainty
from 0 to 1 in steps of 1/8. The independent fixture oracle encodes the
expected two-marker relation. Each of 540 lines packs nine five-bit
decisions. Sounio also checks the original values and provenance fields
directly, plus two regression cases at 1e-200 and 1e180. These finite
checks do not prove equivalence of the Sounio EL+ implementation, the
compiler or arbitrary floating-point calculations to the Lean model.
