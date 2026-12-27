# ADR-034 section 8 instrument S prediction

Specification: `/var/lib/cephfs-slurm/training/claude/l5-section8/SPEC.md`
sha256 `688ba178365bdbf7f895d216e9bb97474fc011c74ceecf76bd14cbae42cc7fd4`.

- The exact generator will emit 8,000 rows: 2,000 each for A, B, C and D,
  with no state reset between families.
- qd128 closed-form checks will pass before case generation, and the reference
  will retain four qd components rather than reducing intermediate results to
  binary64.
- The library will produce no status-4 refusal in family A.
- The Sounio verdicts `solver_ok`, `input_ok`, and `flag_ok` will hold for every
  row. The largest disagreement risk is `err` in family B at large `t`.
- Inputs and library outputs will be generated before the table judgment;
  `inputs.tsv` and `outputs.tsv` will therefore exist even if a later qd128
  or verdict check fails.

## Rerun prediction after format correction

The first job completed the numerical run but exposed the documented
`sci_print` limit: `print_f64_sci` accepts at most 15 significant digits, so
the first `table.tsv` had `SCI_PRINT_ERROR_BAD_SIG` in its `err` and `eff`
fields. Before this rerun I predict the same 8,000 cases, qd128 validation,
summary counters, and verdict bits, with numeric 15-significant-digit `err`
and `eff` fields and no `SCI_PRINT_ERROR_BAD_SIG` tokens. This is an output
format correction only; the library and reference arithmetic are unchanged.

## Rerun prediction after reference audit

The reference has been corrected to keep every exact generated input and every
half-ulp perturbation in Qd128, to form every covariance product with Qd128
multiplication, and to carry each joint axis value when a joint is reopened.
Before publication the executable will validate: independent unequal-variance
weights, shared-source covariance with private variances, a proportional pair,
a three-reading independent joint, a reopened joint, and a known nonzero
half-ulp effect. A validation failure will abort before any table is emitted.

I predict all six reference checks will pass; `inputs.tsv` and `outputs.tsv`
will be byte-identical to the present artifacts (hashes
`70f10c32cbe9c8614069b2f908c674839595ede3f9aa4a5419723d9ca0ecaa3c` and
`32f2fd34945d9f5e424ba7023dbea5be3f9349a55e77d4c743861811767f03c4`). I
also predict the corrected reference will remove the earlier instrument-only
verdict failures, so the corrected summary will report zero solver, input and
flag failures. Any failed prediction will be reported with its published bits.

## Gate follow-up before the next run

Job 57835 stopped at the new reference gate before regenerating any artifacts.
The first self-test version compared Qd128 results for non-binary-exact
rationals against `qd_from_f64` versions while requiring `1e-50`; that was an
instrument-test expectation error. The expected fractions are now formed by
Qd128 division, and the gate reports a bitmask for any remaining failed test.
I predict the six checks will now pass and publication will proceed; the
saved present `inputs.tsv` and `outputs.tsv` remain the byte-identical
comparison targets.

## Follow-up after corrected reference run

Job 57840 passed all six self-tests and both byte-identity checks, but its
summary still had D-family failures. Audit showed that a joint node was being
reopened correctly for an outer joint while `exact_seq` incorrectly used its
first reopened axis when a joint was passed to a sequence. The reference now
stores a separate committed linear coefficient for every node: a sequence
uses that coefficient, while an enclosing joint reopens the retained axes.
Before this next run I predict the D-family failures will disappear, the
summary will have zero solver/input/flag failures, and the saved input/output
byte comparisons will still pass.
