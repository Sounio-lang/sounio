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
