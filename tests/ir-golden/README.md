# IR golden snapshots

This layer pins the textual `NV2_IR` trace emitted by the existing Madaros
native-v2 path. It is deliberately separate from `--ir-dump`: that command is
the binary SOIR path and is not a text snapshot format.

The runner keeps only lines beginning with `NV2_IR `. This removes the stable
compiler startup/build envelope and the output path, while preserving every IR
field printed by the trace. No addresses, source paths, timestamps, or other
content are rewritten.

Run the snapshots from the repository root:

```bash
bash tests/ir-golden/run.sh
```

To intentionally refresh the checked-in snapshots after reviewing the diff:

```bash
IR_GOLDEN_UPDATE=1 bash tests/ir-golden/run.sh
git diff -- tests/ir-golden/*.ir
```

ADR-032 decision 22 (spec 2): a function whose body can carry no source gets no
variance shadow. Both fixtures are such functions, so their goldens contain only the
program's own arithmetic (the f64 fixture keeps its own `div` and `eq`, flags=6; the
integer fixture has no flags=6 instruction). Before the change the goldens held the
independent-quotient shadow on zero-variance inputs (8 and 10 exact `flags=6`
instructions). `probes/` holds the isolation measurements.
