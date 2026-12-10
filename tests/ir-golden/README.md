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

The f64 fixture predicts the current first-order variance-shadow expansion for
`m = m / 2.0`; the integer fixture predicts a no-shadow control. The captured
integer trace currently falsifies that prediction and preserves the same
shadow-shaped sequence, which is why the control golden is checked in rather
than silently edited to match the prediction. The snapshots are observations
of today's lowering, not a claim that the shadow is desirable.
