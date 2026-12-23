# L5 joint-differences fix 3 rerun prediction — 2026-12-23

Status: PREDICTION, written before rerunning the two Slurm measurements after
the wrapper-only pin correction. The prior jobs 52783 and 52784 failed before
checkout because the compute-node fetch could not resolve abbreviated commit
`2d212197e3`; they produced no solver measurements.

The wrappers now pin the pushed branch head `775380525f`. Prediction: the
focused suite reaches the compiler and reports the added regression witnesses
passing; the near-identical/hard measurement completes and reports zero hard
cases with relative fused-u error above `1e-6`. The raw failure logs from the
precondition failure remain part of the receipt.
