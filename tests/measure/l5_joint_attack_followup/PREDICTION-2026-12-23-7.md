# L5 joint-differences fix 3 checkout prediction — 2026-12-23

Status: PREDICTION, written before the next Slurm submission. The prior
rerun pin was still an abbreviated object name, so the wrappers now fetch the
published branch ref and verify the full current head
`21dc57407f3ea8e65aff03c54776de7bbfec3a28`.

Prediction: checkout succeeds on the compute node, and the focused and
near/hard jobs execute the final production solver. The expected numerical
outcomes remain those recorded in prediction 6.
