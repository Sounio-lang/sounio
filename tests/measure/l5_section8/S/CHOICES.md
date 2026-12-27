# Instrument S choices

- `n_or_h` is `0` for families A and B, `n` for family C, and `h` for family D.
- A/B inputs publish the two readings; C publishes `n` readings; D publishes all four generated readings even when the selected expression does not use reading 4. This preserves the specified creation order and perturbation draw schedule.
- `q` is passed to `correlated_set_residual` as the private variance, matching the correlation library's `residual_u2` contract.
- The qd128 reference uses the four-component `Qd128` operations from `stdlib/math/qd128.sio`, approximately 212 binary bits (about 64 decimal digits). All exact means and perturbation effects are retained as Qd128 until the specified binary64 rounding for `err` and `eff`.
- For a refused library result, no exact mean is required by the specification; S records `err=0`, `eff=0`, and the three verdict columns as true while retaining the refusal status. This is a reporting convention only and is not used to turn an estimate into a pass.
- `inputs.tsv`, `outputs.tsv`, `table.tsv`, and `summary.txt` are emitted by separate executions of the same compiled Sounio instrument, selected by its first command-line argument; the shell only redirects those streams.
- Every value field in `inputs.tsv` is emitted as its signed binary64 bit pattern via `f64_to_bits`; the output and table value fields use the specified bit columns, while `err` and `eff` are decimal scientific notation.
- The library-facing generator remains binary64. The reference converts each generated field to Qd128 before arithmetic; perturbations are Qd128 midpoints between the original binary64 value and its selected binary64 neighbour. Covariance products, sequential coefficients and joint means are all accumulated in Qd128. A joint node stores both each reopened axis's linear coefficients and that axis's written value; a sequential node stores one committed axis.
- Reference self-tests gate all publication: unequal independent variances, shared source plus private variances, proportional sensitivities, a three-axis joint, a reopened joint and a nonzero known half-ulp effect.
