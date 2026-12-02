New module `formal/lean4/det/Det/Binary32Round.lean`: `roundFin`, the finite
case of `roundV`, rounds to nearest with ties to even at 24 significant bits.
A value of at most 24 bits is shifted up exactly (`roundFin_small`); a longer
one decodes to the significand `rne M k` at exponent `E + k`, renormalized on
carry (`roundFin_large`); by `rne_nearest` / `rne_tie_even`, `rne M k · 2^k` is the
multiple of `2^k` nearest to `M`, with `rne M k` even on a tie. Kernel-checked tie cases and a
non-vacuity witness are included.
`Det.Binary32Nearest` adds the cross-binade statement: the rounded value is at
least as close to the exact value as every finite binary32 magnitude
`q' · 2^e'` with `q' < 2^24` (normal, subnormal or zero), compared exactly
in Nat at a common scale (`roundFin_nearest_binary32`, via `rne_scale` and
`rne_nearest_all`).
`Det.Binary32Thresholds` states the overflow and flush-to-zero branches
against values: overflow returns the signed infinity when the rounded value
is at least 2^128 (`roundFin_overflow`); under `afterRounding` the result is
the signed zero exactly when the rounded value is below 2^-126
(`roundFin_after_ftz`, `roundFin_after_normal`); under `beforeRounding` it is
the signed zero whenever the exact value is below 2^-126
(`roundFin_before_ftz`). Kernel-checked witnesses cover the tininess
boundary (the gate's negative-control class) and the overflow edge.

`Det.Binary32Correct` composes the layers into statements over raw bit
patterns. For finite or zero operands, `add`, `sub`, `mul` and `fma` return
the signed zero of an exact zero, or the binary32 value nearest to the
exact result among all finite binary32 values of either sign (ties to even),
flushed to zero below 2^-126 and overflowing to infinity at 2^128 under
`afterRounding` (`add_after_rounding` and siblings). Also proved: the FTZ
rule as an iff (`roundFin_after_zero_iff`) and that flipping bit 31 negates
the decoded value (`decode_negBits`), which carries `sub` to `add`.
