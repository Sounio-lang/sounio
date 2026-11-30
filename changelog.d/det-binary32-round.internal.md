New module `formal/lean4/det/Det/Binary32Round.lean`: `roundFin`, the finite
case of `roundV`, rounds to nearest with ties to even at 24 significant bits.
A value of at most 24 bits is shifted up exactly (`roundFin_small`); a longer
one decodes to `rne M k` at exponent `E + k`, renormalized on carry
(`roundFin_large`), which by `rne_nearest` / `rne_tie_even` is the nearest
multiple of `2^k`, ties to even. Kernel-checked tie cases and a
non-vacuity witness are included.
