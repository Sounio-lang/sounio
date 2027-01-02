`acc *= 2.0` on an `f32` local is accepted now. The checker refused it with
`expected f32, found f64` because a float literal defaults to `f64`.

A bare float literal on the right of a compound assignment takes the target's
width — the same contextual rule the binary expression path already applies to
literals. A non-literal `f64` operand is still a mismatch, so nothing is
widened silently.

Pinned by `var_local_compound_f32` in `tests/gpu/gate_ptx_scalar_literals.sh`,
refusing on the previous compiler.
