New module `formal/lean4/det/Det/Binary32Exact.lean`: the exact layer of
`Det.Binary32` is proved to compute what it claims. Read as scaled integers
(`V.valAt`), `sumV` is the exact sum and `prodV` the exact product of the
operand values, so the value `fma` hands to its single rounding is exactly
`a * b + c`; every decoded finite operand is read exactly at scale -150.
Mathlib-free, no `sorry`, axioms within propext and Quot.sound.
