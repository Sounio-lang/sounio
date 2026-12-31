Madaros checks the joint correlation matrix when correlated measurements are
used. Omitted pairs default to zero. Individually valid coefficients could
previously produce a negative variance or hide an impossible model behind a
positive result. Literal matrices are checked during lowering and dynamic
coefficients at runtime. Checking at use allows a sequence of declarations
to complete a valid singular matrix.

The Schur complement check accepts a zero residual block within an absolute
tolerance of 1e-14 on the unit-diagonal correlation scale. The Lean proof in
`formal/CorrelationPSD.lean` covers the exact rational criterion. Floating-point
roundoff near the boundary can affect classification.
