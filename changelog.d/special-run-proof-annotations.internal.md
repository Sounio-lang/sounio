The six `special::erf`, `special::gamma` and `special::beta` run-proofs
(`tests/stdlib/special/test_{erf,gamma,beta}{,_deep}_stdlib.sio`) now declare
`//@ run-pass` with their success markers pinned via `//@ expect-stdout`, so
the canonical suite executes them instead of reporting a `no-annotation`
SKIP. The finite-reference assertions now use a positive closeness predicate
with a dual-engine finite guard, so a NaN result cannot satisfy an unordered
`error >= tolerance` failure check. All six pass on the committed Madaros
prebuilt and on lean_single.
The erf deep proof's header note claiming a native erfinv miscompile
restricted it to lean_single is corrected: that miscompile no longer
reproduces on the current committed Madaros prebuilt. Test assertions and
tolerances are otherwise unchanged.
