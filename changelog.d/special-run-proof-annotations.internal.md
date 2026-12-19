The six `special::erf`, `special::gamma` and `special::beta` run-proofs
(`tests/stdlib/special/test_{erf,gamma,beta}{,_deep}_stdlib.sio`) now declare
`//@ run-pass` with their success markers pinned via `//@ expect-stdout`, so
the canonical suite executes them instead of reporting a `no-annotation`
SKIP. All six pass on the committed Madaros prebuilt and on lean_single.
The erf deep proof's header note claiming a native erfinv miscompile
restricted it to lean_single is corrected: that miscompile no longer
reproduces on the current committed Madaros prebuilt. Test sources,
assertions and tolerances are otherwise unchanged.
