Specification of L1, the second assembler of bootstrap root A, in
`formal/Sporos/Asm1.lean`: L1₀ plus stack slots typed with units of measure
and lower-bound provenance labels (`measured`, `input`, `clock`, `literal`,
each meaning "carries at least one origin at a `sensor`, `getb`, `clock` or
`lit` instruction" in the run-time provenance of `Sporos.run`). Types are
written on word signatures and data declarations and inferred inside bodies;
`asm1 t` is `asm` of the text with the annotations stripped when they
type-check, so on every L1₀ text `asm1 = asm`. `asm` is split into the text
front end and `asmForms`, with no change to its result (the L1₀ listing and
differential gate are unchanged). `Asm1Examples.lean` checks nine witnesses by
kernel `decide`, predicted before the build. The soundness theorem of the
labels against `Sporos.run` and the L1 program itself are not in this change.
