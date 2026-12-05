L1's provenance labels are now also checked on the bytecode the VM runs:
`formal/Sporos/Labels.lean` is a forward data-flow analysis per word (union of
operand masks plus the instruction's class, intersection at jump targets,
declared masks required at calls and returns) whose rules mirror
`Sporos.execPrim` and `Sporos.step`. It is the authority for labels (decision
23); `asm1` requires both it and the text-level `check1`. `Asm1Examples.lean`
adds W9, predicted before the build: the bytecode checker agrees with the text
checker on every label witness and accepts the unit-only refusals, whose
defect has no run-time counterpart. The soundness theorem against
`Sporos.step` is the next change.

Calls are analysed with the callee word's own `ins` and `outs`, as the VM moves
them, and `labelsOk` requires `sigOk`: every signature agrees with its word
(`ins` = parameters + 1, `outs` = results, masks within the four classes).
Without it, raw bytecode whose signature disagreed with its word could pass a
literal into a parameter declared `measured`; W10 is that program (refused) and
its aligned twin (accepted). The program was accepted before this change.
