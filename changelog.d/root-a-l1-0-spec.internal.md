New Lean specification of the L1₀ seed assembler of bootstrap root A,
`formal/Sporos/Asm.lean`: `asm : Bytes → Option Prog` defines exactly which
S-expression texts L1₀ accepts and the Sporos program each denotes, and is the
target of the future ∀-text theorem about the hand-written L1₀ bytecode.
`formal/Sporos/AsmExamples.lean` checks it by kernel `decide`: the encoding of
the smallest program, two programs that pass `checkProg` and print their
expected output on the reference semantics, two calls whose arguments are
already on the stack, fifteen refused texts and two boundary literals. A call
pushes the arena base on top of its arguments, after they are evaluated.
`asm` refuses any program whose immediates or counts do not fit the bytecode's
fixed-width fields, the bounds `decode_enc` requires. No
change to the Sporos semantics, checker or VM.
