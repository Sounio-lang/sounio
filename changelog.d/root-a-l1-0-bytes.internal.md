L1₀, the seed assembler of bootstrap root A, now exists as a program:
`bootstrap/roots/sporos/l1-0.sexp` is written in the S-expression language it
assembles, and its bytes, `Prog.enc (asm l1-0.sexp)` computed by the Lean
specification, are committed as the format-A listing `l1-0.hex` (`sporos-asm
--listing`, new). New gate `bootstrap/model/l1_0_diff.sh`, run in CI: the
listing is exactly what the specification writes and `seed-a` rebuilds the
bytes from it; `spr1_check` accepts them; on `sporos_vm`, L1₀ given its own
source writes its own bytes; and on a generated corpus (`l1_0_corpus.cpp`:
boundaries, every primitive with every push and drop count, height-correct
programs, byte mutations) L1₀ and `sporos-asm` agree in exit code and bytes.
The agreement is a test; the ∀-text theorem about the bytecode is separate work.
