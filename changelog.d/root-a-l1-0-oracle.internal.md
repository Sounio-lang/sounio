The L1₀ specification `formal/Sporos/Asm.lean` now states fixed capacity
limits, so the assembler can be written with fixed buffers: nesting depth at
most 1024, fewer than 2^16 words and 2^16 data items, at most 1024 locals per
word, fewer than 2^20 instructions and annotations per word, and fewer than
2^26 output bytes; `asm` refuses any text beyond them. `depth_boundary` checks
by kernel `decide` that 1024 nested lists are read and 1025 refused. New Lean
executable `sporos-asm` (`formal/Sporos/AsmMain.lean`) runs the specification
on standard input and writes the `SPR1` bytecode, or exits 1 with no output;
it is the oracle for the differential test of the L1₀ bytecode. No change to
the Sporos semantics, checker or VM.
