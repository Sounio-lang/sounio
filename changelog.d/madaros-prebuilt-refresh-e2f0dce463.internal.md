The checked-in Madaros prebuilt `bin/madaros-linux-x86_64` was rebuilt from
`self-hosted/compiler/main.sio` at `e2f0dce463` (including the Wave-1 `scg_emit.sio`,
Wave-2 `lower.sio` `>16`-element global array, Wave-4 `module_frontend.sio` AST
closure, and Wave-5 `lower.sio` `into_acc` hosted-ELF export isolation fixes) and
re-passed the full, enum, loop, multimodule witness, self-parse, source-to-ELF,
D-05 FFI isolation, memory certificate, science boundary (178 tests), 44/44 SCG,
and 20-cohort federation gates under `SOUNIO_REQUIRE_COMMITTED_MADAROS=1`.
ELF 105091040 bytes (`sha256: 065437060cda0173b0c4168bbfa09ff1546d2ae70ac878113feba57d0788665d`).
In Stage 2 of `madaros_prebuilt_agrees_with_seed_gate.sh`, `Madaros(S')(S')` matched
`f6ebdc7b668752592ff28cabc1df0f15d9019b7ef0994ae63e3453666a37ddf6` (identical to
Slurm `64841`'s `souc-stage2 == souc-stage3`), while the committed
`bin/souc-lean-single-x86_64` (`bba4a318407d...`) awaits a founder-authorized
`refresh_lean_seed.sh --execute --via-slurm`.
