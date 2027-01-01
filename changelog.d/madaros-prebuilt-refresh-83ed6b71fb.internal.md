The checked-in Madaros prebuilt `bin/madaros-linux-x86_64` was rebuilt from
`self-hosted/compiler/main.sio` at `83ed6b71fb` (post-merge `origin/main@76b904110b`,
including `#4159`, `#4172`, `#4181`, plus all branch fixes) and passed the full,
enum, loop, multimodule witness (16/16), self-parse (`149/256`, `607` sources,
`7` baseline), source-to-ELF, full Stage 1 + Stage 2 seed-agreement
(`Madaros(S')(S') == bin/souc-lean-single-x86_64 == b162874036b4ef20...`),
memory certificate, D-05 FFI isolation, science boundary (`188` tests), `44/44`
SCG 4-way, and 20-cohort + C-ABI `.so` federation gates under
`SOUNIO_REQUIRE_COMMITTED_MADAROS=1`.
ELF 105161757 bytes (`sha256: 956cdafa9086d38b90c2dc00774d9f72902d322c86470f8679f309fb9ed1a86a`).
