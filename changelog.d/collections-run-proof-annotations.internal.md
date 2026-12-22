The `collections::{vec,stack,hashmap}` run-proofs carried no suite mode
annotations, so the canonical harness discovered them through
`tests/stdlib/*/test_*.sio` but reported `no-annotation` skips. They now
declare `//@ run-pass` and pin their existing `VEC_STDLIB_OK` /
`VEC_DEEP_STDLIB_OK` / `STACK_STDLIB_OK` / `HASHMAP_STDLIB_OK` markers,
converting four dormant proofs into executed suite coverage. No library
behavior or test assertions changed.
