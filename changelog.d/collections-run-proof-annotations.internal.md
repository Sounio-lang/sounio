The `collections::{vec_deep,stack,hashmap}` run-proofs carried no suite mode
annotations, so the canonical harness discovered them through
`tests/stdlib/*/test_*.sio` but reported `no-annotation` skips. They now
declare `//@ run-pass` and pin their existing `VEC_DEEP_STDLIB_OK`,
`STACK_STDLIB_OK`, and `HASHMAP_STDLIB_OK` markers, converting three dormant
proofs into executed suite coverage. The guide-bound `collections::vec` proof
stays byte-aligned with the LLM guide in this PR; its activation is deferred
to a follow-up that updates the guide snippets and manifest together.
