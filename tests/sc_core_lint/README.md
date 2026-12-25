# sc_core_lint — E12 Core Lint witnesses

Design: [`SC_CORE_LINT_E12.md`](../../docs/compiler/SC_CORE_LINT_E12.md).
Implementation: [`sc_core_lint.sio`](../../self-hosted/check/sc_core_lint.sio)
(`scl_run_tests()`, 27 assertions: E315 coincidence accept/refuse naming
`OBL-BOUND`, tapp arity/missing, `PreservesNoK` contract + hole, scope,
require/requireExact, knight bounds/consistency, per-field projection).

Run: `sh tests/sc_core_lint/run_sc_lint_tests.sh` → `SC_CORE_LINT_TESTS_OK`.
Library check: `./bin/souc check self-hosted/check/sc_core_lint.sio`.

Not wired to CI yet, same status as the P1 corpus
(`tests/sc_generic_p1/`). Hand-elaboration of that corpus to SC and the
three-way agreement are E13.
