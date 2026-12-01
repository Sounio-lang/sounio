# generic_body_check

Fixtures for `scripts/ci/generic_body_check_gate.sh` (ADR draft "check generics
before specializing them", slice S2). They live outside `run-pass/` and
`compile-fail/` because their verdict depends on `SOUNIO_CHECK_GENERIC_BODIES`:
with it unset, a generic fn that nothing instantiates is dropped before type
checking; with it set to `1`, its body is checked.
