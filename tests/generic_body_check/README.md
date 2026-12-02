# generic_body_check

Fixtures for `scripts/ci/generic_body_check_gate.sh` (ADR draft "check generics
before specializing them", slice S2). They live outside `run-pass/` and
`compile-fail/` because their verdict depends on `SOUNIO_CHECK_GENERIC_BODIES`:
by default (unset, or `1`) the body of a generic fn that nothing instantiates is
checked; with it set to `0` the template is dropped before type checking, as
before the check existed.
