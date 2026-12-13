The `sounio_check` MCP tool computed `valid` as "no diagnostics at all",
so any warning-severity line — for example the science-boundary reporter's
advisory `warning[E-SRB-000]` messages, which the committed Madaros
prebuilt prints on stderr for ordinary files — flipped a check the
compiler itself had accepted (`check: OK`, exit 0) to `valid: false`.
`sounio_run` and `sounio_compile` gate on that flag, so both refused to
execute compilable programs and reported `compile_error` instead.

`valid` now follows the compiler's verdict: a check is valid when the
process exits 0, did not time out, and no *error*-severity diagnostic was
reported; warnings are returned to the caller but no longer block
execution. A new `has_error_diagnostics` predicate carries the rule, with
unit coverage, and an end-to-end regression test asserts
`sounio_check` on the `mcp_hello.sio` fixture is valid despite the
advisory warnings. This restores `test_sounio_run_hello` and
`test_sounio_run_rejects_secret_env` on the committed prebuilt.

The legacy text parser now prefers an explicit `error`/`warning` prefix when
one is present, so an error message that merely contains the word "warning"
cannot be misclassified as advisory. Deterministic mocked checks cover
warning-only success, error text containing "warning", nonzero exits, and
timeouts.
