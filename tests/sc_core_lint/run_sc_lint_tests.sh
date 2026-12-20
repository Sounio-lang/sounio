#!/bin/sh
# E12 Core Lint witness runner: concatenates the lint library with a main
# that calls scl_run_tests() (13 assertions) and runs it. Expect
# SC_CORE_LINT_TESTS_OK and exit 0.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat "$root/self-hosted/check/sc_core_lint.sio" "$root/tests/sc_core_lint/sc_lint_main.sio.inc" > "$tmp/sc_lint_tests.sio"
cd "$root"
./bin/souc run "$tmp/sc_lint_tests.sio"
