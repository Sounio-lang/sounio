#!/usr/bin/env bash
# Exercise the Linux x86-64 process and deferred async contracts (ASYNC-013).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
RAW="${MADAROS_RAW_BIN:-}"
if [[ "$RAW" != /* || ! -f "$RAW" || ! -x "$RAW" || "$(head -c 4 "$RAW" 2>/dev/null)" != $'\x7fELF' ]]; then
  echo "madaros_linux_async_gate: set MADAROS_RAW_BIN to the absolute path of a Madaros ELF" >&2
  exit 2
fi

ulimit -s 1048576
WORK="$(mktemp -d "${TMPDIR:-/tmp}/madaros-linux-async.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
shopt -s nullglob
fixtures=(tests/run-pass/async_*.sio)
if (( ${#fixtures[@]} < 11 )); then
  echo "madaros_linux_async_gate: expected at least the 11 ASYNC-013 fixtures" >&2
  exit 1
fi
for required in async_basic async_spawn async_spawn_syscall_pid async_stress_cow; do
  if [[ ! -f "tests/run-pass/$required.sio" ]]; then
    echo "madaros_linux_async_gate: missing $required.sio" >&2
    exit 1
  fi
done
printf '%s\n' "${fixtures[@]}" >"$WORK/tests.list"

SOUNIO_MADAROS_AVAILABLE=1 SOUNIO_SOUC_RAW_MODE=modular \
  SOUNIO_TEST_SOUC_BIN="$RAW" SOUNIO_TEST_JUNIT_FILE="$WORK/junit.xml" \
  bash scripts/run_sio_test_suite.sh --test-list "$WORK/tests.list" --format junit --jobs 2

python3 - "$WORK/tests.list" "$WORK/junit.xml" <<'PY'
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

expected = sorted(Path(line).stem for line in Path(sys.argv[1]).read_text().splitlines())
cases = ET.parse(sys.argv[2]).findall("./testsuite/testcase")
if sorted(case.attrib["name"] for case in cases) != expected:
    sys.exit("madaros_linux_async_gate: report does not match selected fixtures")
nonpassing = [case.attrib["name"] for case in cases if len(case)]
if nonpassing:
    sys.exit(f"madaros_linux_async_gate: nonpassing results: {', '.join(nonpassing)}")
print(f"MADAROS_LINUX_ASYNC_GATE_OK pass={len(cases)} fail=0 skip=0")
PY
