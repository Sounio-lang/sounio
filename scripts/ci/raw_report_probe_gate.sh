#!/usr/bin/env bash
# scripts/ci/raw_report_probe_gate.sh
#
# Raw effect R1-1 (ADR draft 2026-12-01, decision 9): report mode only.
# With SOUNIO_RAW_REPORT=1, `madaros --check` prints one RAWSITE line per site
# that will require Raw once R2 enforces it, outside `with Raw` / `handle<Raw>`.
# This gate checks the exact predicted lines on tests/raw-report/raw_report_probe.sio,
# that no line is printed without the variable, and that both runs accept the file.
#
# Inputs:
#   MADAROS_RAW_BIN   Madaros ELF to use (required; skip with a warning if absent)
set -uo pipefail

BIN="${MADAROS_RAW_BIN:-}"
SRC="tests/raw-report/raw_report_probe.sio"
if [[ -z "$BIN" || ! -x "$BIN" ]]; then
  echo "RAW_REPORT_PROBE_SKIP: no executable Madaros at '${BIN}'"
  echo "::warning title=Raw report probe::not run (no Madaros ELF at '${BIN}')"
  exit 0
fi
[[ -f "$SRC" ]] || { echo "RAW_REPORT_PROBE_FAIL: $SRC not found"; exit 2; }

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

( ulimit -s 524288 2>/dev/null || true; SOUNIO_RAW_REPORT=1 "$BIN" --check "$SRC" ) >"$tmp/on.out" 2>"$tmp/on.err"
rc_on=$?
( ulimit -s 524288 2>/dev/null || true; env -u SOUNIO_RAW_REPORT "$BIN" --check "$SRC" ) >"$tmp/off.out" 2>"$tmp/off.err"
rc_off=$?

grep '^RAWSITE ' "$tmp/on.out" | sed -E 's/ at [0-9]+\.\.[0-9]+$//' > "$tmp/got.txt"
# A call site is reported before the casts in its arguments: the call is
# checked first and its arguments after (observed on the first run).
cat > "$tmp/want.txt" <<'WANT'
RAWSITE 9031 in raw-report/raw_report_probe::outside
RAWSITE 9032 in raw-report/raw_report_probe::outside
RAWSITE 9033 in raw-report/raw_report_probe::outside
RAWSITE 9034 in raw-report/raw_report_probe::outside
RAWSITE 9031 in raw-report/raw_report_probe::outside
RAWSITE 9035 in raw-report/raw_report_probe::outside
RAWSITE 9031 in raw-report/raw_report_probe::outside
WANT
off_lines=$(grep -c '^RAWSITE ' "$tmp/off.out" || true)

fail=0
if [[ $rc_on -ne 0 || $rc_off -ne 0 ]]; then
  echo "RAW_REPORT_PROBE_FAIL: --check rc on=$rc_on off=$rc_off"; head -20 "$tmp/on.err" "$tmp/off.err"; fail=1
fi
if ! diff -u "$tmp/want.txt" "$tmp/got.txt"; then
  echo "RAW_REPORT_PROBE_FAIL: RAWSITE lines differ from the prediction"; fail=1
fi
if [[ "$off_lines" != "0" ]]; then
  echo "RAW_REPORT_PROBE_FAIL: $off_lines RAWSITE lines without SOUNIO_RAW_REPORT"; fail=1
fi
if [[ $fail -ne 0 ]]; then exit 1; fi
echo "RAW_REPORT_PROBE_OK: 7 predicted sites, 0 without the flag"
