#!/usr/bin/env bash
# scripts/ci/bigframe_view_refusal_gate.sh
#
# Raw decision 11: data/bigframe column views (BfCol/BfColMut) and collections/scratch
# buffers check every element access and panic outside [0, len). The test runner has no
# directive for an intended non-zero exit, so the refusals live here as fixtures under
# tests/bigframe-view/. Each fixture prints "before", makes one out-of-range access, and
# would print "after" if the access were not refused. The in-range behaviour is covered by
# tests/run-pass/bigframe_col_view.sio.
#
# Prediction (observed on a workspace gen1, 2026-12-05): each fixture compiles, exits 1
# (panic), and its stdout is exactly "before".
#
# Inputs:
#   MADAROS_RAW_BIN   Madaros ELF to use (required; skip with a warning if absent)
set -uo pipefail

BIN="${MADAROS_RAW_BIN:-}"
if [[ -z "$BIN" || ! -x "$BIN" ]]; then
  echo "BIGFRAME_VIEW_REFUSAL_SKIP: no executable Madaros at '${BIN}'"
  echo "::warning title=BigFrame view refusal::not run (no Madaros ELF at '${BIN}')"
  exit 0
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$PWD/stdlib}"

fail=0
for name in col_view_oob scratch_freed col_set_oob; do
  src="tests/bigframe-view/$name.sio"
  [[ -f "$src" ]] || { echo "BIGFRAME_VIEW_REFUSAL_FAIL: $src not found"; fail=1; continue; }
  ( ulimit -s 524288 2>/dev/null || true; "$BIN" compile "$src" -o "$tmp/$name" ) >"$tmp/$name.cout" 2>&1
  crc=$?
  if [[ $crc -ne 0 || ! -f "$tmp/$name" ]]; then
    echo "BIGFRAME_VIEW_REFUSAL_FAIL: $name did not compile (rc=$crc)"; tail -20 "$tmp/$name.cout"; fail=1; continue
  fi
  chmod +x "$tmp/$name"
  "$tmp/$name" >"$tmp/$name.out" 2>"$tmp/$name.err"
  rc=$?
  out="$(cat "$tmp/$name.out")"
  if [[ $rc -eq 0 ]]; then
    echo "BIGFRAME_VIEW_REFUSAL_FAIL: $name exited 0; the out-of-range access was not refused"; fail=1
  elif [[ "$out" != "before" ]]; then
    echo "BIGFRAME_VIEW_REFUSAL_FAIL: $name stdout was [$out], want [before] (rc=$rc)"; fail=1
  else
    echo "BIGFRAME_VIEW_REFUSAL_PASS: $name refused (rc=$rc, stdout [before])"
  fi
done
if [[ $fail -ne 0 ]]; then exit 1; fi
echo "BIGFRAME_VIEW_REFUSAL_OK: 3 fixtures refused their out-of-range access"
