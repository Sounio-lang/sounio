#!/usr/bin/env bash
# scripts/ci/madaros_self_check_gate.sh
#
# Advisory: the current-source Madaros typechecks its own entry point,
# `self-hosted/compiler/main.sio`, exactly as the `check` rung of
# scripts/ci/madaros_fixed_point_gate.sh does (same command, same 512 MiB stack).
#
# Why it exists. lean_single, the engine of most PR gates, enforces neither
# import closure (E-NOT-IMPORTED) nor cross-module privacy (E175); only
# Madaros's `check` does. Before this step, the only place that ran Madaros's
# check over the compiler itself was the self-compile rung, which runs post-merge
# only. #3792 merged with 3 missing `use` items and a private callee; the cluster
# gen2 job 34104 found them after the merge (fixed by #3805).
#
# Advisory by decision (2026-12-04): the workflow step is continue-on-error, so
# a red result annotates the PR and never blocks the merge. This script still
# exits non-zero on any diagnostic so the step shows as failed.
#
# Inputs:
#   SOUNIO_MADAROS_SELF_CHECK_BIN   Madaros ELF to use (required)
#   SOUNIO_MADAROS_SELF_CHECK_LOG   log path (default /tmp/madaros-self-check.log)
set -uo pipefail

BIN="${SOUNIO_MADAROS_SELF_CHECK_BIN:-}"
LOG="${SOUNIO_MADAROS_SELF_CHECK_LOG:-/tmp/madaros-self-check.log}"
SRC="self-hosted/compiler/main.sio"

if [[ -z "$BIN" || ! -x "$BIN" ]]; then
  echo "MADAROS_SELF_CHECK_SKIP: no executable Madaros at '${BIN}'"
  echo "::warning title=Madaros self-check::not run (no Madaros ELF at '${BIN}')"
  exit 0
fi
if [[ ! -f "$SRC" ]]; then
  echo "MADAROS_SELF_CHECK_FAIL: $SRC not found (run from the repository root)"
  exit 2
fi

start=$SECONDS
( ulimit -s 524288 2>/dev/null || true; "$BIN" check "$SRC" ) >"$LOG" 2>&1
rc=$?
secs=$((SECONDS - start))
errors="$(grep -oE 'error\[E[A-Z0-9_-]+\]' "$LOG" | wc -l | tr -d ' ')"

echo "madaros self-check: $SRC rc=$rc errors=$errors (${secs}s)"
if [[ "$rc" -eq 0 && "$errors" -eq 0 ]]; then
  echo "MADAROS_SELF_CHECK_OK"
  exit 0
fi

echo "by code:"
grep -oE 'error\[E[A-Z0-9_-]+\]' "$LOG" | sort | uniq -c | sort -rn | sed 's/^/  /'
echo "first diagnostics:"
grep -m 12 -A1 -E '^error\[' "$LOG" | sed 's/^/  /'
if [[ "$errors" -eq 0 ]]; then
  echo "last lines:"
  tail -n 5 "$LOG" | sed 's/^/  /'
fi
first="$(grep -m 1 -E '^error\[' "$LOG" | cut -c1-200)"
echo "::warning title=Madaros self-check (advisory)::Madaros does not typecheck its own entry point: rc=$rc, $errors errors. First: ${first:-none}. The post-merge self-compile rung will fail on this."
echo "MADAROS_SELF_CHECK_FAIL: rc=$rc errors=$errors"
exit 1
