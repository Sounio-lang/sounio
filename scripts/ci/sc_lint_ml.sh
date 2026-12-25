#!/usr/bin/env bash
# Independent OCaml twin of Core Lint for generic SC (ADR-033 decision 9, lane P3).
#
# Builds tools/sc_lint_ml with dune (OCaml standard library only), then:
#   1. runs the exact-integer selftest (ruling R2);
#   2. runs the lane-private witnesses in tools/sc_lint_ml/selftest/
#      (an .expect of `exit 2` means: no verdict on stdout, exit status 2);
#   3. runs every shared tests/sc_generic/*.scg witness and compares its single
#      output line with the sibling .expect, one line per witness.
# The last line is the shared-corpus count. Exits non-zero on any failure or
# disagreement, or if the toolchain is missing.
#
# Usage: scripts/ci/sc_lint_ml.sh [CORPUS_DIR]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CORPUS="${1:-$ROOT_DIR/tests/sc_generic}"
SELFTEST="$ROOT_DIR/tools/sc_lint_ml/selftest"

if ! command -v dune >/dev/null 2>&1 && command -v opam >/dev/null 2>&1; then
  eval "$(opam env 2>/dev/null)" || true
fi
if ! command -v dune >/dev/null 2>&1 || ! command -v ocamlc >/dev/null 2>&1; then
  echo "sc_lint_ml: BLOCKED: dune/ocaml not found on PATH" >&2
  exit 2
fi

BUILD_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sc_lint_ml_build.XXXXXX")"
trap 'rm -rf -- "$BUILD_DIR"' EXIT

dune build --root "$ROOT_DIR/tools/sc_lint_ml" --build-dir "$BUILD_DIR" \
  ./sc_lint_ml.exe ./zint_selftest.exe
BIN="$BUILD_DIR/default/sc_lint_ml.exe"
status=0

"$BUILD_DIR/default/zint_selftest.exe" || status=1

self_total=0
self_ok=0
for scg in "$SELFTEST"/*.scg; do
  name="$(basename "$scg" .scg)"
  expected="$(cat "${scg%.scg}.expect")"
  self_total=$((self_total + 1))
  rc=0
  actual="$("$BIN" "$scg" 2>/dev/null)" || rc=$?
  if [[ "$expected" == "exit 2" ]]; then
    if [[ $rc -eq 2 && -z "$actual" ]]; then
      self_ok=$((self_ok + 1))
    else
      echo "SELFTEST FAIL $name  expected: exit 2 with no verdict  got: rc=$rc '$actual'"
    fi
  elif [[ $rc -eq 0 && "$actual" == "$expected" ]]; then
    self_ok=$((self_ok + 1))
  else
    echo "SELFTEST FAIL $name  expected: $expected  got: rc=$rc '$actual'"
  fi
done
echo "sc_lint_ml selftest witnesses: $self_ok/$self_total"
(( self_ok == self_total )) || status=1

total=0
agree=0
shopt -s nullglob
for scg in "$CORPUS"/*.scg; do
  name="$(basename "$scg" .scg)"
  expect_file="${scg%.scg}.expect"
  total=$((total + 1))
  if [[ ! -f "$expect_file" ]]; then
    echo "MISSING  $name (no .expect)"
    continue
  fi
  expected="$(cat "$expect_file")"
  rc=0
  actual="$("$BIN" "$scg")" || rc=$?
  if [[ $rc -eq 0 && "$actual" == "$expected" ]]; then
    agree=$((agree + 1))
    echo "agree    $name  $actual"
  else
    echo "DISAGREE $name  expected: $expected  got: rc=$rc '$actual'"
  fi
done

echo "sc_lint_ml: $agree/$total witnesses agree"
if (( total == 0 || agree != total )); then
  status=1
fi
exit "$status"
