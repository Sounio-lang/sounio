#!/usr/bin/env bash
# Independent OCaml twin of Core Lint for generic SC (ADR-033 decision 9, lane P3).
#
# Builds tools/sc_lint_ml with dune (OCaml standard library only) and runs it
# over every tests/sc_generic/*.scg witness, comparing its single output line
# with the sibling .expect. Prints one line per witness and a final count;
# exits non-zero on any disagreement or if the toolchain is missing.
#
# Usage: scripts/ci/sc_lint_ml.sh [CORPUS_DIR]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CORPUS="${1:-$ROOT_DIR/tests/sc_generic}"

if ! command -v dune >/dev/null 2>&1 && command -v opam >/dev/null 2>&1; then
  eval "$(opam env 2>/dev/null)" || true
fi
if ! command -v dune >/dev/null 2>&1 || ! command -v ocamlc >/dev/null 2>&1; then
  echo "sc_lint_ml: BLOCKED: dune/ocaml not found on PATH" >&2
  exit 2
fi

BUILD_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sc_lint_ml_build.XXXXXX")"
trap 'rm -rf -- "$BUILD_DIR"' EXIT

dune build --root "$ROOT_DIR/tools/sc_lint_ml" --build-dir "$BUILD_DIR" ./sc_lint_ml.exe
BIN="$BUILD_DIR/default/sc_lint_ml.exe"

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
  actual="$("$BIN" "$scg" 2>&1)" || true
  if [[ "$actual" == "$expected" ]]; then
    agree=$((agree + 1))
    echo "agree    $name  $actual"
  else
    echo "DISAGREE $name  expected: $expected  got: $actual"
  fi
done

echo "sc_lint_ml: $agree/$total witnesses agree"
if (( total == 0 || agree != total )); then
  exit 1
fi
