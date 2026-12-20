#!/bin/sh
# E13 three-way agreement on the hand-elaborated P1 corpus (13 witnesses).
# Sides: surface ./bin/souc check, Sounio lint (scl_run_tests, 27 asserts,
# covers the 9 P1 encodings), OCaml twin (13 cases + 18 unit asserts),
# Lean typeOf (formal/SCCoreE13Eval.lean, covered rows only).
# Bound-discharge rows are lean=uncovered in corpus.tsv and are NEVER
# counted as three-way agreement. Prints THREE_WAY_P1_OK only when:
# surface+OCaml agree on 13/13, lint passes, Lean agrees on all covered.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$root"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
ok=1; total=0; agree2=0; covered=0; agree3=0; uncovered=0

if command -v dune >/dev/null 2>&1; then
    (cd tools/sc_core_lint_ocaml && dune build 2>/dev/null)
    ocaml_exe=tools/sc_core_lint_ocaml/_build/default/main.exe
else
    ocaml_exe="$tmp/sc_lint_main.exe"
    (cd tools/sc_core_lint_ocaml && ocamlc -o "$ocaml_exe" sc_lint.ml corpus.ml main.ml)
fi
"$ocaml_exe" > "$tmp/ocaml.txt" || ok=0
cat "$tmp/ocaml.txt"
grep -q "OCAML_UNIT passed=18 failed=0" "$tmp/ocaml.txt" || ok=0

if sh tests/sc_core_lint/run_sc_lint_tests.sh > "$tmp/lint.txt" 2>&1 \
   && grep -q SC_CORE_LINT_TESTS_OK "$tmp/lint.txt"; then
    echo "SOUNIO_LINT OK (27 assertions)"
else echo "SOUNIO_LINT FAIL"; ok=0; fi

(cd formal && lake build SCCore >/dev/null 2>&1 && lake env lean SCCoreE13Eval.lean) \
    > "$tmp/lean.txt" 2>&1 || ok=0
cat "$tmp/lean.txt"

while IFS="$(printf '\t')" read -r id file expected lean_cov; do
    case "$id" in ''|\#*) continue;; esac
    total=$((total+1))
    if ./bin/souc check "tests/sc_generic_p1/$file" >/dev/null 2>&1; then surf=accept; else surf=refuse; fi
    ocaml=$(grep "^CASE $id " "$tmp/ocaml.txt" | awk '{print $3}')
    case "$expected" in accept) exp_surf=accept;; *) exp_surf=refuse;; esac
    case "$ocaml" in accept) oc_surf=accept;; refuse:4:*) oc_surf=refuse;; *) oc_surf=BAD;; esac
    if [ "$surf" = "$exp_surf" ] && [ "$oc_surf" = "$exp_surf" ]; then
        agree2=$((agree2+1))
    else echo "DISAGREE $id surf=$surf ocaml=$ocaml expected=$expected"; ok=0; fi
    if [ "$lean_cov" = covered ]; then
        covered=$((covered+1))
        lean_v=$(grep "^CASE $id " "$tmp/lean.txt" | awk '{print $3}')
        if [ "$lean_v" = "$surf" ]; then agree3=$((agree3+1));
        else echo "LEAN_DISAGREE $id lean=$lean_v surf=$surf"; ok=0; fi
    else uncovered=$((uncovered+1)); echo "UNCOVERED $id (lean: no impl/bound table)"; fi
done < tests/sc_twin_e13/corpus.tsv

echo "AGREEMENT surface+ocaml=$agree2/$total lean_covered=$agree3/$covered uncovered=$uncovered"
if [ "$ok" = 1 ] && [ "$agree2" = "$total" ] && [ "$agree3" = "$covered" ]; then
    echo "THREE_WAY_P1_OK"
else echo "THREE_WAY_P1_FAIL"; exit 1; fi
