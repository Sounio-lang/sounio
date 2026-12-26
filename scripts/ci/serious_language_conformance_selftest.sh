#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
manifest=tests/conformance/manifest.v1.tsv
export SOUNIO_SERIOUS_CONFORMANCE_SOUC_BIN="$tmp/souc"
export SOUNIO_SERIOUS_CONFORMANCE_ARTIFACT_ROOT="$tmp/artifacts"
export SOUNIO_SERIOUS_CONFORMANCE_MANIFEST="$tmp/cases.tsv"

cat >"$tmp/souc" <<'STUB'
#!/usr/bin/env bash
case "$1:${2:-}" in
  --version:|info:) echo stub ;;
  run:examples/hello.sio) echo 'Hello, Sounio' ;;
  run:*/struct_basic.sio) printf '%b' "$STRUCT_OUTPUT" ;;
  run:*/effect_superset_ok.sio) printf 'io\neffect superset: PASS\n' ;;
  run:*/generic_struct_basic.sio) echo 'generic struct parse ok' ;;
  run:*/generics_multi_param.sio) printf 'first_of_two: PASS\nsecond_of_two: PASS\n' ;;
  run:*/gum_compliance.sio) echo 'All 7 tests match GUM' ;;
  run:*/gum_iso_budget.sio) echo PASS ;;
  run:*/epistemic_bmi.sio) echo 'BMI uncertainty' ;;
  check:*/effect_missing.sio) echo "error[$CODE] $MESSAGE"; exit "$RC" ;;
  check:*/e035_names_the_effect_source.sio)
    echo 'error[E035] effect not declared in function signature (missing: Mut) -- required by `needs_mut`'; exit 1 ;;
  check:*/observe_io_boundary.sio) echo 'error[E036] cannot print Unobserved<T>'; exit 1 ;;
  check:*/borrow_call_conflict_explicit.sio)
    echo 'error[E038] cannot borrow exclusively while other borrows are active'; exit 1 ;;
  check:*/knowledge_no_silent_unwrap.sio) printf 'error[E001] mismatch\n   = found Knowledge<f64>\n'; exit 1 ;;
  check:*/epistemic_epsilon_mismatch.sio) echo 'error[E170] requires `with Epistemic`'; exit 1 ;;
  check:*) exit 0 ;;
  *) exit 2 ;;
esac
STUB
chmod +x "$tmp/souc"
export STRUCT_OUTPUT='7\n' CODE=E035 MESSAGE='effect not declared' RC=1

expect() {
  local rc=0
  bash scripts/ci/serious_language_conformance_gate.sh >"$tmp/log" 2>&1 || rc=$?
  if [[ "$rc" != "$1" ]] || ! grep -Fq "$2" "$tmp/log"; then
    cat "$tmp/log" >&2
    echo "Expected exit $1 and '$2', got $rc" >&2
    exit 1
  fi
}

cp "$manifest" "$tmp/cases.tsv"
expect 0 'failed=0'
for output in '17\n' '7\nextra\n' '7\n\n' '7' ''; do
  STRUCT_OUTPUT="$output" expect 1 'FAIL core-struct-run'
done
CODE=E999 expect 1 'FAIL effects-missing-diagnostic'
MESSAGE='unrelated error' expect 1 'FAIL effects-missing-diagnostic'
for rc in 0 124 139; do
  RC="$rc" expect 1 'FAIL effects-missing-diagnostic'
done
head -1 "$manifest" >"$tmp/cases.tsv"
expect 2 'Empty conformance manifest'
sed '/^core-struct-run/d' "$manifest" >"$tmp/cases.tsv"
expect 2 'Missing required cases: core-struct-run'
sed -n '/^core-struct-run/p' "$manifest" >>"$tmp/cases.tsv"
sed -n '/^core-struct-run/p' "$manifest" >>"$tmp/cases.tsv"
expect 2 'Duplicate case id: core-struct-run'
echo 'Conformance controls passed'
