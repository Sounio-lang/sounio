#!/usr/bin/env bash
# ADR draft "check generics before specializing them" (S2, S3a, default-on):
# the bodies of generic fns that nothing instantiates are type-checked, in the
# single-module lane, the specialized multi-module lane and the ontology
# side-table-cache verdict. On by default (the last case below checks the unset
# variable); SOUNIO_CHECK_GENERIC_BODIES=0 restores the old acceptance. Fixtures: tests/generic_body_check/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export SOUNIO_STDLIB_PATH="$ROOT/stdlib"
unset SOUNIO_SOUC_ENGINE SOUNIO_CHECK_GENERIC_BODIES || true
SOUC="${SOUC:-$ROOT/bin/souc}"
T=tests/generic_body_check
OUT="$(mktemp -d)"; trap 'rm -rf "$OUT"' EXIT
fail() { echo "FAIL: $*"; exit 1; }

echo "== generic_body_check_gate =="

# compile_run <gate 0|1> <src> <sentinel>: compiles, runs, sentinel printed.
compile_run() {
  local g="$1" src="$2" sentinel="$3" name; name="$(basename "$src" .sio).g$1"
  if ! SOUNIO_CHECK_GENERIC_BODIES="$g" "$SOUC" compile "$src" -o "$OUT/$name.elf" >"$OUT/$name.log" 2>&1; then
    tail -30 "$OUT/$name.log"; fail "gate=$g: $src was refused"
  fi
  chmod +x "$OUT/$name.elf"
  "$OUT/$name.elf" >"$OUT/$name.run" 2>&1 || { cat "$OUT/$name.run"; fail "gate=$g: $src did not run"; }
  grep -qF "$sentinel" "$OUT/$name.run" || { cat "$OUT/$name.run"; fail "gate=$g: $src lost $sentinel"; }
}

# refused <gate> <src> <pattern...>: compile refused, each pattern in the log.
refused() {
  local g="$1" src="$2"; shift 2
  local name; name="$(basename "$src" .sio).refused.g$g"
  local rc=0
  SOUNIO_CHECK_GENERIC_BODIES="$g" "$SOUC" compile "$src" -o "$OUT/$name.elf" >"$OUT/$name.log" 2>&1 || rc=$?
  if [[ $rc -eq 0 ]]; then tail -30 "$OUT/$name.log"; fail "gate=$g: $src was accepted"; fi
  # A signal exit is a crash, not a refusal: it cannot witness a diagnostic.
  if [[ $rc -ge 128 ]]; then tail -30 "$OUT/$name.log"; fail "gate=$g: $src crashed (rc=$rc)"; fi
  local p
  for p in "$@"; do
    grep -qE "$p" "$OUT/$name.log" || { tail -30 "$OUT/$name.log"; fail "gate=$g: $src refused without /$p/"; }
  done
}

# check_errors <gate> <src> <expect: none|pattern>: `souc check`. none: exit 0 and no
# diagnostic. pattern: a non-signal failure exit and the diagnostic in the output.
check_errors() {
  local g="$1" src="$2" want="$3" name rc=0; name="$(basename "$src" .sio).check.g$1"
  SOUNIO_CHECK_GENERIC_BODIES="$g" "$SOUC" check "$src" >"$OUT/$name.log" 2>&1 || rc=$?
  if [[ "$want" == none ]]; then
    if [[ $rc -ne 0 ]] || grep -qE '^error\[' "$OUT/$name.log"; then
      tail -30 "$OUT/$name.log"; fail "gate=$g: check $src failed (rc=$rc)"
    fi
  else
    if [[ $rc -eq 0 || $rc -ge 128 ]]; then tail -30 "$OUT/$name.log"; fail "gate=$g: check $src exited rc=$rc"; fi
    grep -qE "$want" "$OUT/$name.log" || { tail -30 "$OUT/$name.log"; fail "gate=$g: check $src missed /$want/"; }
  fi
}

# Single module. `souc compile` already refuses this body (its lane checks the
# unspecialized program); `souc check` accepted it, so check and compile
# disagreed. With the gate, check reports it too.
refused 0 $T/unused_broken.sio '^error\[E001\].*::broken '
refused 1 $T/unused_broken.sio '^error\[E001\].*::broken ' '^error\[E008\].*::broken '
check_errors 1 $T/unused_broken.sio '^error\[E001\].*::broken '

# Specialized multi-module lane: an instantiation of `wrap` elsewhere routes the
# program there, and both check and compile accepted the unused body. With the
# gate it is reported, in its declaring module.
compile_run 0 $T/mm_main.sio GBC_MM_BROKEN_RAN
refused 1 $T/mm_main.sio '^error\[E001\].*mm_helper::broken '
check_errors 1 $T/mm_main.sio '^error\[E001\].*mm_helper::broken '

# Valid control: an unused body calling a private fn of its own module.
compile_run 0 $T/mm_valid_main.sio GBC_MM_VALID_RAN
compile_run 1 $T/mm_valid_main.sio GBC_MM_VALID_RAN

# An instantiation that replaces a generic callee by its concrete clone must not
# make an unused generic body calling that callee look ill-typed.
compile_run 0 $T/instantiated_struct.sio GBC_INSTANTIATED_STRUCT_RAN
compile_run 1 $T/instantiated_struct.sio GBC_INSTANTIATED_STRUCT_RAN
check_errors 1 $T/instantiated_struct.sio none

# Ontology: a subclass value passed to a parent-class parameter inside an
# unused generic body is valid (ontology declarations stay visible).
check_errors 1 $T/onto_bridge.sio none
compile_run 1 $T/onto_bridge.sio S2_ONTO_BRIDGE_OK

# Ontology side-table-cache verdict also checks the unused bodies.
check_errors 1 $T/sidecar_broken.sio '^error\[E001\].*::broken '

# S3b review witnesses (PR #3792). Each was refused, or wrongly accepted, by a
# previous head of the branch; main accepts the valid ones.
compile_run 1 $T/s3b_nested_main.sio W4_NESTED_GENERIC_FIELD_OK
check_errors 1 $T/s3b_nested_main.sio none
compile_run 1 $T/s3b_infer_main.sio W5_INFERRED_CALL_OK
check_errors 1 $T/s3b_infer_main.sio none
compile_run 1 $T/s3b_phantom.sio S3B_PHANTOM_OK
check_errors 1 $T/s3b_phantom.sio none
compile_run 1 $T/s3b_method_own_param.sio S3B_METHOD_OWN_PARAM_OK
check_errors 1 $T/s3b_method_own_param.sio none
check_errors 1 $T/s3b_bound_broken.sio '^error\[E315\].*s3b_bound_broken::user '
compile_run 1 $T/s3b_bound_valid.sio GBC_BOUND_VALID_RAN
compile_run 1 $T/s3b_method_capture.sio S3B_METHOD_CAPTURE_OK
check_errors 1 $T/s3b_method_capture.sio none
check_errors 1 $T/s3b_method_capture_broken.sio '^error\[E008\].*s3b_method_capture_broken::user '
compile_run 1 $T/s3b_borrowed_bound.sio S3B_BORROWED_BOUND_OK
check_errors 1 $T/s3b_borrowed_bound.sio none
compile_run 1 $T/s3b_qual_main.sio S3B_QUALIFIED_INFER_OK
check_errors 1 $T/s3b_qual_main.sio none
compile_run 1 $T/s3b_fnarg_main.sio S3B_FNARG_INFER_OK
check_errors 1 $T/s3b_fnarg_main.sio none
check_errors 1 $T/s3b_fnarg_broken.sio '^error\[E009\].*s3b_fnarg_broken::main '
compile_run 1 $T/s3b_assoc_main.sio S3B_ASSOC_INFER_OK
check_errors 1 $T/s3b_assoc_main.sio none
compile_run 1 $T/s3b_pair_main.sio S3B_PAIR_ORDER_OK
check_errors 1 $T/s3b_pair_main.sio none

# E13 surface negative witnesses (ADR-033, N1..N4 explicit turbofish).
refused 1 $T/s3b_method_capture_bound_broken.sio '^error\[E315\].*s3b_method_capture_bound_broken::user '
check_errors 1 $T/s3b_method_capture_bound_broken.sio '^error\[E315\].*s3b_method_capture_bound_broken::user '
refused 1 $T/s3b_borrowed_bound_broken.sio '^error\[E315\].*s3b_borrowed_bound_broken::user '
check_errors 1 $T/s3b_borrowed_bound_broken.sio '^error\[E315\].*s3b_borrowed_bound_broken::user '
refused 1 $T/s3b_qual_bound_main.sio '^error\[E315\].*s3b_qual_bound_mid::g '
check_errors 1 $T/s3b_qual_bound_main.sio '^error\[E315\].*s3b_qual_bound_mid::g '
refused 1 $T/s3b_phantom_turbofish_bound_broken.sio '^error\[E315\].*s3b_phantom_turbofish_bound_broken::user '
check_errors 1 $T/s3b_phantom_turbofish_bound_broken.sio '^error\[E315\].*s3b_phantom_turbofish_bound_broken::user '

# Default: with the variable unset the check runs.
unset SOUNIO_CHECK_GENERIC_BODIES
rc=0
"$SOUC" check $T/unused_broken.sio >"$OUT/default.log" 2>&1 || rc=$?
if [[ $rc -eq 0 || $rc -ge 128 ]]; then
  tail -30 "$OUT/default.log"; fail "unset: check exited rc=$rc (expected a non-signal failure: on by default)"
fi
grep -qE '^error\[E001\].*::broken ' "$OUT/default.log" || { tail -30 "$OUT/default.log"; fail "unset: missed E001 in broken"; }

echo "GENERIC_BODY_CHECK_GATE_OK"
