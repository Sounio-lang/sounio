#!/usr/bin/env bash
# Classify #854 without weakening real cross-module privacy diagnostics.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../lib/classify_compile.sh
source "$ROOT_DIR/scripts/lib/classify_compile.sh"
MADAROS="${SOUNIO_MADAROS_VISIBILITY_CONTEXT_BIN:-$ROOT_DIR/bin/madaros}"
RAW_MADAROS="${MADAROS_RAW_BIN:-}"
KEEP_WORK="${SOUNIO_MADAROS_VISIBILITY_CONTEXT_KEEP:-0}"
EXPECT="${SOUNIO_MADAROS_VISIBILITY_CONTEXT_EXPECT:-classify}"

fail() {
  echo "[madaros-visibility-context] FAIL: $*" >&2
  exit 1
}

if [[ -n "${SOUNIO_MADAROS_VISIBILITY_CONTEXT_DIR:-}" ]]; then
  WORK="$SOUNIO_MADAROS_VISIBILITY_CONTEXT_DIR"
  [[ ! -e "$WORK" ]] || fail "refusing existing gate directory: $WORK"
  mkdir "$WORK" || fail "could not create gate directory: $WORK"
else
  WORK="$(mktemp -d /tmp/sounio-madaros-visibility-context.XXXXXX)"
fi

if [[ "$KEEP_WORK" != "1" ]]; then
  trap 'rm -rf "$WORK"' EXIT
fi

case "$EXPECT" in
  classify|baseline|resolved) ;;
  *) fail "invalid SOUNIO_MADAROS_VISIBILITY_CONTEXT_EXPECT=$EXPECT" ;;
esac

[[ -x "$MADAROS" ]] || fail "Madaros wrapper is missing or not executable: $MADAROS"
[[ -n "$RAW_MADAROS" ]] || fail "MADAROS_RAW_BIN must name an explicit current-source Madaros ELF"
[[ -x "$RAW_MADAROS" ]] || fail "explicit current-source Madaros is missing or not executable: $RAW_MADAROS"

is_fatal_log() {
  grep -Eiq 'segmentation fault|core dumped|terminated by signal|fatal:|bus error|illegal instruction' "$1"
}

count_marker() {
  local marker="$1"
  local log="$2"
  grep -Fc "$marker" "$log" || true
}

classify_context_check() {
  local label="$1"
  local source="$2"
  local expected_e175="$3"
  local log="$WORK/$label.check.log"
  local rc=0

  set +e
  MADAROS_RAW_BIN="$RAW_MADAROS" "$MADAROS" check "$source" >"$log" 2>&1
  rc=$?
  set -e

  is_fatal_log "$log" && {
    cat "$log" >&2
    fail "$label produced a fatal compiler/runtime log"
  }

  local e175_count
  local message_count
  local diagnostic_count
  e175_count="$(count_marker 'error[E175' "$log")"
  message_count="$(count_marker 'function is private in its defining module' "$log")"
  diagnostic_count="$(count_marker 'error[E' "$log")"

  if [[ "$rc" -eq 0 ]]; then
    [[ "$diagnostic_count" -eq 0 ]] || fail "$label returned 0 while still emitting compiler diagnostics"
    [[ "$message_count" -eq 0 ]] || fail "$label returned 0 while still emitting the E175 message"
    grep -Fq 'check: OK' "$log" || {
      cat "$log" >&2
      fail "$label returned 0 without the check success marker"
    }
    CASE_STATE="resolved"
    return 0
  fi

  if [[ "$rc" -eq 1 && "$diagnostic_count" -eq "$expected_e175" && "$e175_count" -eq "$expected_e175" && "$message_count" -eq "$expected_e175" ]]; then
    grep -Fq 'run_check_mode: verdict=1' "$log" || {
      cat "$log" >&2
      fail "$label emitted E175 without the visibility-preflight verdict"
    }
    CASE_STATE="baseline"
    return 0
  fi

  cat "$log" >&2
  fail "$label was neither the exact #854 baseline nor the contextual-lookup result (rc=$rc diagnostics=$diagnostic_count E175=$e175_count message=$message_count)"
}

expect_context_runtime() {
  local label="$1"
  local source="$2"
  local pass_marker="$3"
  local log="$WORK/$label.run.log"
  local rc=0

  set +e
  MADAROS_RAW_BIN="$RAW_MADAROS" "$MADAROS" run "$source" >"$log" 2>&1
  rc=$?
  set -e

  is_fatal_log "$log" && {
    cat "$log" >&2
    fail "$label produced a fatal compiler/runtime log after clean check"
  }
  [[ "$rc" -eq 0 ]] || {
    cat "$log" >&2
    fail "$label checked clean but runtime returned rc=$rc"
  }
  [[ "$(count_marker 'error[E' "$log")" -eq 0 ]] || {
    cat "$log" >&2
    fail "$label runtime emitted compiler diagnostics after clean check"
  }
  grep -Fxq "$pass_marker" "$log" || {
    cat "$log" >&2
    fail "$label runtime returned 0 without its exact marker"
  }
}

expect_private_rejection() {
  local label="$1"
  local source="$2"
  local code="$3"
  local message="$4"
  local log="$WORK/$label.log"
  local rc=0

  set +e
  MADAROS_RAW_BIN="$RAW_MADAROS" "$MADAROS" check "$source" >"$log" 2>&1
  rc=$?
  set -e

  is_fatal_log "$log" && {
    cat "$log" >&2
    fail "$label produced a fatal compiler log"
  }
  [[ "$rc" -eq 1 ]] || {
    cat "$log" >&2
    fail "$label must reject with rc=1, got rc=$rc"
  }
  # rc alone is not a refusal: a crash, timeout or OOM kill is not one (#2425).
  sounio_expect_failed_exit "$rc" "$log" || { cat "$log" >&2; fail "$label: not a clean refusal: $(sounio_refusal_reason)"; }
  [[ "$(count_marker 'error[E' "$log")" -eq 1 ]] || {
    cat "$log" >&2
    fail "$label must emit exactly one compiler diagnostic"
  }
  [[ "$(count_marker "error[$code" "$log")" -eq 1 ]] || {
    cat "$log" >&2
    fail "$label must emit exactly one $code diagnostic"
  }
  [[ "$(count_marker "$message" "$log")" -eq 1 ]] || {
    cat "$log" >&2
    fail "$label must emit exactly one canonical privacy message"
  }
}

expect_clean_check() {
  local label="$1"
  local source="$2"
  local log="$WORK/$label.log"
  local rc=0

  set +e
  MADAROS_RAW_BIN="$RAW_MADAROS" "$MADAROS" check "$source" >"$log" 2>&1
  rc=$?
  set -e

  is_fatal_log "$log" && {
    cat "$log" >&2
    fail "$label produced a fatal compiler log"
  }
  [[ "$rc" -eq 0 ]] || {
    cat "$log" >&2
    fail "$label is a valid program and must check clean, got rc=$rc"
  }
  [[ "$(count_marker 'error[E' "$log")" -eq 0 ]] || {
    cat "$log" >&2
    fail "$label must emit no compiler diagnostic"
  }
  grep -Fq 'check: OK' "$log" || {
    cat "$log" >&2
    fail "$label returned 0 without the check success marker"
  }
}

FIXTURES="$ROOT_DIR/tests/compiler/madaros_visibility_context"
classify_context_check single "$FIXTURES/duplicate_private_single_main.sio" 1
single_state="$CASE_STATE"
classify_context_check matrix18 "$FIXTURES/duplicate_private_18_main.sio" 18
matrix_state="$CASE_STATE"

[[ "$single_state" == "$matrix_state" ]] || {
  fail "partial contextual lookup: single=$single_state matrix18=$matrix_state"
}

runtime_state="not-run-baseline"
if [[ "$single_state" == resolved ]]; then
  expect_context_runtime single "$FIXTURES/duplicate_private_single_main.sio" \
    'PASS duplicate_private_single_context'
  expect_context_runtime matrix18 "$FIXTURES/duplicate_private_18_main.sio" \
    'PASS duplicate_private_18_context'
  runtime_state="pass"
fi

expect_private_rejection private-fn \
  "$ROOT_DIR/tests/multimodule/visibility_fn_private_main.sio" E175 \
  'function is private in its defining module'
# Copilot review (PR #2515): tests/multimodule/visibility_fn_private_specialized_generic_*.sio
# (added earlier in this same review) was never wired into any CI gate --
# the standard suite only enumerates top-level tests/run-pass and
# tests/compile-fail fixtures, so this multimodule pair never actually ran.
# It exercises a DIFFERENT code path than private-fn above: instantiating
# a generic (identity::<i64>) forces check_items_verdict_boot4_with_module_map
# (self-hosted/check/mod.sio), the specialized checking path, instead of
# the ordinary check_modules_verdict_boot4_with_visibility -- the fix this
# round of the review is actually about only applies on that specialized
# path, so private-fn's own passing here would not have caught a
# regression back to the empty-path bypass this fixture targets.
expect_private_rejection private-fn-specialized-generic \
  "$ROOT_DIR/tests/multimodule/visibility_fn_private_specialized_generic_main.sio" E175 \
  'function is private in its defining module'
expect_private_rejection private-struct \
  "$ROOT_DIR/tests/multimodule/visibility_struct_private_main.sio" E176 \
  'struct constructor is private in its defining module'
# Copilot review (PR #2515), comment 4109697757: spec_get_or_create_struct_instance
# (self-hosted/check/specializer.sio) never registered a monomorphized
# generic struct clone's mangled symbol under its template's owner module
# (unlike spec_finish_fn_item's equivalent registration for synthesized
# FUNCTION symbols), so a PRIVATE generic struct's clone got the
# not-found sentinel for its defining_module_id and
# checker_struct_visible_inplace fell back to comparing two empty
# AstPaths on the specialized checking path -- silently granting
# cross-module construction. Same rationale as private-fn-specialized-generic
# above, for structs instead of functions.
expect_private_rejection private-struct-specialized-generic \
  "$ROOT_DIR/tests/multimodule/visibility_struct_private_specialized_generic_main.sio" E176 \
  'struct constructor is private in its defining module'
# ADR-034 decision 10 (PR #3824), CI run 47433330158: the checker types the
# result of a cross-module turbofish call as TyUnknown, so `Big { x: n }` is an
# instance at an unresolved argument. The injective name spells it `_Mq`; a
# refusal here (E324) rejected this VALID program, and on the fixture above it
# stacked a second diagnostic on the one E176 this gate requires.
expect_clean_check unresolved-arg-instance \
  "$ROOT_DIR/tests/multimodule/mangle_unresolved_arg_main.sio"
expect_private_rejection private-enum \
  "$ROOT_DIR/tests/multimodule/visibility_enum_private_main.sio" E177 \
  'enum constructor is private in its defining module'
# Copilot review (PR #2515), comment 4109793910: checker_enum_visible_inplace
# had no authoritative resolved-module-id denial (unlike the sibling fix
# already applied to functions and structs above), so a PRIVATE enum's own
# constructor stayed accessible cross-module on the specialized checking
# path. Unlike structs, generic enums are never monomorphized/cloned by
# the specializer, so this needed no analogous module-attribution fix at
# the specializer level -- just the same deny-on-mismatch rule. Same
# rationale as private-fn/struct-specialized-generic above, for enums.
expect_private_rejection private-enum-specialized-generic \
  "$ROOT_DIR/tests/multimodule/visibility_enum_private_specialized_generic_main.sio" E177 \
  'enum constructor is private in its defining module'
# Copilot review (PR #2515), comment 4109848820: checker_field_visible_inplace
# now denies a real module-id mismatch too, matching the fn/struct/enum
# siblings above -- the established fixture that used to rely on the
# empty-path bypass (madaros_module_qualified_generic_call.sio) had its
# GBig<F> fields made pub instead, closing the access-control hole rather
# than continuing to codify it.
expect_private_rejection private-field-specialized-generic \
  "$ROOT_DIR/tests/multimodule/visibility_field_private_specialized_generic_main.sio" E259 \
  'struct field is private in its defining module'

echo "[madaros-visibility-context] receipt issue=854 context_state=$single_state runtime_state=$runtime_state single_e175=$([[ "$single_state" == baseline ]] && echo 1 || echo 0) matrix_e175=$([[ "$matrix_state" == baseline ]] && echo 18 || echo 0) true_private_fn=E175 true_private_struct=E176 true_private_enum=E177"

if [[ "$EXPECT" == baseline && "$single_state" != baseline ]]; then
  fail "expected the pinned baseline, got $single_state"
fi
if [[ "$EXPECT" == resolved && "$single_state" != resolved ]]; then
  echo '[madaros-visibility-context] BLOCKED BLK-20260713-MADAROS-EISA-E5-VISIBILITY-E175: contextual module binding lookup is not implemented' >&2
  exit 1
fi

if [[ "$single_state" == baseline ]]; then
  echo '[madaros-visibility-context] KNOWN_BLOCKER: name-only lookup selects a private same-name binding from the wrong module'
else
  echo '[madaros-visibility-context] PASS: contextual lookup preserves same-name private bindings and real private access remains rejected'
fi
