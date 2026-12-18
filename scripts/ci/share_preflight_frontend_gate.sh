#!/usr/bin/env bash
# Regression gate for the explicit preflight -> native-front-half handoff.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
. "$ROOT_DIR/scripts/lib/gate_assert.sh"
gate_name "share_preflight_frontend_gate"
MADAROS="${SOUNIO_SHARE_PREFLIGHT_MADAROS:-${MADAROS_RAW_BIN:-$ROOT_DIR/bin/madaros}}"
WORK="$(mktemp -d /tmp/sounio-share-preflight.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT

fail() {
  echo "[share-preflight-frontend] FAIL: $*" >&2
  exit 1
}

[[ -x "$MADAROS" ]] || fail "missing executable: $MADAROS"

MAIN="$ROOT_DIR/self-hosted/compiler/main.sio"
FRONTEND="$ROOT_DIR/self-hosted/compiler/module_frontend.sio"
grep -Fq 'compiler_visibility_preflight_with_handoff' "$MAIN" || fail "main compiler has no explicit preflight handoff"
grep -Fq 'module_frontend_compile_imported_to_file_for_target_with_preflight' "$FRONTEND" || fail "front-half has no preflight consumer"
grep -Fq 'share-preflight: parsed_modules=' "$FRONTEND" || fail "missing parse-count receipt"
grep -Fq 'share-preflight: typecheck_count=1' "$FRONTEND" || fail "missing one-typecheck receipt"
grep -Fq 'native-v2-compile failed: visibility preflight' "$MAIN" || fail "native-v2 failure diagnostic was removed"

run_compile() {
  local label="$1"
  local source="$2"
  local output="$WORK/$label.elf"
  local log="$WORK/$label.log"
  local rc=0
  set +e
  "$MADAROS" compile "$source" -o "$output" >"$log" 2>&1
  rc=$?
  set -e
  printf '%s\t%s\t%s\n' "$label" "$rc" "$log"
}

valid_line="$(run_compile valid "$ROOT_DIR/tests/multimodule/visibility_enum_pub_main.sio")"
valid_log="$(cut -f3 <<<"$valid_line")"
valid_rc="$(cut -f2 <<<"$valid_line")"
require_nonempty "$valid_log" "valid compile log path"
require_nonempty "$valid_rc" "valid compile rc"
[[ "$valid_rc" == 0 ]] || { cat "$valid_log" >&2; fail "valid multi-module compile returned rc=$valid_rc"; }
grep -Fq 'share-preflight: parsed_modules=' "$valid_log" || { cat "$valid_log" >&2; fail "valid compile omitted parse receipt"; }
grep -Fq 'share-preflight: typecheck_count=1' "$valid_log" || { cat "$valid_log" >&2; fail "valid compile omitted typecheck receipt"; }

invalid_line="$(run_compile private "$ROOT_DIR/tests/multimodule/visibility_fn_private_main.sio")"
invalid_log="$(cut -f3 <<<"$invalid_line")"
invalid_rc="$(cut -f2 <<<"$invalid_line")"
require_nonempty "$invalid_log" "invalid compile log path"
require_nonempty "$invalid_rc" "invalid compile rc"
[[ "$invalid_rc" == 1 ]] || { cat "$invalid_log" >&2; fail "visibility refusal returned rc=$invalid_rc"; }
grep -Fq 'note: preflight covers module-closure parsing' "$invalid_log" || {
  cat "$invalid_log" >&2
  fail "visibility refusal lost module-closure diagnostic note"
}

echo "SHARE_PREFLIGHT_FRONTEND_GATE_OK"
