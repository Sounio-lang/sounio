#!/usr/bin/env bash
# Contract gate for the retired implicit `souc <src.sio> <out>` form.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK_DIR="$(mktemp -d /tmp/sounio-souc-raw-form-XXXXXX)"
trap 'rm -rf "$WORK_DIR"' EXIT

SOURCE="$ROOT_DIR/examples/hello.sio"
RAW_OUT="$WORK_DIR/raw.elf"
LEGACY_OUT="$WORK_DIR/legacy.elf"
VERB_OUT="$WORK_DIR/verb.elf"
BARE_OUT="$WORK_DIR/bare-o.elf"
RAW_LOG="$WORK_DIR/raw.log"
LEGACY_LOG="$WORK_DIR/legacy.log"
VERB_LOG="$WORK_DIR/verb.log"
BARE_LOG="$WORK_DIR/bare-o.log"

fail() {
  echo "[souc-raw-form] FAIL: $*" >&2
  exit 1
}

set +e
env -u SOUNIO_SOUC_ENGINE -u SOUNIO_SOUC_BIN \
  "$ROOT_DIR/bin/souc" "$SOURCE" "$RAW_OUT" >"$RAW_LOG" 2>&1
RAW_RC=$?
set -e

[[ "$RAW_RC" -eq 2 ]] || {
  cat "$RAW_LOG" >&2
  fail "default raw form returned rc=$RAW_RC, expected rc=2"
}
grep -Fqx \
  "souc: refused: raw form 'souc <src.sio> <out>' no longer runs lean_single implicitly; use: souc compile <src.sio> -o <out>" \
  "$RAW_LOG" || {
  cat "$RAW_LOG" >&2
  fail "default raw form did not print the refusal diagnostic"
}
grep -Fq 'SOUNIO_SOUC_ENGINE=lean_single' "$RAW_LOG" || {
  cat "$RAW_LOG" >&2
  fail "default raw form did not name the explicit bootstrap engine"
}
[[ ! -e "$RAW_OUT" ]] || fail "refused raw form wrote an output artifact"

set +e
env -u SOUNIO_SOUC_ENGINE -u SOUNIO_SOUC_BIN \
  "$ROOT_DIR/bin/souc" "$SOURCE" -o "$BARE_OUT" >"$BARE_LOG" 2>&1
BARE_RC=$?
set -e

[[ "$BARE_RC" -eq 2 ]] || {
  cat "$BARE_LOG" >&2
  fail "bare -o form returned rc=$BARE_RC, expected rc=2"
}
grep -Fq "souc: refused: bare form 'souc $SOURCE -o …'" "$BARE_LOG" || {
  cat "$BARE_LOG" >&2
  fail "bare -o form did not retain its refusal diagnostic"
}
[[ ! -e "$BARE_OUT" ]] || fail "bare -o form wrote an output artifact"

env -u SOUNIO_SOUC_BIN SOUNIO_SOUC_ENGINE=lean_single \
  "$ROOT_DIR/bin/souc" "$SOURCE" "$LEGACY_OUT" >"$LEGACY_LOG" 2>&1 || {
  cat "$LEGACY_LOG" >&2
  fail "explicit lean_single raw form failed"
}
[[ -s "$LEGACY_OUT" ]] || fail "explicit lean_single raw form produced no artifact"

env -u SOUNIO_SOUC_ENGINE -u SOUNIO_SOUC_BIN \
  "$ROOT_DIR/bin/souc" compile "$SOURCE" -o "$VERB_OUT" >"$VERB_LOG" 2>&1 || {
  cat "$VERB_LOG" >&2
  fail "verb form failed"
}
[[ -x "$VERB_OUT" ]] || fail "verb form produced no executable"

echo "SOUC_RAW_FORM_REFUSAL_PASS raw_rc=$RAW_RC bare_o_rc=$BARE_RC explicit_engine=pass verb=pass"
