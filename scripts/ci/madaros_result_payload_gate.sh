#!/usr/bin/env bash
# Focused CI gate for KL-20 builtin Result<T, E> 1-word scalar payload slice.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
source "$ROOT_DIR/scripts/lib/classify_compile.sh"

MADAROS="${MADAROS_RAW_BIN:-${MADAROS_BIN:-$ROOT_DIR/bin/madaros}}"
if [[ ! -x "$MADAROS" ]]; then
  echo "[result-payload-gate] error: Madaros binary not executable: $MADAROS" >&2
  exit 2
fi
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/madaros-result-gate-XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

fail() { echo "[result-payload-gate] FAIL: $*" >&2; exit 1; }
pass() { echo "[result-payload-gate] PASS: $*"; }

echo "[result-payload-gate] madaros=$MADAROS"

# 1. Positive run-pass witness
POS="$ROOT_DIR/tests/run-pass/result_builtin_scalar_slice.sio"
ELF="$WORK/result_builtin_scalar_slice.elf"
"$MADAROS" compile "$POS" -o "$ELF" >"$WORK/pos.compile.log" 2>&1 || {
  cat "$WORK/pos.compile.log" >&2
  fail "compile $POS"
}
chmod +x "$ELF"
set +e
OUT="$("$ELF" 2>&1)"
RRC=$?
set -e
if [[ "$RRC" -ne 0 || "$OUT" != *"RESULT_SLICE_OK"* ]]; then
  fail "unexpected output from $POS (rc=$RRC): [$OUT]"
fi
pass "run-pass result_builtin_scalar_slice (RESULT_SLICE_OK)"

# 2. Typecheck compile-fail pins (E278, E279, E280, E009 turbofish mismatch, bare Result / wrong arity)
check_cf() {
  local src="$1"
  local name
  name="$(basename "$src" .sio)"
  local pattern
  pattern="$(sed -n 's/^\/\/@ error-pattern:[[:space:]]*//p' "$src" | head -n 1)"
  [[ -n "$pattern" ]] || fail "$name: missing //@ error-pattern"
  local log="$WORK/$name.check.log"
  set +e
  "$MADAROS" check "$src" >"$log" 2>&1
  local crc=$?
  set -e
  if [[ "$crc" -eq 0 ]]; then
    fail "$name: unexpectedly passed check"
  fi
  if ! grep -qF "$pattern" "$log"; then
    cat "$log" >&2 || true
    fail "$name: missing expected pattern [$pattern] (rc=$crc)"
  fi
  pass "check-fail $name ($pattern)"
}

check_cf "$ROOT_DIR/tests/compile-fail/result_pat_arity_e278.sio"
check_cf "$ROOT_DIR/tests/compile-fail/result_eq_e279.sio"
check_cf "$ROOT_DIR/tests/compile-fail/result_non_exhaustive_e280.sio"
check_cf "$ROOT_DIR/tests/compile-fail/result_turbofish_mismatch.sio"

# 3. Bare `Result` type annotation (0 type args) & wrong turbofish arity (1 arg)
cat > "$WORK/result_bare_annot.sio" <<'EOF'
fn f(x: Result) -> i32 { 0 }
fn main() -> i32 { 0 }
EOF
set +e
"$MADAROS" check "$WORK/result_bare_annot.sio" >"$WORK/bare.log" 2>&1
brc=$?
set -e
if [[ "$brc" -eq 0 ]] || ! grep -qF "E318" "$WORK/bare.log"; then
  cat "$WORK/bare.log" >&2 || true
  fail "bare Result annotation did not fail with E318 (rc=$brc)"
fi
pass "check-fail bare Result annotation (E318)"

cat > "$WORK/result_turbofish_arity.sio" <<'EOF'
fn main() -> i32 {
    let r = Result::<i64>::Ok(1)
    0
}
EOF
set +e
"$MADAROS" check "$WORK/result_turbofish_arity.sio" >"$WORK/arity.log" 2>&1
arc=$?
set -e
if [[ "$arc" -eq 0 ]] || ! grep -qF "E318" "$WORK/arity.log"; then
  cat "$WORK/arity.log" >&2 || true
  fail "Result::<i64>::Ok(1) did not fail with E318 (rc=$arc)"
fi
pass "check-fail Result::<i64>::Ok(1) arity (E318)"

# 4. Non-1-word payload refusal at compile time
NS="$ROOT_DIR/tests/compile-fail/result_non_scalar_payload.sio"
set +e
"$MADAROS" compile "$NS" -o "$WORK/non_scalar.elf" >"$WORK/ns.log" 2>&1
nsrc=$?
set -e
if [[ "$nsrc" -eq 0 ]] || ! grep -qF "Result payload must be a 1-word scalar" "$WORK/ns.log"; then
  cat "$WORK/ns.log" >&2 || true
  fail "result_non_scalar_payload did not refuse cleanly (rc=$nsrc)"
fi
pass "compile-fail result_non_scalar_payload"

echo "MADAROS_RESULT_PAYLOAD_GATE_OK"
