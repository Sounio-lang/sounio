#!/usr/bin/env bash
# KL-23 residual closure gate: verify non-generic type aliases in turbofish and
# bracket generic arguments expand consistently in Madaros's specializer and
# checker (including chained aliases, reference aliases, method calls on W<Num>,
# and mk::<Num>/mk::<i64> deduplication).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

MADAROS="${MADAROS_RAW_BIN:-${SOUNIO_MADAROS_BIN:-$ROOT_DIR/bin/madaros-linux-x86_64}}"
[[ -x "$MADAROS" ]] || { echo "[kl23-type-alias-gate] FAIL: Madaros not executable: $MADAROS" >&2; exit 2; }

SRC="$ROOT_DIR/tests/run-pass/mangle_type_alias_turbofish.sio"
[[ -f "$SRC" ]] || { echo "[kl23-type-alias-gate] FAIL: missing witness $SRC" >&2; exit 2; }

WORK="$(mktemp -d "${TMPDIR:-/tmp}/madaros-kl23-ta.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

ulimit -s 1048576 2>/dev/null || true

# Optional RED control when caller supplies the pre-fix Madaros binary.
if [[ -n "${MADAROS_OLD_BIN:-}" ]]; then
  [[ -x "$MADAROS_OLD_BIN" ]] || { echo "[kl23-type-alias-gate] FAIL: MADAROS_OLD_BIN not executable: $MADAROS_OLD_BIN" >&2; exit 2; }
  set +e
  "$MADAROS_OLD_BIN" check "$SRC" >"$WORK/old.out" 2>&1
  old_rc=$?
  set -e
  if [[ $old_rc -eq 0 ]]; then
    echo "[kl23-type-alias-gate] FAIL: pre-fix binary unexpectedly accepted $SRC" >&2
    exit 1
  fi
  echo "[kl23-type-alias-gate] PASS RED control on old binary (rc=$old_rc)"
fi

ELF="$WORK/mangle_type_alias_turbofish.elf"
"$MADAROS" check "$SRC" >"$WORK/check.out" 2>&1 || {
  cat "$WORK/check.out" >&2
  echo "[kl23-type-alias-gate] FAIL: check failed on $MADAROS" >&2
  exit 1
}
"$MADAROS" compile "$SRC" -o "$ELF" >"$WORK/compile.out" 2>&1 || {
  cat "$WORK/compile.out" >&2
  echo "[kl23-type-alias-gate] FAIL: compile failed on $MADAROS" >&2
  exit 1
}
chmod +x "$ELF"
OUT="$(timeout 30 "$ELF" 2>"$WORK/run.err")" || {
  cat "$WORK/run.err" >&2 || true
  echo "[kl23-type-alias-gate] FAIL: run failed on $MADAROS" >&2
  exit 1
}
if ! grep -qxF "KL23_TYPE_ALIAS_TURBOFISH_OK" <<<"$OUT"; then
  echo "[kl23-type-alias-gate] FAIL: unexpected stdout: [$OUT]" >&2
  exit 1
fi
echo "[kl23-type-alias-gate] PASS: $OUT"
