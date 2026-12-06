#!/usr/bin/env bash
# bootstrap_memory_cert_gate.sh — Gen0 seed + Gen1 from-source cert + verify chain
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
. "$ROOT/scripts/lib/gate_assert.sh"
gate_name "bootstrap_memory_cert_gate"

EMIT_SH="$ROOT/scripts/bootstrap/emit_memory_certificate.sh"
VERIFY_SH="$ROOT/scripts/bootstrap/verify_memory_certificate.sh"
[[ -x "$EMIT_SH" && -x "$VERIFY_SH" ]] || {
  chmod +x "$EMIT_SH" "$VERIFY_SH" 2>/dev/null || true
}
[[ -f "$EMIT_SH" && -f "$VERIFY_SH" ]] || gate_fail "missing bootstrap emit/verify scripts"

PREBUILT="$ROOT/bin/madaros-linux-x86_64"
MADAROS="$ROOT/artifacts/self-hosted/madaros"

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
GEN1="$TMP/gen1.json"
# Gen 0 pinned to committed prebuilt when available
if [[ -f "$PREBUILT" ]]; then
  bash "$EMIT_SH" 0 "$PREBUILT" "$TMP/gen0.json"
else
  bash "$EMIT_SH" 0 "" "$TMP/gen0.json"
fi
SEED0="$TMP/gen0.json"
[[ -s "$SEED0" ]] || gate_fail "missing $SEED0"
if [[ -f "$PREBUILT" ]]; then
  bash "$VERIFY_SH" "$SEED0" "$PREBUILT"
else
  bash "$VERIFY_SH" "$SEED0"
fi

if [[ -x "$MADAROS" ]]; then
  bash "$EMIT_SH" 1 "$MADAROS" "$GEN1"
  bash "$VERIFY_SH" "$GEN1" "$MADAROS"
  . "$ROOT/scripts/lib/verify_madaros_witness.sh"
  verify_madaros_witness "$ROOT" "$MADAROS" "$PREBUILT" "$@"
  # Each certificate already verified against its ELF. Check the generation
  # chain and declared budgets independently of reproducible output bytes.
  jq -es '(.[0].phases == .[1].phases) and (.[0].generation == 0 and .[1].generation == 1)' "$SEED0" "$GEN1" >/dev/null
  gate_pass "Gen0+Gen1 certificates chained"
else
  gate_pass "Gen0 certificate only (no from-source Madaros yet)"
fi
echo "measured=yes"
exit 0
