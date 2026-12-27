#!/usr/bin/env bash
# Exercise a real fixed-point ELF through the same limits as user programs.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${MADAROS_RAW_BIN:?set MADAROS_RAW_BIN to the Gen2 ELF}"
[[ -x "$MADAROS_RAW_BIN" ]] || exit 2
export SOUNIO_SOUC_ENGINE=madaros
source scripts/lib/resolve_souc.sh
sounio_require_souc
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
printf 'fn main() {}\n' > "$tmp/tiny.sio"
"$SOUC_BIN" check "$tmp/tiny.sio"
"$SOUC_BIN" build "$tmp/tiny.sio" -o "$tmp/tiny"
"$tmp/tiny"
# An early startup failure must not count as a successful rejection.
if "$SOUC_BIN" check tests/compile-fail/excl_ref_write_still_requires_mut_issue_2834.sio >"$tmp/log" 2>&1; then
    echo 'unexpected success for exclusive reference write without Mut' >&2
    exit 1
fi
grep -F 'error[E035]' "$tmp/log" || { cat "$tmp/log" >&2; exit 1; }
echo MADAROS_GEN2_VMEM_PASS
