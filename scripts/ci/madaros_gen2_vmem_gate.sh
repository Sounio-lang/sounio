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
# A hard ceiling below the Linux default must not strand a small soft limit.
if [[ $(uname -s) == Linux && -z ${MADAROS_VMEM_LIMIT_KB:-} ]]; then
    hard=$(ulimit -H -v)
    if [[ $hard == unlimited || $hard -ge 50331648 ]]; then
        (ulimit -S -v 1048576; ulimit -H -v 50331648; "$SOUC_BIN" check "$tmp/tiny.sio")
    fi
fi
# An early startup failure must not count as a successful rejection.
if "$SOUC_BIN" check tests/compile-fail/excl_ref_write_still_requires_mut_issue_2834.sio >"$tmp/log" 2>&1; then
    echo 'unexpected success for exclusive reference write without Mut' >&2
    exit 1
fi
grep -F 'error[E035]' "$tmp/log" || { cat "$tmp/log" >&2; exit 1; }
echo MADAROS_GEN2_VMEM_PASS
