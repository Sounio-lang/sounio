#!/usr/bin/env bash
# The V0-A/B rejection fixtures keep their original bodies and historical
# diagnostics. Exercise the current front end separately on the same inputs.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${MADAROS_RAW_BIN:?set to the compiler built from this source}"
export SOUNIO_MADAROS_BIN="$MADAROS_RAW_BIN" SOUNIO_SOUC_ENGINE=madaros
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
count=0
for f in tests/compile-fail/f{128,256}*.sio; do
    grep -q '^//@ ignore: superseded-by-' "$f" || continue
    rc=0
    timeout 60 bin/souc check "$f" >"$work/check" 2>&1 || rc=$?
    if [[ "$f" == */f128_nested_knowledge_reserved.sio ]]; then
        # The integer initializer still has the wrong type.
        test "$rc" = 1
        grep -F 'error[E001]' "$work/check"
        grep -F 'expected Knowledge<f128>' "$work/check"
        grep -F 'found i64' "$work/check"
    elif (( rc != 0 )); then
        cat "$work/check" >&2
        exit 1
    fi
    if grep -F 'error[E249]' "$work/check"; then exit 1; fi
    echo "checked $f"
    ((count += 1))
done
test "$count" = 13
