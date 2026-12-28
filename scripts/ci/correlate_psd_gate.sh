#!/usr/bin/env bash
# Source-built Madaros only. Pin both the phase and the reason for refusal.
set -euo pipefail
cd "$(dirname "$0")/../.."
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
raw=${MADAROS_RAW_BIN:?set MADAROS_RAW_BIN to the source-built Madaros ELF}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
ulimit -s 524288
diagnostic='correlate: joint correlation matrix is not positive semidefinite'
compile() {
    timeout 60 "$raw" compile "$1" -o "$work/$2" >"$work/$2.build" 2>&1
}
for name in negative masked four zero_tail missing_pair; do
    rc=0
    compile "tests/fixtures/correlate_psd/$name.sio" "$name" || rc=$?
    if [[ $rc != 1 || -e "$work/$name" ]] || ! grep -Fxq "error: $diagnostic" "$work/$name.build"; then
        cat "$work/$name.build" >&2
        echo "Expected PSD lowering refusal for $name, got rc=$rc" >&2
        exit 1
    fi
done
compile tests/run-pass/correlate_psd_singular.sio valid || { cat "$work/valid.build"; exit 1; }
compile tests/run-fail/correlate_psd_runtime.sio fitted || { cat "$work/fitted.build"; exit 1; }
chmod +x "$work/valid" "$work/fitted"
timeout 10 "$work/valid" >"$work/valid.log"
grep -Fxq CORRELATE_PSD_PASS "$work/valid.log"
rc=0
timeout 10 "$work/fitted" >"$work/fitted.log" 2>&1 || rc=$?
cat "$work/fitted.log"
[[ $rc == 1 ]]
grep -Fxq VALID_PREFIX "$work/fitted.log"
grep -Fxq "$diagnostic" "$work/fitted.log"
if grep -Fq INVALID_ACCEPTED "$work/fitted.log"; then exit 1; fi
echo 'CORRELATE_PSD_GATE_PASS literals=5 runtime=1 valid=1'
