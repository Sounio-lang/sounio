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
for name in negative masked four zero_tail missing_pair knowledge; do
    rc=0
    compile "tests/fixtures/correlate_psd/$name.sio" "$name" || rc=$?
    if [[ $rc != 1 || -e "$work/$name" ]] || ! grep -Fxq "error: $diagnostic" "$work/$name.build"; then
        cat "$work/$name.build" >&2
        echo "Expected PSD lowering refusal for $name, got rc=$rc" >&2
        exit 1
    fi
done
compile tests/run-pass/correlate_psd_singular.sio valid || { cat "$work/valid.build"; exit 1; }
compile tests/fixtures/correlate_psd/arms.sio arms || { cat "$work/arms.build"; exit 1; }
chmod +x "$work/valid" "$work/arms"
timeout 10 "$work/valid" >"$work/valid.log"
timeout 10 "$work/arms" >"$work/arms.log"
grep -Fxq CORRELATE_PSD_PASS "$work/valid.log"
grep -Fxq CORRELATE_ARMS_PASS "$work/arms.log"
for source in tests/run-fail/correlate_psd_runtime.sio tests/fixtures/correlate_psd/knowledge_runtime.sio; do
    name=$(basename "$source" .sio)
    compile "$source" "$name" || { cat "$work/$name.build"; exit 1; }
    chmod +x "$work/$name"
    rc=0
    timeout 10 "$work/$name" >"$work/$name.log" 2>&1 || rc=$?
    cat "$work/$name.log"
    [[ $rc == 1 ]]
    grep -Fxq VALID_PREFIX "$work/$name.log"
    grep -Fxq "$diagnostic" "$work/$name.log"
    if grep -Fq INVALID_ACCEPTED "$work/$name.log"; then exit 1; fi
done
echo 'CORRELATE_PSD_GATE_PASS literals=6 runtime=2 valid=2'
