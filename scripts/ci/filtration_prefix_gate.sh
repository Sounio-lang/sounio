#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/gate_assert.sh
gate_name filtration_prefix
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
src=tests/compiler/robust_many/filtration.sio
export SOUNIO_STDLIB_PATH="$PWD/stdlib" LEAN_PATH="$tmp"
if [[ ${1:-} == --proof ]]; then
    cd formal
    for f in TestMartingales PredictableEvidence FiltrationPrefix; do
        "${LEAN_BIN:-lean}" -DwarningAsError=true -o "$tmp/$f.olean" "$f.lean" | tee -a "$tmp/audit"
    done
    require_nonempty_file "$tmp/audit"
    [[ $(count_matches "^'(TestMartingales|PredictableEvidence|FiltrationPrefix)\\." "$tmp/audit") == 40 ]]
    if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/audit"; then exit 1; fi
    printf 'import FiltrationPrefix\n#eval FiltrationPrefix.rows\n' >"$tmp/rows.lean"
    "${LEAN_BIN:-lean}" "$tmp/rows.lean" >"$tmp/rows"
    diff -u ../tests/compiler/robust_many/filtration.expected "$tmp/rows"
    echo FILTRATION_PROOFS_OK
    exit 0
fi
[[ $# == 0 ]]
source scripts/lib/resolve_souc.sh
sounio_require_souc
identity=tests/compiler/robust_many/prefix_identity.sio
"$SOUC_BIN" build "$identity" -o "$tmp/identity"
[[ $(timeout 10 "$tmp/identity") == 37 ]]
"$SOUC_BIN" build "$src" -o "$tmp/native"
histories() (
    cd "$tmp"
    for bits in 00 01 10 11; do
        printf '0123456%s' "$bits" >bits.dat
        timeout 10 "$@" </dev/null
    done >observed
    for payload in 01234560x 112345601 01234561; do
        printf '%s' "$payload" >bits.dat
        timeout 10 "$@" </dev/null
    done >boundary
    rm bits.dat
    timeout 10 "$@" </dev/null >>boundary
    mkdir bits.dat
    timeout 10 "$@" </dev/null >>boundary
    rmdir bits.dat
    diff -u expected observed
    diff -u want boundary
)
cp tests/compiler/robust_many/filtration.expected "$tmp/expected"
printf '%s\n' '-3 0 0 0 250 0' '-4 0 0 0 500 0' '0 1 1 1 750 1' '-2 0 0 0 500 0' '-2 0 0 0 500 0' >"$tmp/want"
histories ./native
if [[ ${ROBUST_ARM64:-0} == 1 ]]; then
    "$SOUC_BIN" build "$src" --target aarch64-linux -o "$tmp/arm"
    "$SOUC_BIN" build "$identity" --target aarch64-linux -o "$tmp/arm_id"
    [[ $(timeout 10 qemu-aarch64 "$tmp/arm_id") == 37 ]]
    histories qemu-aarch64 ./arm
    echo FILTRATION_ARM64_OK
fi
reject() {
    local label=$1 edit=$2 code=${3:-476} rc=0
    sed "$edit" "$src" >"$tmp/$label.sio"
    if cmp -s "$src" "$tmp/$label.sio"; then exit 1; fi
    "$SOUC_BIN" build "$tmp/$label.sio" -o "$tmp/$label.bin" >"$tmp/$label.log" 2>&1 || rc=$?
    [[ $rc == 1 && ! -e "$tmp/$label.bin" ]]
    grep -Fq "error[E$code]" "$tmp/$label.log" || { cat "$tmp/$label.log"; exit 1; }
}
reject null 's/martingale(500/martingale(0/' 475
reject stake 's/750,250/1001,250/' 475
reject rate 's/martingale(500/martingale(499/'
reject replay 's/h1,b,second/h0,a,first/'
reject crossed 's/h1,b,second/h1,a,second/'
reject equal '/let first/i\    let duplicate = predict_stake(h0,plan)
s/h0,a,first/h0,duplicate,first/'
reject leaked '/let first/i\    let alias = h0'
reject abandon '/let receipt/,$c\    0\n}'
reject early '/let first/i\    if true { return 0 }'
reject effect 's/Epistemic, //'
reject io 's/IO, //'
"$SOUC_BIN" build tests/compiler/robust_many/filtration_lifetime.sio -o "$tmp/lifetime"
(
    cd "$tmp"
    for row in '01234560 0' '0123456x -192' '11234560 -256'; do
        read -r bits expected <<<"$row"
        printf '%s' "$bits" >bits.dat
        if [[ ${ROBUST_TRACE:-0} == 1 ]]; then
            timeout 15 strace -qq -e mmap,munmap -o trace ./lifetime >actual
            require_nonempty_file trace
            [[ $(count_matches '^munmap\(.* = 0$' trace) == 64 ]]
            [[ $(count_matches '^mmap\(' trace) == 65 ]]
        else
            timeout 15 ./lifetime >actual
        fi
        [[ $(cat actual) == "$expected" ]]
    done
)
echo FILTRATION_PREFIX_OK
