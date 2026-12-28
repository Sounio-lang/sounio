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
    [[ $(count_matches "^'(TestMartingales|PredictableEvidence|FiltrationPrefix)\\." "$tmp/audit") == 49 ]]
    if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/audit"; then exit 1; fi
    printf 'import FiltrationPrefix\n#eval FiltrationPrefix.rows\n' >"$tmp/rows.lean"
    "${LEAN_BIN:-lean}" "$tmp/rows.lean" >"$tmp/rows"
    diff -u ../tests/compiler/robust_many/filtration.expected "$tmp/rows"
    printf 'import FiltrationPrefix\n#eval FiltrationPrefix.exitRows\n' >"$tmp/edges.lean"
    "${LEAN_BIN:-lean}" "$tmp/edges.lean" >"$tmp/edges"
    diff -u ../tests/compiler/robust_many/filtration_edges.expected "$tmp/edges"
    echo FILTRATION_PROOFS_OK
    exit 0
fi
source scripts/lib/resolve_souc.sh
sounio_require_souc
# Materialize the same lexical configurations for each loop dispatcher.
# Only the program under test takes the edge. The fallthrough path always
# closes every handle, so a rejection must come from the early exit.
edge_program() {
    local shape=$1 edge=$2 inherited=$3 live=$4 k
    echo 'fn main() -> i64 with Epistemic, IO, Mut, Panic, Div {'
    for ((k=0; k<inherited; k++)); do
        echo "    let outer$k = open_filtration(500,50000,123456,\"bits.dat\")"
    done
    echo '    var i: i64 = 0'
    case "$shape" in
        while) echo '    while i < 2 {' ;;
        loop)  echo '    loop { if i == 2 { break }' ;;
        for)   echo '    for index in 0..2 {' ;;
    esac
    echo '        i = i+1'
    for ((k=0; k<live; k++)); do
        echo "        let local$k = open_filtration(500,50000,123456,\"bits.dat\")"
    done
    if [[ $edge == return ]]; then
        echo '        if i == 1 { print("return\n") return 0 }'
    else
        echo "        if i > 0 { $edge }"
    fi
    echo '        print("missed edge\n")'
    for ((k=0; k<live; k++)); do
        echo "        let localDone$k = close_filtration(local$k)"
    done
    echo '    }'
    for ((k=0; k<inherited; k++)); do
        echo "    let outerDone$k = close_filtration(outer$k)"
    done
    echo '    print_int(i) print("\n")'
    echo '    0'
    echo '}'
}

check_edges() {
    local shape edge inherited live ok name rc expected accepted=0 rejected=0
    printf '01234561' >"$tmp/bits.dat"
    while read -r edge inherited live ok; do
        for shape in while loop for; do
            name="edge_${shape}_${edge}_${inherited}_${live}"
            edge_program "$shape" "$edge" "$inherited" "$live" >"$tmp/$name.sio"
            rc=0
            "$SOUC_BIN" build "$tmp/$name.sio" -o "$tmp/$name" >"$tmp/log" 2>&1 || rc=$?
            if [[ $ok == true ]]; then
                [[ $rc == 0 && -x "$tmp/$name" ]] || { cat "$tmp/log"; exit 1; }
                expected=1
                if [[ $edge == continue ]]; then expected=2; fi
                if [[ $edge == return ]]; then expected=return; fi
                (cd "$tmp"; timeout 10 "./$name" >actual)
                printf '%s\n' "$expected" | diff -u - "$tmp/actual"
                if [[ ${ROBUST_ARM64:-0} == 1 ]]; then
                    "$SOUC_BIN" build "$tmp/$name.sio" --target aarch64-linux -o "$tmp/$name.arm" >"$tmp/log" 2>&1 || { cat "$tmp/log"; exit 1; }
                    (cd "$tmp"; timeout 10 qemu-aarch64 "./$name.arm" >actual)
                    printf '%s\n' "$expected" | diff -u - "$tmp/actual"
                fi
                accepted=$((accepted+1))
            else
                if [[ $ok != false || $rc != 1 || -e "$tmp/$name" ]] || ! grep -Fq 'error[E476]' "$tmp/log" ||
                   grep -F 'error[E' "$tmp/log" | grep -Fv 'error[E476]' >/dev/null; then
                    echo "Expected E476 for $name"
                    cat "$tmp/log"
                    exit 1
                fi
                rejected=$((rejected+1))
            fi
        done
    done <tests/compiler/robust_many/filtration_edges.expected
    [[ $accepted == 21 && $rejected == 60 ]]
    echo "FILTRATION_EDGES_OK accepted=$accepted rejected=$rejected"
}
if [[ ${1:-} == --edges ]]; then
    check_edges
    exit 0
fi
[[ $# == 0 ]]
check_edges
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
# A loop may keep the lexical prefix inherited at its entry. It must
# finish every acquisition local to that iteration before either edge.
src=tests/compiler/robust_many/filtration_flow.sio
flow_paths() (
    cd "$tmp"
    for bit in 0 1; do
        printf '0123456%s' "$bit" >bits.dat
        timeout 10 "$@" >actual
        printf '6 4 %s 1\n' "$bit" >want
        diff -u want actual
    done
)
"$SOUC_BIN" build "$src" -o "$tmp/flow"
flow_paths ./flow
if [[ ${ROBUST_ARM64:-0} == 1 ]]; then
    "$SOUC_BIN" build "$src" --target aarch64-linux -o "$tmp/arm_flow"
    flow_paths qemu-aarch64 ./arm_flow
fi
reject inner_continue '/let local_plan/i\        if i == 1 { continue }'
reject inner_break '/let local_plan/i\        if i == 1 { break }'
reject inner_seal '/let local_next/i\        if i == 1 { continue }'
reject successor '/let inner_receipt/i\        if i == 1 { break }'
reject outer_return '/if choose/i\        if i == 1 { return 7 }'
reject closure_return 's/return true/return 3/' 008
reject closure_break '/var j:/i\        let stop = |v: i64| -> i64 { if v == 1 { break } v }' 044
reject closure_capture '/let choose/i\    let grab = |v: i64| -> i64 { let old = filtration_last(h) old+v }'
reject after_closure '/let choose/a\    if choose(1) { return 3 }'
reject inner_replay '/let inner_receipt/a\        let twice = close_filtration(local_next)'
# Linux process-backed spawn has its own return target. Its exit cannot
# discharge the parent's pending reveal.
sed 's/with Epistemic/with Async, Epistemic/
    /let choose/i\    let child = spawn { if true { return 7 } 0 }.await\n    if child != 7 { print("wrong worker result") }' "$src" >"$tmp/worker.sio"
"$SOUC_BIN" build "$tmp/worker.sio" -o "$tmp/worker"
flow_paths ./worker
src=$tmp/worker.sio
reject after_worker '/let choose/i\    if child == 7 { return 1 }'
reject worker_local 's/spawn { if true { return 7 } 0 }/spawn { let pending = open_filtration(500,50000,123456,"bits.dat") if true { return 7 } let done = close_filtration(pending) 0 }/'
src=tests/compiler/robust_many/filtration_nested.sio
"$SOUC_BIN" build "$src" -o "$tmp/nested"
[[ $(timeout 10 "$tmp/nested") == 'nested ok' ]]
if [[ ${ROBUST_ARM64:-0} == 1 ]]; then
    "$SOUC_BIN" build "$src" --target aarch64-linux -o "$tmp/arm_nested"
    [[ $(timeout 10 qemu-aarch64 "$tmp/arm_nested") == 'nested ok' ]]
fi
reject inferred_tail 's/return 7/return true/' 008
reject inferred_second 's/return 7 } 0/return 7 } if y == 2 { return false } 0/' 008
echo FILTRATION_FLOW_OK controls=14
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
