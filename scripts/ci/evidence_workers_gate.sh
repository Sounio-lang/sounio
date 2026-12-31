#!/usr/bin/env bash
# ADR-009. Use Lean to derive outputs from input sizes and ownership states.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/resolve_souc.sh
sounio_require_souc
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export SOUNIO_STDLIB_PATH="$PWD/stdlib" LEAN_PATH="$tmp"
example=examples/epistemic/parallel_evidence
cp "$example/"*.sio "$tmp/"
lean4() { "${LEAN_BIN:-lean}" -DwarningAsError=true "$@"; }
version=$(sed "s@.*:v@@" formal/lean-toolchain)
[[ $(lean4 --version) == "Lean (version $version,"* ]]
for mod in WorkerGroup LiveCancellation ParallelEvidence;do
    lean4 -o "$tmp/$mod.olean" "formal/$mod.lean" >"$tmp/$mod.log" || { cat "$tmp/$mod.log";exit 1; }
    if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/$mod.log";then exit 1;fi
    case $mod in WorkerGroup) count=7;; LiveCancellation) count=12;; ParallelEvidence) count=24;; esac
    [[ $(grep -c "^'$mod\." "$tmp/$mod.log") == "$count" ]]
done
printf 'import LiveCancellation\n#eval LiveCancellation.generate\n' >"$tmp/generate.lean"
(cd "$tmp" && lean4 generate.lean)
target=()
run=()
case ${1:---native} in
    --native) ;;
    --arm64) target=(--target aarch64-linux);run=(qemu-aarch64);;
    *) exit 2;;
esac
build() {
    "$SOUC_BIN" build "$1" "${target[@]}" -o "$tmp/$2" >"$tmp/log" 2>&1 || { tail -25 "$tmp/log";exit 1; }
}
build "$example/main.sio" exe
(
    cd "$tmp"
    for n in 0 1 2 3 4 5 6 9999 10000 10001;do
        printf '%*s' "$n" '' >samples.dat
        timeout 8 "${run[@]}" ./exe
    done
) >"$tmp/plans"
printf 'import ParallelEvidence\n#eval ParallelEvidence.verify "%s/plans"\n' "$tmp" >"$tmp/Replay.lean"
lean4 "$tmp/Replay.lean" | tee "$tmp/replay"
grep -Fxq 'Lean verified 40 native pairs and 10 surviving references' "$tmp/replay"
# A mutable input must be sampled before evaluation of the next operand.
# Both returning branches must preserve the study, but a return contributes no value.
case_body() {
    printf 'use instruments::instrument_a\nfn main() -> i64 with Epistemic, IO, Mut, Panic {\n%s\n0\n}\n' "$1" >"$tmp/client.sio"
}
attempt='try_evidence(301,"FAcquisitionPlan",10,2,4,0)'
case_body 'var n: i64 = 2
    let a = try_evidence(301,"FAcquisitionPlan",10,n,{ n = 3  4 },0)
    print_int(instrument_a(a))'
build "$tmp/client.sio" snapshot
[[ $(timeout 8 "${run[@]}" "$tmp/snapshot") == 8 ]]
for branch in "if false { return 1 } else { $attempt }" "if true { $attempt } else { return 1 }";do
    case_body "let a = $branch
    print_int(instrument_a(a))"
    build "$tmp/client.sio" surviving
    [[ $(timeout 8 "${run[@]}" "$tmp/surviving") == 8 ]]
done
refuse_body() {
    case_body "$2"
    rm -f "$tmp/refused"
    if "$SOUC_BIN" build "$tmp/client.sio" "${target[@]}" -o "$tmp/refused" >"$tmp/log" 2>&1 ||
       [[ -e "$tmp/refused" ]] || ! grep -Fq "error[$1]" "$tmp/log";then
        echo "expected $1 for $2";tail -12 "$tmp/log";exit 1
    fi
}
refuse_body E007 "let a = if false { ${attempt/301/302} } else { $attempt }
    print_int(instrument_a(a))"
for head in 'while true' 'for i in 0..1' loop;do
    refuse_body E470 "$head { $attempt }"
done
for items in "[$attempt]" "[$attempt; 2]";do
    refuse_body E470 "let items = $items
    print_int(instrument_a(items[0])) print_int(instrument_a(items[0]))"
done
echo 'Snapshot, diverging branches, study identity, loop tails and linear arrays passed'

(
    cd "$tmp"
    printf 'a\000b' >samples.dat
    timeout 8 "${run[@]}" ./exe >binary
    sed -n '4p' plans >three
    diff -u three binary
)
sed 's/trial(5000,9)/trial(0,9)/' "$example/watch.sio" >"$tmp/instant.sio"
build "$tmp/instant.sio" instant
for name in group deadline watch ordered certified nested;do
    build "$example/$name.sio" "$name"
done
(
    cd "$tmp"
    expect() {
        local got
        got=$(timeout 12 "${run[@]}" "./$1")
        [[ $got == "$2" ]] || { echo "$1 expected $2, got $got";exit 1; }
    }
    expect certified '303 13'
    expect nested '11 11'
    expect ordered '409 -191 398 -102'
    expect group "$(cat ordered.expected)"
    expect deadline "$(cat deadline.expected)"
    mkfifo control hup
    exec 9<>control 8<>hup 7<hup
    exec 8>&-
    for probe in watch instant;do
        quiet=$(timeout 10 "${run[@]}" "./$probe")
        requested=$(timeout 10 "${run[@]}" "./$probe" 9<<<requested)
        closed=$(timeout 10 "${run[@]}" "./$probe" 9<&7)
        invalid=$(timeout 10 "${run[@]}" "./$probe" 9<&-)
        printf '%s %s %s %s\n' "$quiet" "$requested" "$closed" "$invalid" >actual
        expected=poll
        if [[ $probe == instant ]];then expected=instant;fi
        diff -u "$expected.expected" actual
    done
)
echo 'Ordered scalar and packet joins, deadline, cancellation, HUP and invalid descriptor passed'
# Two outer slots and two local slots, including repeated study indices.
printf 'import ParallelEvidence\n#eval ParallelEvidence.matrix\n' >"$tmp/Matrix.lean"
lean4 "$tmp/Matrix.lean" >"$tmp/matrix"
[[ $(sort -u "$tmp/matrix" | wc -l) == 64 ]]
for form in while for; do
    accepted=0
    rejected=0
    slots=(a b c d)
    while read -r mask edge expected;do
        {
            echo 'use instruments::*'
            echo 'fn trial(n: i64) -> i64 with Epistemic, Mut {'
            echo '    let a = try_evidence(301,"FAcquisitionPlan",10,2,1,0)'
            echo '    let b = try_evidence(301,"FAcquisitionPlan",10,2,2,0)'
            echo '    var i: i64 = 0'
            if [[ $form == while ]]; then echo '    while i < n {'
            else echo '    for iteration in 0..n {'; fi
            echo '        i = i+1'
            echo '        let c = try_evidence(301,"FAcquisitionPlan",10,2,3,0)'
            echo '        let d = try_evidence(301,"FAcquisitionPlan",10,2,4,0)'
            for j in 0 1 2 3;do
                if (( mask & (1<<j) ));then
                    echo "        let x$j = forward_evidence(${slots[j]},instrument_a)"
                fi
            done
            case $edge in
                next) echo '        continue';;
                leave) echo '        break';;
                finish) echo '        return 100';;
                back) ;;
                *) exit 1;;
            esac
            echo '    }'
            echo '    let x = forward_evidence(a,instrument_a)'
            echo '    let y = forward_evidence(b,instrument_a)'
            echo '    x+y+i'
            echo '}'
            echo 'fn main() -> i64 with Epistemic, Mut, IO { print_int(trial(0)) print(" ") print_int(trial(3)) 0 }'
        } >"$tmp/trial.sio"
        rm -f "$tmp/exe"
        if "$SOUC_BIN" build "$tmp/trial.sio" "${target[@]}" -o "$tmp/exe" >"$tmp/log" 2>&1;then
            actual=accept
            accepted=$((accepted+1))
        elif grep -Eq 'error\[E0(39|40)\]' "$tmp/log" && [[ ! -e "$tmp/exe" ]];then
            actual=reject
            rejected=$((rejected+1))
        else
            cat "$tmp/trial.sio" "$tmp/log"; exit 1
        fi
        if [[ $actual != "$expected" ]];then
            echo "mask $mask edge $edge expected $expected got $actual"
            cat "$tmp/trial.sio" "$tmp/log";exit 1
        fi
        if [[ $actual == accept ]];then
            case $edge in
                back|next) value=9;;
                leave) value=7;;
                finish) value=100;;
            esac
            [[ $(timeout 8 "${run[@]}" "$tmp/exe") == "6 $value" ]]
        fi
    done <"$tmp/matrix"
    echo "Lean and compiler agree on 64 $form programs ($accepted accepted, $rejected rejected)"
    [[ $accepted == 4 && $rejected == 60 ]]
done
reject() {
    local code=$1 name=$2 change=$3
    sed "$change" "$example/$name.sio" >"$tmp/client.sio"
    rm -f "$tmp/refused"
    if "$SOUC_BIN" build "$tmp/client.sio" "${target[@]}" -o "$tmp/refused" >"$tmp/log" 2>&1 ||
       [[ -e "$tmp/refused" ]] || ! grep -Fq "error[$code]" "$tmp/log";then
        echo "missing $code in $name after $change"
        tail -16 "$tmp/log";exit 1
    fi
}
reject E039 group 's/a,b,c,d,/a,b,a,d,/'
reject E473 group 's/S202>/S203>/'
reject E466 group 's/AcquisitionCost/AcquisitionCap/'
reject E466 group 's/AcquisitionCost,i64/AcquisitionCost,bool/'
reject E473 group 's/instrument_a,receipt_worker/receipt_worker,instrument_a/'
reject E473 group 's/,instrument_b,ordered/,ordered/'
reject E035 group '/fn trial/s/, Async//'
reject E473 deadline 's/charge,ms,stop/charge,stop,ms/'
reject E473 deadline 's/expired,cancelled,unavailable/expired,cancelled,charge/'
reject E473 deadline 's/fn expired() -> i64 { 0-1 }/fn expired() -> bool { true }/'
reject E470 ordered '/let a = try_evidence/i\    try_evidence(301,"FAcquisitionPlan",10,2,x,0)'
reject E473 main 's/forward_evidence_pair(a,b/forward_evidence_pair(b,a/'
reject E035 certified '/fn main/s/, Panic//'
for name in receipt_worker instrument_b charge cancelled;do
    reject E473 watch "/^    parallel_evidence_poll/i\\    let $name = 7"
done
reject E035 watch '/^fn trial/s/, IO//'
reject E035 watch '/^fn trial/s/, Async//'
reject E473 watch 's/,charge,ms,stop/,charge,ms,true/'
reject E473 watch 's/,charge,ms,stop/,charge,false,stop/'
reject E473 watch 's/expired,cancelled,unavailable/expired,charge,unavailable/'
reject E039 ordered '/let b = try_evidence/i\    let copy = a'
reject E040 ordered '/let b = try_evidence/i\    let unused = try_evidence(301,"FAcquisitionPlan",10,2,x,0)'
sed 's/keep,empty_run,smaller_run/keep,smaller_run,empty_run/' "$example/receipt.sio" >"$tmp/receipt.sio"
reject E471 group ''
cp "$example/receipt.sio" "$tmp/"
if "$SOUC_BIN" build "$tmp/watch.sio" --target aarch64-macos -o "$tmp/nonlinux" >"$tmp/log" 2>&1 ||
    [[ -e "$tmp/nonlinux" ]] || ! grep -Fq 'requires native Linux process workers' "$tmp/log";then
    tail -20 "$tmp/log";exit 1
fi
for name in async_spawn async_channels async_join async_sleep; do
    build "tests/run-pass/$name.sio" "$name"
    case $name in
        async_spawn) expected=$'spawn_basic: PASS\nspawn_multiple: PASS';;
        async_channels) expected='channel_basic: PASS';;
        async_join) expected=$'join: PASS\njoin_computed: PASS';;
        async_sleep) expected=$'sleep: PASS\nsleep_parallel: PASS';;
    esac
    [[ $(timeout 10 "${run[@]}" "$tmp/$name") == "$expected" ]]
done
echo 'Worker group signatures, consumption and recovery checks passed'
# Slow computation makes a real cancellation race observable. Both workers
# must exist before the parent signals, and the caller retains its input.
cat >"$tmp/instruments.sio" <<'SIO'
fn slow(n: i64) -> i64 {
if n < 2 { return 1 }
slow(n-1)+slow(n-2)
}
SIO
sed '/^fn cost_b/,/^}/s/payload_i64(freeze_payload(w))/slow(35+payload_i64(freeze_payload(w)))/' \
    "$example/instruments.sio" >>"$tmp/instruments.sio"
sed 's/5000/250/g' "$example/deadline.sio" >"$tmp/delay.sio"
build "$tmp/delay.sio" delay
build "$tmp/watch.sio" busy
[[ $(timeout 10 "${run[@]}" "$tmp/delay") == '-1 -1 -2 -3' ]]
mkfifo "$tmp/live-control"
exec 9<>"$tmp/live-control"
timeout 12 "${run[@]}" "$tmp/busy" >"$tmp/out" &
runner=$!
observed=0
for ((step=0;step<400;step++));do
    parent='' children=()
    if [[ -r /proc/$runner/task/$runner/children ]];then
        parent=$(<"/proc/$runner/task/$runner/children")
        parent=${parent%% *}
    fi
    if [[ -n $parent && -r /proc/$parent/task/$parent/children ]];then
        read -ra children <"/proc/$parent/task/$parent/children" || :
        if (( ${#children[@]} == 2 ));then observed=1;break;fi
    fi
    sleep .01
done
echo stop >&9
wait "$runner"
[[ $observed == 1 && $(cat "$tmp/out") == '-2' ]]
read -r -t 1 signal <&9
[[ $signal == stop ]]
exec 9>&-
echo 'Live deadline and cancellation after both workers launched passed'
if [[ ${SOUNIO_TRACE_PARALLEL_EVIDENCE:-0} == 1 ]];then
    [[ ${#run[@]} == 0 && $(uname -m) == x86_64 ]]
    fault_case() {
        local fault=$1 expected=$2 children=$3
        timeout 10 strace -f -e trace=clock_gettime,pipe2,fork,poll,read,wait4,kill \
            -e "inject=$fault" -o "$tmp/trace" "$tmp/deadline" >"$tmp/out"
        grep -q INJECTED "$tmp/trace"
        [[ $(cat "$tmp/out") == "$expected -1 -2 -3" ]]
        [[ $(grep -Ec 'wait4.*= [1-9][0-9]*$' "$tmp/trace") == "$children" ]]
    }
    fault_case pipe2:error=EMFILE:when=2 -3 1
    fault_case fork:error=EAGAIN:when=2 -3 1
    fault_case read:retval=4:when=3 -3 2
    fault_case poll:error=EINTR:when=1 1009 2
    fault_case poll:retval=0:when=1 -1 2
    fault_case clock_gettime:error=EIO:when=2 -3 2
    timeout 10 strace -f -e trace=poll,write,wait4,kill \
        -o "$tmp/trace" "$tmp/delay" >"$tmp/out"
    [[ $(cat "$tmp/out") == '-1 -1 -2 -3' ]]
    grep -Fq 'killed by SIGKILL' "$tmp/trace"
    [[ $(grep -Fc 'kill(' "$tmp/trace") == 2 && $(grep -Ec 'wait4.*= [1-9][0-9]*$' "$tmp/trace") == 2 ]]
    echo 'Linux failure injection and live deadline cleanup passed'
fi
