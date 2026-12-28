#!/usr/bin/env bash
# ADR-009. Verify retained ticks, relocation and failure of the local clock log.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/gate_assert.sh
gate_name clock_history
source scripts/lib/resolve_souc.sh
sounio_require_souc
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export SOUNIO_STDLIB_PATH="$PWD/stdlib" LEAN_PATH="$tmp"
lean4() { "${LEAN_BIN:-lean}" -DwarningAsError=true "$@"; }
version=$(sed 's/.*:v//' formal/lean-toolchain)
[[ $(lean4 --version) == "Lean (version $version,"* ]]
for mod in EvidenceTransport OperationalPayload BuiltinRecord SampleWindow EvidenceClock PublicationEvent ClockHistory;do
    lean4 -o "$tmp/$mod.olean" "formal/$mod.lean" >"$tmp/$mod.log" || { cat "$tmp/$mod.log";exit 1; }
    if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/$mod.log";then exit 1;fi
done
require_nonempty_file "$tmp/ClockHistory.log" "empty Lean report for ClockHistory"
reports=$(count_matches "^'ClockHistory\." "$tmp/ClockHistory.log")
[[ $reports -eq 5 ]] || gate_fail "expected 5 ClockHistory axiom reports, got $reports"
cp examples/epistemic/runtime_study/{history.sio,handlers.sio,start.dat,now.dat,equal.dat} "$tmp"
printf '00 00 0000 3 6 000 105\n' >"$tmp/third.dat"
cat >"$tmp/write.sio" <<'SIO'
use handlers::report
fn main() -> i64 with IO, Epistemic {
    let a = evidence_clock("start.dat")
    let first = try_record_sample(42,"FCausalEffect","first.evd",17,23,a,event: 1,12,5)
    print_int(report(first)) print("\n")
    let b = evidence_clock("equal.dat")
    let second = try_record_sample(42,"FCausalEffect","second.evd",17,23,b,event: 2,12,5)
    print_int(report(second)) print("\n")
    0
}
SIO
cat >"$tmp/read.sio" <<'SIO'
use handlers::report
fn main() -> i64 with IO, Epistemic {
    let a = evidence_clock("start.dat")
    let mid = evidence_clock("now.dat")
    let b = evidence_clock("third.dat")
    let wrong = replay_sample_at(42,"FCausalEffect","second.evd",17,23,a,b,10,event: 2,12,5)
    print_int(report(wrong)) print("\n")
    let denied = consume_acquisition_at(42,"FCausalEffect","second.evd",17,23,a,b,10,event: 2,12,5)
    print_int(report(denied)) print("\n")
    let right = consume_acquisition_at(42,"FCausalEffect","first.evd",17,23,a,b,10,event: 1,12,5)
    print_int(report(right)) print("\n")
    0
}
SIO
# Use literal paths in small batches to exercise the same helper across
# calls and to keep the test independent of string formatting at runtime.
{
    cat <<'SIO'
use handlers::report
fn read(path:string) -> EvidenceClock with IO, Epistemic { evidence_clock(path) }
fn walk(path:string) -> i64 with IO, Epistemic { clock_status(read(path)) }
fn save(t:EvidenceClock, n:i64, file:string) -> i64 with IO, Epistemic {
    let w = try_record_sample(42,"FCausalEffect",file,17,23,t,event: n,12,5)
    print_int(report(w)) print("\n")
    0
}
fn check_at(t:EvidenceClock, latest:EvidenceClock, n:i64, file:string) -> i64 with IO, Epistemic {
    let r = replay_sample_at(42,"FCausalEffect",file,17,23,t,latest,1100,event: n,12,5)
    print_int(report(r)) print("\n")
    0
}
SIO
    for start in 2 514;do
        end=512
        if [[ $start == 514 ]];then end=1025;fi
        for ((i=start;i<end;i++));do
            if (((i-start)%32 == 0));then echo "fn group$i() -> i64 with IO, Epistemic {";fi
            echo "    walk(\"$i.dat\")"
            if (((i-start)%32 == 31 || i+1 == end));then echo '    0';echo '}';fi
        done
    done
    echo 'fn main() -> i64 with IO, Epistemic {'
    echo '    let a = read("1.dat") save(a,1,"first")'
    for i in {2..511..32};do echo "    group$i()";done
    echo '    let b = read("512.dat") save(b,512,"boundary")'
    echo '    let c = read("513.dat") save(c,513,"grown")'
    for i in {514..1024..32};do echo "    group$i()";done
    cat <<'SIO'
    let d = read("1025.dat")
    print_int(clock_status(d)) print(" ") print_int(clock_tick(d)) print("\n")
    check_at(a,d,1,"first")
    check_at(b,d,512,"boundary")
    check_at(c,d,513,"grown")
    0
}
SIO
} >"$tmp/pages.sio"
for i in {1..1025};do
    printf '00 00 0000 %d 6 %03d %03d\n' "$i" "$((i/1000))" "$((i%1000))" >"$tmp/$i.dat"
done
ok='study 42 contrast -7'
fail='study 42 failure 1'
for arch in host arm;do
    opts=() run=()
    if [[ $arch == arm ]];then opts=(--target aarch64-linux);run=(qemu-aarch64);fi
    for p in write read pages history;do
        "$SOUC_BIN" build "$tmp/$p.sio" "${opts[@]}" -o "$tmp/$p" >"$tmp/build.log" 2>&1 || { tail -16 "$tmp/build.log";exit 1; }
    done
    (
        cd "$tmp"
        timeout 15 "${run[@]}" ./write >out
        diff -u <(printf '%s\n' "$ok" "$ok") out
        timeout 15 "${run[@]}" ./read >out
        diff -u <(printf '%s\n' "$fail" "$fail" "$ok") out
        key=acq-0000000000000000017-0000000000000000023.used
        cmp first.evd "$key"
        rm first.evd second.evd "$key"
        timeout 30 "${run[@]}" ./pages >out
        diff -u <(printf '%s\n' "$ok" "$ok" "$ok" '0 1025' "$ok" "$ok" "$ok") out
        rm first boundary grown
        timeout 30 "${run[@]}" ./history >dynamic
        diff -u out dynamic
        rm first boundary grown
        echo "$arch rejected a divergent second tick, preserved the receipt and replayed across two expansions"
        if [[ $arch == host && ${SOUNIO_TRACE_RECORDS:-0} == 1 ]];then
            timeout 30 strace -qq -e trace=mremap -e inject=mremap:error=ENOMEM:when=1 -o trace ./pages >out
            grep -q 'ENOMEM.*INJECTED' trace
            diff -u <(printf '%s\n' "$ok" "$ok" "$fail" '23 0' "$fail" "$fail" "$fail") out
            [[ ! -e grown ]]
            rm first boundary
            echo 'Host refused publication and all later replay after injected mremap failure'
        fi
    )
done
