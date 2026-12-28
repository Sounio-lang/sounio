#!/usr/bin/env bash
# ADR-009. Check V7 publication ordinals against Lean on both Linux targets.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/gate_assert.sh
gate_name publication_event
source scripts/lib/resolve_souc.sh
sounio_require_souc
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export SOUNIO_STDLIB_PATH="$PWD/stdlib" LEAN_PATH="$tmp"
lean4() { "${LEAN_BIN:-lean}" -DwarningAsError=true "$@"; }
version=$(sed 's/.*:v//' formal/lean-toolchain)
[[ $(lean4 --version) == "Lean (version $version,"* ]]
for mod in EvidenceTransport OperationalPayload BuiltinRecord SampleWindow EvidenceClock PublicationEvent;do
    lean4 -o "$tmp/$mod.olean" "formal/$mod.lean" >"$tmp/$mod.log" || { cat "$tmp/$mod.log";exit 1; }
    if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/$mod.log";then exit 1;fi
done
require_nonempty_file "$tmp/PublicationEvent.log" "empty Lean report for PublicationEvent"
reports=$(count_matches "^'PublicationEvent\." "$tmp/PublicationEvent.log")
[[ $reports -eq 5 ]] || gate_fail "expected 5 PublicationEvent axiom reports, got $reports"
grep -E '^[123] [0-9]+ (true|false) (true|false)$' "$tmp/PublicationEvent.log" >"$tmp/rows"
[[ $(wc -l <"$tmp/rows") == 18 ]]
cp examples/epistemic/runtime_study/{event.sio,handlers.sio,start.dat,equal.dat,now.dat,window.sio} "$tmp"
printf '00 00 0000 3 6 000 100\n' >"$tmp/third.dat"
sed '/^fn main/,$d' "$tmp/event.sio" >"$tmp/grid.sio"
cat >>"$tmp/grid.sio" <<'SIO'
fn inspect(t:EvidenceClock, n:i64, path:string) -> i64 with IO, Epistemic {
    let r = replay_sample_at(42,"FCausalEffect",path,17,23,t,t,10,event: n,12,5)
    report(r)
}
fn main() -> i64 with IO, Epistemic {
SIO
expected() {
    if [[ $1 == true ]];then echo 'study 42 contrast -7';else echo 'study 42 failure 1';fi
}
files=(unused start equal third)
last=0
while read -r live n write read_ok;do
    if [[ $live != "$last" ]];then
        echo "    let t$live = evidence_clock(\"${files[live]}.dat\")"
        last=$live
    fi
    echo "    print_int(publish(t$live,$n,\"out-$live-$n\")) print(\"\\n\")"
    echo "    print_int(inspect(t$live,$n,\"in-$n\")) print(\"\\n\")"
    expected "$write" >>"$tmp/expected"
    expected "$read_ok" >>"$tmp/expected"
done <"$tmp/rows" >>"$tmp/grid.sio"
printf '    0\n}\n' >>"$tmp/grid.sio"
cat >"$tmp/conflict.sio" <<'SIO'
use handlers::report
fn main() -> i64 with IO, Epistemic {
    let a = evidence_clock("start.dat")
    let b = evidence_clock("now.dat")
    let result = replay_sample_at(42,"FCausalEffect","in-2",17,23,a,b,10,event: 2,12,5)
    print_int(report(result)) print("\n")
    let valid = replay_sample_at(42,"FCausalEffect","in-1",17,23,a,b,10,event: 1,12,5)
    print_int(report(valid)) print("\n")
    0
}
SIO
cat >"$tmp/take.sio" <<'SIO'
use handlers::report
fn main() -> i64 with IO, Epistemic {
    let a = evidence_clock("start.dat")
    let b = evidence_clock("equal.dat")
    let wrong = consume_acquisition_at(42,"FCausalEffect","event.evd",17,23,a,b,10,directory_fd: 9,event: 2,12,5)
    print_int(report(wrong)) print("\n")
    let right = consume_acquisition_at(42,"FCausalEffect","event.evd",17,23,a,b,10,directory_fd: 9,event: 1,12,5)
    print_int(report(right)) print("\n")
    let legacy = consume_acquisition_at(42,"FCausalEffect","sample.evd",17,23,a,b,10,directory_fd: 9,12,5)
    print_int(report(legacy)) print("\n")
    let explicit = consume_sample_at(42,"FCausalEffect","event.evd",17,23,a,b,10,"explicit.used",event: 1,12,5)
    print_int(report(explicit)) print("\n")
    0
}
SIO
reject() {
    printf 'fn main() -> i64 with IO, Epistemic { let t = evidence_clock("a") let w = %s 0 }\n' "$1" >"$tmp/bad.sio"
    if "$SOUC_BIN" check "$tmp/bad.sio" >"$tmp/reject.log" 2>&1;then echo "accepted $1";exit 1;fi
    grep -Fq 'error[E468]' "$tmp/reject.log" || { cat "$tmp/reject.log";exit 1; }
}
reject 'try_record_sample(42,"FCausalEffect","x",17,23,100,event: 1,12,5)'
reject 'try_record_sample(42,"FCausalEffect","x",17,23,t,event: t,12,5)'
reject 'try_record_sample(42,"FCausalEffect","x",17,23,t,event: 1,event: 2,12,5)'
reject 'try_record_sample(42,"FCausalEffect","x",17,23,t,12,event: 1,5)'
reject 'replay_sample_at(42,"FCausalEffect","x",17,23,t,100,10,event: 1,12,5)'
reject 'replay_sample_at(42,"FCausalEffect","x",17,23,t,t,10,event: true,12,5)'
reject 'consume_acquisition_at(42,"FCausalEffect","x",17,23,t,t,10,event: 1,directory_fd: 9,12,5)'
for arch in host arm;do
    opts=() run=()
    if [[ $arch == arm ]];then opts=(--target aarch64-linux);run=(qemu-aarch64);fi
    mkdir "$tmp/$arch"
    for p in event grid take window conflict;do
        "$SOUC_BIN" build "$tmp/$p.sio" "${opts[@]}" -o "$tmp/$arch/$p" >"$tmp/build.log" 2>&1 || { tail -18 "$tmp/build.log";exit 1; }
    done
    (
        cd "$tmp/$arch"
        cp ../{start,equal,third,now}.dat .
        timeout 10 "${run[@]}" ./window >window.log
        timeout 10 "${run[@]}" ./event >out
        diff -u <(expected true;expected false;expected false;expected true) out
        [[ ! -e late.evd && $(wc -c <sample.evd) == $((72*19)) ]]
        # Fixed FCausalEffect fixture. Change exactly the version and insert
        # the ordinal after tick. Invalid ordinals still have well-formed bytes.
        while read -r _ n _ _;do
            {
                head -c19 sample.evd
                printf '%019d' 7
                dd if=sample.evd bs=19 skip=2 count=66 status=none
                printf '%019d' "$n"
                tail -c76 sample.evd
            } >"in-$n"
        done <../rows
        cmp in-1 event.evd
        timeout 10 "${run[@]}" ./conflict >out
        diff -u <(expected false;expected true) out
        timeout 15 "${run[@]}" ./grid >out
        diff -u ../expected out
        while read -r live n wrote _;do
            if [[ $wrote == true ]];then cmp "in-$n" "out-$live-$n";else [[ ! -e out-$live-$n ]];fi
        done <../rows
        echo "$arch matched 18 publication and 18 replay decisions at equal ticks"
    )
done
for arch in host arm;do
    (
        cd "$tmp/$arch"
        run=() peer=arm
        if [[ $arch == arm ]];then run=(qemu-aarch64);peer=host;fi
        cmp event.evd "../$peer/event.evd"
        mkdir registry
        cp "../$peer/event.evd" event.evd
        timeout 10 "${run[@]}" ./take 9<registry >out
        diff -u <(expected false;expected true;expected false;expected true) out
        cmp event.evd explicit.used
        cmp event.evd registry/acq-0000000000000000017-0000000000000000023.used
    )
done
echo "V7 receipts crossed both ABIs and excluded a V6 repeat in the same registry"

# Reuse the Lean model catalog, preserving its ceilings, payload handlers
# and expected results. Only the sample stamp and local policy change.
printf 'import BuiltinRecord\n#eval BuiltinRecord.generate "%s" (some 9223372036854775807)\n' "$tmp" >"$tmp/Models.lean"
lean4 "$tmp/Models.lean"
[[ $(wc -l <"$tmp/builtin.expected") == 54 ]]
sed '/^fn main/a\    let birth = evidence_clock("start.dat")
s/\.sample",17,23,100,/.sample",17,23,birth,event: 1,/' "$tmp/sample_writer.sio" >"$tmp/issue.sio"
sed '/^fn main/a\    let birth = evidence_clock("start.dat")\n    let now = evidence_clock("now.dat")
s/\.sample",17,23,100,110,10,/.sample",17,23,birth,now,10,event: 1,/' "$tmp/sample_reader.sio" >"$tmp/verify.sio"
for arch in host arm;do
    opts=() run=()
    if [[ $arch == arm ]];then opts=(--target aarch64-linux);run=(qemu-aarch64);fi
    for p in issue verify;do
        [[ $(grep -c 'event: 1,' "$tmp/$p.sio") == 54 ]]
        "$SOUC_BIN" build "$tmp/$p.sio" "${opts[@]}" -o "$tmp/$arch/$p" >"$tmp/build.log" 2>&1 || { tail -18 "$tmp/build.log";exit 1; }
    done
    (
        cd "$tmp/$arch"
        timeout 30 "${run[@]}" ./issue >out
        diff -u ../builtin.expected out
    )
done
for arch in host arm;do
    (
        cd "$tmp/$arch"
        timeout 30 ../host/verify >native
        timeout 30 qemu-aarch64 ../arm/verify >emulated
        diff -u ../builtin.expected native
        diff -u ../builtin.expected emulated
    )
done
echo "V7 matched 54 Lean cases across 49 models and four writer/reader ABI pairs"
