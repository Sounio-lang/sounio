#!/usr/bin/env bash
# ADR-009. Replay external clock sequences against the Lean transition model.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/gate_assert.sh
gate_name evidence_clock
source scripts/lib/resolve_souc.sh
sounio_require_souc
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export SOUNIO_STDLIB_PATH="$PWD/stdlib" LEAN_PATH="$tmp"
lean4() { "${LEAN_BIN:-lean}" -DwarningAsError=true "$@"; }
version=$(sed 's/.*:v//' formal/lean-toolchain)
[[ $(lean4 --version) == "Lean (version $version,"* ]]
for mod in EvidenceTransport OperationalPayload BuiltinRecord SampleWindow EvidenceClock;do
    lean4 -o "$tmp/$mod.olean" "formal/$mod.lean" >"$tmp/$mod.log" || { cat "$tmp/$mod.log";exit 1; }
    if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/$mod.log";then exit 1;fi
done
require_nonempty_file "$tmp/EvidenceClock.log" "empty Lean report for EvidenceClock"
reports=$(count_matches "^'EvidenceClock\." "$tmp/EvidenceClock.log")
[[ $reports -eq 10 ]] || gate_fail "expected 10 EvidenceClock axiom reports, got $reports"
grep -E '^[0-9]+ [0-9]+$' "$tmp/EvidenceClock.log" >"$tmp/expected"
[[ $(wc -l <"$tmp/expected") == 103 ]]
cp examples/epistemic/runtime_study/{handlers.sio,window.sio,capture.sio,clock.sio,start.dat,now.dat} "$tmp/"
sed 's/,current,10,/,birth,10,/' "$tmp/clock.sio" >"$tmp/stale.sio"
cat >"$tmp/read.sio" <<'SIO'
fn read(path:string) -> EvidenceClock with IO, Epistemic {
    evidence_clock(path)
}
fn display(t:EvidenceClock) -> i64 with IO, Epistemic {
    print_int(clock_status(t)) print(" ") print_int(clock_tick(t)) print("\n")
    0
}
fn main() -> i64 with IO, Epistemic, Mut {
    var i = 0
    while i < 2 {
        display(read("start.dat"))
        i = i + 1
    }
    display(evidence_clock("now.dat"))
    0
}
SIO
sed '/    var i/,$d' "$tmp/read.sio" >"$tmp/trace.sio"
for i in {1..103}; do
    n=$i tick=$i
    if ((i >= 100));then tick=999999;fi
    if ((i == 102));then tick=0;fi
    if ((i == 103));then n=102;fi
    printf '00 00 0000 %d 6 %03d %03d\n' "$n" "$((tick/1000))" "$((tick%1000))" >"$tmp/$i.dat"
    echo "    display(read(\"$i.dat\"))" >>"$tmp/trace.sio"
done
printf '    0\n}\n' >>"$tmp/trace.sio"
sed 's/17,23,100/17,23,0/g' "$tmp/window.sio" >"$tmp/zero.sio"
sed 's/17,23,100/17,23,0/g' "$tmp/clock.sio" >"$tmp/epoch.sio"
cat >"$tmp/take.sio" <<'SIO'
use handlers::report
fn take(t:EvidenceClock) -> i64 with IO, Epistemic {
    let x = consume_acquisition_at(42,"FCausalEffect","sample.evd",17,23,100,t,10,directory_fd: 9,12,5)
    print_int(report(x)) print("\n")
    0
}
fn main() -> i64 with IO, Epistemic {
    let a = evidence_clock("start.dat")
    let b = evidence_clock("now.dat")
    take(a)
    take(b)
    0
}
SIO
sed 's/verify(birth,current)/verify(current,current)/' "$tmp/capture.sio" >"$tmp/relabel.sio"
cat >"$tmp/origin_take.sio" <<'SIO'
use handlers::report
fn main() -> i64 with IO, Epistemic {
    let a = evidence_clock("start.dat")
    let b = evidence_clock("now.dat")
    let x = consume_sample_at(42,"FCausalEffect","sample.evd",17,23,a,b,10,"explicit.used",12,5)
    print_int(report(x)) print("\n")
    let y = consume_acquisition_at(42,"FCausalEffect","sample.evd",17,23,a,b,10,12,5)
    print_int(report(y)) print("\n")
    0
}
SIO
cat >"$tmp/advance.sio" <<'SIO'
use handlers::report
fn value() -> i64 with IO, Epistemic {
    let later = evidence_clock("now.dat")
    print_int(clock_tick(later)) print("\n")
    12
}
fn main() -> i64 with IO, Epistemic {
    let birth = evidence_clock("start.dat")
    let x = try_record_sample(42,"FCausalEffect","late.evd",17,23,birth,value(),5)
    print_int(report(x)) print("\n")
    0
}
SIO
grep '^origin ' "$tmp/EvidenceClock.log" >"$tmp/origins"
[[ $(wc -l <"$tmp/origins") == 18 ]]
reject() {
    printf 'fn main() -> i64 with %s { let x = %s 0 }\n' "$2" "$3" >"$tmp/bad.sio"
    if "$SOUC_BIN" check "$tmp/bad.sio" >"$tmp/bad.log" 2>&1;then echo "accepted $3";exit 1;fi
    grep -Fq "error[$1]" "$tmp/bad.log" || { cat "$tmp/bad.log";exit 1; }
}
reject E465 IO 'evidence_clock("x")'
reject E035 Epistemic 'evidence_clock("x")'
reject E466 IO,Epistemic '3 as EvidenceClock'
reject E466 IO,Epistemic 'evidence_clock("x") as i64'
reject E468 IO,Epistemic 'clock_tick(3)'
reject E468 IO,Epistemic 'evidence_clock(3)'
reject E468 IO,Epistemic 'evidence_clock(path:"x")'
reject E468 IO,Epistemic 'clock_status()'
reject E468 IO,Epistemic 'replay_sample_at(42,"FCausalEffect","x",17,23,evidence_clock("a"),100,10,12,5)'
reject E468 IO,Epistemic 'try_record_sample(42,"FCausalEffect","x",17,23,100,evidence_clock("a"),5)'
reject E468 IO,Epistemic 'try_record_sample(42,"FCausalEffect","x",17,evidence_clock("a"),100,12,5)'
for arch in host arm;do
    opts=() run=()
    if [[ $arch == arm ]];then opts=(--target aarch64-linux);run=(qemu-aarch64);fi
    for p in window clock stale read trace take zero epoch capture advance relabel origin_take;do
        "$SOUC_BIN" build "$tmp/$p.sio" "${opts[@]}" -o "$tmp/$p" >"$tmp/build.log" 2>&1 || { cat "$tmp/build.log";exit 1; }
    done
    (
        cd "$tmp"
        invoke() { timeout 10 "${run[@]}" "./$1" >out; }
        mv origin_take "origin_take-$arch"
        invoke trace
        diff -u expected out
        invoke advance
        diff -u <(printf '103\nstudy 42 failure 1\n') out
        [[ ! -e late.evd ]]
        (
            mkdir "origin-$arch"
            cd "origin-$arch"
            frame() { printf '00 00 0000 %d 6 %03d %03d\n' "$1" "$(($2/1000))" "$(($2%1000))"; }
            while read -r _ first second replay publish;do
                frame 1 "$first" >start.dat
                frame 2 "$second" >now.dat
                invoke ../capture
                ok='study 42 contrast -7'
                fail='study 42 failure 1'
                want=$fail late=$fail
                if ((replay));then want=$ok;fi
                if ((publish));then late=$ok;fi
                diff -u <(printf '%s\n' "$ok" "$want" "$late") out
                [[ -s sample.evd ]]
                if ((publish));then cmp sample.evd late.evd;rm late.evd;else [[ ! -e late.evd ]];fi
                rm sample.evd
            done <../origins
        )
        invoke relabel
        diff -u <(printf 'study 42 contrast -7\nstudy 42 failure 1\nstudy 42 failure 1\n') out
        [[ ! -e late.evd ]]
        cp sample.evd "$arch.evd"
        mv sample.evd typed.evd
        (
            cd "origin-$arch"
            rm start.dat
            invoke ../capture
            diff -u <(printf 'study 42 failure 1\n%.0s' 1 2 3) out
            [[ ! -e sample.evd && ! -e late.evd ]]
        )
        invoke window
        cmp typed.evd sample.evd
        invoke clock
        diff -u <(printf '0 100\n0 103\nstudy 42 contrast -7\n') out
        invoke stale
        diff -u <(printf '0 100\n0 103\nstudy 42 failure 1\n') out
        mkdir "$arch"
        invoke take 9<"$arch"
        diff -u <(printf 'study 42 failure 1\nstudy 42 contrast -7\n') out
        cmp sample.evd "$arch/acq-0000000000000000017-0000000000000000023.used"
        cp now.dat saved
        printf '00 00 0000 2 6 000 100\n' >now.dat
        invoke stale
        diff -u <(printf '0 100\n0 100\nstudy 42 contrast -7\n') out
        printf '00 00 0000 2 6 000 099\n' >now.dat
        invoke stale
        diff -u <(printf '0 100\n22 0\nstudy 42 failure 1\n') out
        rm sample.evd
        invoke zero
        printf '00 00 0000 2 6 000 000\n' >now.dat
        invoke epoch
        diff -u <(printf '0 100\n22 0\nstudy 42 failure 1\n') out
        mv saved now.dat
        invoke read
        diff -u <(printf '0 100\n5 0\n5 0\n') out
        cp start.dat original
        rm start.dat
        poison() {
            if (($# == 2));then printf '%b' "$2" >start.dat;fi
            invoke read
            diff -u <(printf '%d 0\n' "$1" "$1" "$1") out
        }
        poison 2
        poison 2 ''
        poison 3 '00 00 0000 1 6 000 100'
        poison 3 '00 00 0000 1 6 000 100\nX'
        poison 3 '00 00 0000 1 6 000 10\0\n'
        poison 3 '00 00 0000 1 6 000:100\n'
        poison 3 '00 00 0000 1 6 000 10x\n'
        poison 3 '00 00 0000 01 6 000 100\n'
        poison 4 '00 00 0001 1 6 000 100\n'
        poison 5 '00 00 0000 2 6 000 100\n'
        poison 6 '00 00 0000 1 5 000 100\n'
        mv original start.dat
        rm sample.evd
        echo "$arch matched 103 Lean transitions, 18 origin pairs, loop, malformed frames and sample consumption"
    )
done
# Consume each typed writer's record with the other ABI in a fresh namespace.
for arch in host arm;do
    (
        cd "$tmp"
        run=() peer=arm
        if [[ $arch == arm ]];then run=(qemu-aarch64);peer=host;fi
        mkdir "cross-$arch"
        cp start.dat now.dat "cross-$arch/"
        cp "$peer.evd" "cross-$arch/sample.evd"
        cd "cross-$arch"
        timeout 10 "${run[@]}" "../origin_take-$arch" >out
        diff -u <(printf 'study 42 contrast -7\nstudy 42 contrast -7\n') out
        cmp sample.evd explicit.used
        cmp sample.evd acq-0000000000000000017-0000000000000000023.used
    )
done
echo "Typed capture and both receipt forms passed in both ABI directions"
