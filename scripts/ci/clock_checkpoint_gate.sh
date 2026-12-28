#!/usr/bin/env bash
# ADR-009. Verify process restart, prefix agreement and SC1 bytes.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/gate_assert.sh
gate_name clock_checkpoint
source scripts/lib/resolve_souc.sh
sounio_require_souc
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export SOUNIO_STDLIB_PATH="$PWD/stdlib" LEAN_PATH="$tmp"
lean4() { "${LEAN_BIN:-lean}" -DwarningAsError=true "$@"; }
version=$(sed 's/.*:v//' formal/lean-toolchain)
[[ $(lean4 --version) == "Lean (version $version,"* ]]
for mod in EvidenceTransport OperationalPayload BuiltinRecord SampleWindow EvidenceClock PublicationEvent ClockHistory ClockCheckpoint ClockReference;do
    lean4 -o "$tmp/$mod.olean" "formal/$mod.lean" >"$tmp/$mod.log" || { cat "$tmp/$mod.log";exit 1; }
    if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/$mod.log";then exit 1;fi
done
require_nonempty_file "$tmp/ClockCheckpoint.log" "empty Lean report for ClockCheckpoint"
reports=$(count_matches "^'ClockCheckpoint\." "$tmp/ClockCheckpoint.log")
[[ $reports -eq 6 ]] || gate_fail "expected 6 ClockCheckpoint axiom reports, got $reports"
require_nonempty_file "$tmp/ClockReference.log" "empty Lean report for ClockReference"
reports=$(count_matches "^'ClockReference\." "$tmp/ClockReference.log")
[[ $reports -eq 7 ]] || gate_fail "expected 7 ClockReference axiom reports, got $reports"
grep '^83 67 49 ' "$tmp/ClockCheckpoint.log" >"$tmp/wire"
cp examples/epistemic/runtime_study/{checkpoint.sio,resume.sio,handlers.sio,start.dat,now.dat} "$tmp"
cat >"$tmp/verify.sio" <<'SIO'
use handlers::report
fn show(t:EvidenceClock) -> i64 with IO, Epistemic {
    print_int(clock_status(t)) print(" ") print_int(clock_tick(t)) print("\n")
    0
}
fn main() -> i64 with IO, Epistemic {
    show(clock_at(0))
    show(clock_at(1))
    let a = evidence_clock("start.dat")
    show(a)
    show(resume_clock("candidate",42,2))
    show(clock_at(1))
    show(clock_at(2))
    let now = resume_clock("study.clock",42,2)
    show(now)
    show(checkpoint_clock("study.clock",42,2))
    show(checkpoint_clock("alias",43,2))
    show(resume_clock("other",43,2))
    show(clock_at(9223372036854775807))
    show(resume_clock("study.clock",42,9223372036854775807))
    let b = evidence_clock("third.dat")
    show(b)
    show(resume_clock("study.clock",42,2))
    show(clock_at(3))
    let origin = clock_at(1)
    let w = replay_sample_at(42,"FCausalEffect","first.evd",17,23,origin,b,10,event: 1,12,5)
    print_int(report(w)) print("\n")
    0
}
SIO
cat >"$tmp/sample.sio" <<'SIO'
use handlers::report
fn main() -> i64 with IO, Epistemic {
    let t = evidence_clock("start.dat")
    let w = try_record_sample(42,"FCausalEffect","first.evd",17,23,t,event: 1,12,5)
    print_int(report(w)) print("\n")
    0
}
SIO
cat >"$tmp/expected" <<'OUT'
24 0
24 0
0 100
24 0
0 100
24 0
0 103
25 0
24 0
24 0
24 0
24 0
0 105
24 0
0 105
study 42 contrast -7
OUT
reject() {
    printf 'fn main() -> i64 with %s { let t = %s 0 }\n' "$2" "$3" >"$tmp/bad.sio"
    if "$SOUC_BIN" check "$tmp/bad.sio" >"$tmp/bad.log" 2>&1;then echo "accepted $3";exit 1;fi
    grep -Fq "error[$1]" "$tmp/bad.log" || { cat "$tmp/bad.log";exit 1; }
}
reject E035 Epistemic 'checkpoint_clock("x",1,2)'
reject E035 Epistemic 'resume_clock("x",1,2)'
reject E465 IO 'clock_at(1)'
reject E468 IO,Epistemic 'clock_at(1,2)'
reject E468 IO,Epistemic 'resume_clock("x",1)'
reject E468 IO,Epistemic 'resume_clock("x",1,true)'
reject E468 IO,Epistemic 'checkpoint_clock(1,2,3)'
reject E468 IO,Epistemic 'checkpoint_clock("x",1,n: 2)'
for arch in host arm;do
    opts=() run=()
    if [[ $arch == arm ]];then opts=(--target aarch64-linux);run=(qemu-aarch64);fi
    mkdir "$tmp/$arch"
    for p in checkpoint resume sample verify;do
        "$SOUC_BIN" build "$tmp/$p.sio" "${opts[@]}" -o "$tmp/$arch/$p" >"$tmp/build.log" 2>&1 || { tail -16 "$tmp/build.log";exit 1; }
    done
    (
        cd "$tmp/$arch"
        cp ../{start,now}.dat .
        timeout 10 "${run[@]}" ./checkpoint >out
        diff -u <(echo '0 103') out
        od -An -v -tu1 study.clock | xargs >bytes
        diff -u ../wire bytes
        timeout 10 "${run[@]}" ./sample >out
        grep -Fxq 'study 42 contrast -7' out
    )
done
for writer in host arm;do
    for reader in host arm;do
        (
            cd "$tmp/$writer"
            run=()
            if [[ $reader == arm ]];then run=(qemu-aarch64);fi
            timeout 10 "${run[@]}" "../$reader/resume" >out
            diff -u <(printf '0 103\n0 100\n') out
            printf '00 00 0000 3 6 000 105\n' >third.dat
            cp study.clock other
            printf '\053' | dd of=other bs=1 seek=8 conv=notrunc status=none
            for defect in missing short extra magic stream count divergence decrease range negative;do
                cp study.clock candidate
                case $defect in
                    missing) rm candidate ;;
                    short) truncate -s39 candidate ;;
                    extra) printf x >>candidate ;;
                    magic) printf X | dd of=candidate bs=1 seek=0 conv=notrunc status=none ;;
                    stream) cp other candidate ;;
                    count) printf '\003' | dd of=candidate bs=1 seek=16 conv=notrunc status=none ;;
                    divergence) printf '\143' | dd of=candidate bs=1 seek=24 conv=notrunc status=none ;;
                    decrease) printf '\143' | dd of=candidate bs=1 seek=32 conv=notrunc status=none ;;
                    range) printf '\020' | dd of=candidate bs=1 seek=34 conv=notrunc status=none ;;
                    negative) printf '\200' | dd of=candidate bs=1 seek=39 conv=notrunc status=none ;;
                esac
                timeout 10 "${run[@]}" "../$reader/verify" >out
                diff -u ../expected out || { echo "$writer to $reader failed $defect";exit 1; }
                [[ ! -e alias ]]
            done
            echo "$writer to $reader passed SC1 restart, ten refusals, retry and historical V7 replay"
        )
    done
done

# Exercise a multi-page image, a partial overlap and growth after adoption.
sed '/^fn save/,$d' examples/epistemic/runtime_study/history.sio >"$tmp/paths"
for p in large extend;do cp "$tmp/paths" "$tmp/$p.sio";done
cat >>"$tmp/large.sio" <<'SIO'
fn main() -> i64 with IO, Epistemic, Mut, Div, Panic, Alloc {
    let last = advance(1,1025)
    let saved = checkpoint_clock("large.sc",9223372036854775807,1025)
    print_int(clock_tick(last)) print(" ") print_int(clock_tick(saved)) print("\n")
    0
}
SIO
cat >>"$tmp/extend.sio" <<'SIO'
fn main() -> i64 with IO, Epistemic, Mut, Div, Panic, Alloc {
    let early = advance(1,512)
    let restored = resume_clock("large.sc",9223372036854775807,1025)
    let final_tick = advance(1026,1031)
    print_int(clock_tick(early)) print(" ") print_int(clock_tick(restored)) print(" ")
    print_int(clock_tick(final_tick)) print("\n")
    var i = 1
    while i <= 1031 {
        let prior = clock_at(i)
        if clock_status(prior) != 0 || clock_tick(prior) != i { return 1 }
        i = i+1
    }
    0
}
SIO
for i in {1..1031};do
    printf '00 00 0000 %d 6 %03d %03d\n' "$i" "$((i/1000))" "$((i%1000))" >"$tmp/$i.dat"
done
sed 's/9223372036854775807,1025)/9223372036854775807,1025,reference_fd: 9)/' "$tmp/extend.sio" >"$tmp/extend_checked.sio"
for arch in host arm;do
    opts=()
    if [[ $arch == arm ]];then opts=(--target aarch64-linux);fi
    for p in large extend extend_checked;do
        "$SOUC_BIN" build "$tmp/$p.sio" "${opts[@]}" -o "$tmp/$arch/$p" >"$tmp/build.log" 2>&1 || { tail -16 "$tmp/build.log";exit 1; }
    done
done
(
    cd "$tmp"
    timeout 30 ./host/large >out
    grep -Fxq '1025 1025' out
    timeout 30 qemu-aarch64 ./arm/extend >out
    grep -Fxq '512 1025 1031' out
    mv large.sc native.sc
    timeout 30 qemu-aarch64 ./arm/large >out
    grep -Fxq '1025 1025' out
    cmp native.sc large.sc
    timeout 30 qemu-aarch64 ./arm/extend_checked 9<native.sc >out
    grep -Fxq '512 1025 1031' out
    timeout 30 ./host/extend_checked 9<native.sc >out
    grep -Fxq '512 1025 1031' out
    timeout 30 ./host/extend >out
    grep -Fxq '512 1025 1031' out
)
echo "Both targets restored 1025 ticks over 512, grew and verified every ordinal through 1031"

if [[ ${SOUNIO_TRACE_RECORDS:-0} == 1 ]];then
    (
        cd "$tmp/host"
        timeout 10 strace -qq -e trace=read,close,munmap -e inject=read:error=EIO:when=1 -o trace ./resume >out
        grep -q 'EIO.*INJECTED' trace
        grep -Eq 'close\(.*\).* = 0' trace
        grep -Eq 'munmap\(.*, 48\).* = 0' trace
        diff -u <(printf '25 0\n24 0\n') out
        echo "Read failure closed the descriptor, released the staging map and left no history"
    )
fi

# Both ABIs compete for a single immutable destination. A loser must
# report publication failure and leave the winner's exact bytes intact.
(
    cd "$tmp"
    pids=()
    for i in {1..16};do
        if ((i % 2));then
            timeout 15 ./host/checkpoint >"attempt$i" &
        else
            timeout 15 qemu-aarch64 ./arm/checkpoint >"attempt$i" &
        fi
        pids+=("$!")
    done
    for pid in "${pids[@]}";do wait "$pid";done
    [[ $(grep -lFx '0 103' attempt* | wc -l) == 1 ]]
    [[ $(grep -lFx '25 0' attempt* | wc -l) == 15 ]]
    cmp study.clock host/study.clock
    echo "One of 16 mixed writers published the exact SC1 image"
)

# Independently generated anchors for a cold restart. Endpoints, count
# and ID agree even when the middle observation differs.
cp examples/epistemic/runtime_study/reference.sio "$tmp/"
cat >"$tmp/anchor.sio" <<'SIO'
fn main() -> i64 with IO, Epistemic {
    let a = evidence_clock("start.dat")
    let b = evidence_clock("now.dat")
    let c = evidence_clock("third.dat")
    let saved = checkpoint_clock("anchor.sc",42,3)
    clock_status(saved)
}
SIO
cat >"$tmp/retry.sio" <<'SIO'
fn show(t:EvidenceClock) -> i64 with IO, Epistemic {
    print_int(clock_status(t)) print(" ") print_int(clock_tick(t)) print("\n")
    0
}
fn recover(path:string, fd:i64) -> i64 with IO, Epistemic {
    show(resume_clock(path,42,3,reference_fd: fd))
}
fn main() -> i64 with IO, Epistemic {
    recover("changed.sc",9)
    show(clock_at(2))
    recover("anchor.sc",4294967305)
    recover("anchor.sc",0-1)
    recover("anchor.sc",9)
    show(clock_at(2))
    show(resume_clock("anchor.sc",42,3))
    recover("changed.sc",9)
    show(clock_at(2))
    recover("anchor.sc",9)
    0
}
SIO
reject E035 Epistemic 'resume_clock("x",42,3,reference_fd: 9)'
reject E465 IO 'resume_clock("x",42,3,reference_fd: 9)'
reject E468 IO,Epistemic 'resume_clock("x",42,3,9)'
reject E468 IO,Epistemic 'resume_clock("x",42,3,reference_fd: true)'
reject E468 IO,Epistemic 'resume_clock("x",42,3,reference_fd: 9,reference_fd: 9)'
reject E468 IO,Epistemic 'checkpoint_clock("x",42,3,reference_fd: 9)'
for arch in host arm;do
    opts=() run=()
    if [[ $arch == arm ]];then opts=(--target aarch64-linux);run=(qemu-aarch64);fi
    for p in anchor reference retry;do
        "$SOUC_BIN" build "$tmp/$p.sio" "${opts[@]}" -o "$tmp/$arch/$p" >"$tmp/build.log" 2>&1 || { tail -16 "$tmp/build.log";exit 1; }
    done
    (
        cd "$tmp/$arch"
        timeout 10 "${run[@]}" ./anchor
        cp anchor.sc changed.sc
        printf '\146' | dd of=changed.sc bs=1 seek=32 conv=notrunc status=none
    )
done
for arch in host arm;do
    (
        cd "$tmp/$arch"
        peer=arm run=()
        if [[ $arch == arm ]];then peer=host;run=(qemu-aarch64);fi
        anchor="../$peer/anchor.sc"
        cmp anchor.sc "$anchor"
        cp changed.sc candidate.sc
        timeout 10 "${run[@]}" ./reference 9<"$anchor" >out
        diff -u <(printf '24 0\n24 0\n') out
        cp anchor.sc candidate.sc
        ln candidate.sc alias.sc
        timeout 10 "${run[@]}" ./reference 9<alias.sc >out
        diff -u <(printf '24 0\n24 0\n') out
        timeout 10 "${run[@]}" ./reference 9<&- >out
        diff -u <(printf '25 0\n24 0\n') out
        for kind in short long invalid;do
            cp anchor.sc scratch.sc
            case $kind in
                short) truncate -s47 scratch.sc ;;
                long) printf x >>scratch.sc ;;
                invalid) printf X | dd of=scratch.sc bs=1 seek=0 conv=notrunc status=none
                         cp scratch.sc candidate.sc ;;
            esac
            timeout 10 "${run[@]}" ./reference 9<scratch.sc >out
            want=25
            if [[ $kind == invalid ]];then want=24;fi
            diff -u <(printf '%s 0\n24 0\n' "$want") out
        done
        cp anchor.sc candidate.sc
        exec 9<"$anchor"
        [[ $(dd bs=1 count=1 status=none <&9) == S ]]
        timeout 10 "${run[@]}" ./reference >out
        diff -u <(printf '0 105\n0 103\n') out
        timeout 10 "${run[@]}" ./retry >out
        diff -u <(printf '24 0\n24 0\n24 0\n24 0\n0 105\n0 103\n24 0\n24 0\n0 103\n0 105\n') out
        [[ $(dd bs=1 count=1 status=none <&9) == C ]]
        exec 9<&-
        echo "$arch verified foreign reference, rejected conflicting ticks and aliases, retained policy and descriptor offset"
    )
done

if [[ ${SOUNIO_TRACE_RECORDS:-0} == 1 ]];then
    (
        cd "$tmp/host"
        timeout 10 strace -qq -e trace=pread64,close,munmap -e inject=pread64:error=EIO:when=1 -o trace ./reference 9<../arm/anchor.sc >out
        grep -q 'pread64(9,.*EIO.*INJECTED' trace
        if grep -q 'close(9)' trace;then exit 1;fi
        grep -Eq 'munmap\(.*, 312\).* = 0' trace
        grep -Eq 'munmap\(.*, 56\).* = 0' trace
        diff -u <(printf '25 0\n24 0\n') out
        echo "Failed reference read released both mappings without closing the borrowed descriptor"
    )
fi
