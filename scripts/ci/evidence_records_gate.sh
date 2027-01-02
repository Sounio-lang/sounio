#!/usr/bin/env bash
# ADR-009. Both targets consume the other target's files, and Lean's bytes.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/resolve_souc.sh
sounio_require_souc
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export SOUNIO_STDLIB_PATH="$PWD/stdlib" LEAN_PATH="$tmp"
lean4() { "${LEAN_BIN:-lean}" -DwarningAsError=true "$@"; }
version=$(sed 's/.*:v//' formal/lean-toolchain)
[[ $(lean4 --version) == "Lean (version $version,"* ]]
for mod in EvidenceTransport OperationalPayload AtomicRecord BuiltinRecord; do
    lean4 -o "$tmp/$mod.olean" "formal/$mod.lean" >"$tmp/$mod.log" || { cat "$tmp/$mod.log";exit 1; }
    if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/$mod.log";then exit 1;fi
done
[[ $(grep -c "^'" "$tmp/AtomicRecord.log") == 11 && $(grep -c "^'" "$tmp/BuiltinRecord.log") == 10 ]]
printf 'import BuiltinRecord\n#eval BuiltinRecord.generate "%s"\n#eval BuiltinRecord.fixtures "%s"\n' "$tmp" "$tmp" >"$tmp/Generate.lean"
lean4 "$tmp/Generate.lean"
[[ $(wc -l <"$tmp/builtin.expected") == 54 ]]
example=examples/epistemic/evidence_records
cp "$example"/contrast_{writer,reader}.sio "$tmp/"
cp "$example/snapshot.sio" "$example/repeat.sio" "$tmp/"
cat >"$tmp/policy.sio" <<'SIO'
fn accept(w:FiniteEvidence<FAcquisitionPolicy,S42>) -> i64 with Epistemic {
    payload_i64(freeze_payload(w))
}
fn reject(e:EvidenceFailure<FAcquisitionPolicy,S42>) -> i64 with Epistemic {
    0-failure_code(e)
}
fn main() -> i64 with Epistemic, IO {
    let t = replay_evidence(42,"FAcquisitionPolicy","policy.evd")
    print_int(resolve_evidence(t,accept,reject))
    0
}
SIO
sed 's/,"contrast.evd",12,5/,"contrast.evd",5,12/' "$tmp/contrast_writer.sio" >"$tmp/opposite.sio"
# The x86-64 scalar math table already assigns 93 to tan. Exercise both
# return conventions in the same build of the compiler.
"$SOUC_BIN" build tests/run-pass/native_libm_scalar_values.sio -o "$tmp/scalars" >"$tmp/log" 2>&1 || { tail -18 "$tmp/log";exit 1; }
timeout 8 "$tmp/scalars"
for arch in host arm;do
    dir=$tmp/$arch
    mkdir "$dir"
    opts=() run=()
    if [[ $arch == arm ]];then opts=(--target aarch64-linux);run=(qemu-aarch64);fi
    for name in builtin_writer builtin_reader contrast_writer contrast_reader policy opposite snapshot repeat;do
        "$SOUC_BIN" build "$tmp/$name.sio" "${opts[@]}" -o "$dir/$name" >"$tmp/log" 2>&1 || { tail -18 "$tmp/log";exit 1; }
    done
    (
        cd "$dir"
        timeout 20 "${run[@]}" ./builtin_writer >out
        diff -u ../builtin.expected out
        cmp 43.evd ../policy.reference
        [[ $(find . -name '*.evd' | wc -l) == 54 ]]
        timeout 20 "${run[@]}" ./builtin_reader >out
        diff -u ../builtin.expected out
        [[ $(timeout 8 "${run[@]}" ./policy) == -1 ]]
        for f in ../policy.changed* ../policy.claim ../policy.domain;do
            cp "$f" policy.evd
            [[ $(timeout 8 "${run[@]}" ./policy) == -1 ]] || { echo "accepted $f";exit 1; }
        done
        [[ $(find .. -maxdepth 1 -name 'policy.changed*' | wc -l) == 74 ]]
        for sample in reference changed0 premise;do
            cp "../policy.$sample" policy.evd
            case $sample in reference) want=256;; changed0) want=-64;; premise) want=-128;;esac
            [[ $(timeout 10 "${run[@]}" ./repeat) == "$want" ]]
            if [[ $arch == host && ${SOUNIO_TRACE_RECORDS:-0} == 1 ]];then
                timeout 10 strace -e trace=mmap,munmap,openat,close -o reads ./repeat >out
                [[ $(cat out) == "$want" ]]
                [[ $(grep -c '^openat(.*"policy.evd"' reads) == 64 ]]
                [[ $(grep -c '^close(.*= 0' reads) == 64 ]]
                # Exclude only the process-wide runtime arena and check every address.
                awk '/^mmap\(/ && !/MAP_NORESERVE/ { live[$NF]++; n++ }
                     /^munmap\(/ { split($1,a,"[,()]"); if ($NF != 0 || --live[a[2]] != 0) bad=1; freed++ }
                     END { exit (bad || n != 64 || freed != n) }' reads
            fi
        done
        echo "$arch replayed 64 valid, malformed and premise-failing records each"
        cp ../policy.premise policy.evd
        [[ $(timeout 8 "${run[@]}" ./policy) == -2 ]]
        printf '%019d' 2 | dd of=policy.evd bs=19 seek=76 conv=notrunc status=none
        [[ $(timeout 8 "${run[@]}" ./policy) == -1 ]]
        cp ../policy.updated policy.evd
        [[ $(timeout 8 "${run[@]}" ./policy) == 5 ]]
        cp ../policy.zero policy.evd
        [[ $(timeout 8 "${run[@]}" ./policy) == 0 ]]
        for form in short long nondigit overflow negative_zero sign;do
            cp ../policy.reference policy.evd
            case $form in
                short) truncate -s -1 policy.evd ;;
                long) printf 0 >>policy.evd ;;
                nondigit) printf X | dd of=policy.evd bs=1 seek=1406 conv=notrunc status=none ;;
                overflow) printf 9223372036854775808 | dd of=policy.evd bs=19 seek=74 conv=notrunc status=none ;;
                negative_zero) cp ../policy.negativeZero policy.evd ;;
                sign) printf '%019d' 2 | dd of=policy.evd bs=19 seek=76 conv=notrunc status=none ;;
            esac
            [[ $(timeout 8 "${run[@]}" ./policy) == -1 ]] || { echo "accepted $form";exit 1; }
        done
        (
            mkdir snapshot_case
            cd snapshot_case
            [[ $(timeout 8 "${run[@]}" ../snapshot) == -7 ]]
            [[ -f contrast.evd && ! -e later.evd ]]
            [[ $(timeout 8 "${run[@]}" ../contrast_reader) == "contrast -7" ]]
            echo "$arch preserved the path and both inputs through publication and replay"
        )
        if [[ ${SOUNIO_TRACE_RECORDS:-0} == 1 ]];then
            for err in ENOENT EPERM;do
                (
                    mkdir "$err"
                    cd "$err"
                    # Keep extra descriptors open to exercise multi-digit fd paths.
                    exec 10</dev/null 11</dev/null 12</dev/null 13</dev/null 14</dev/null
                    exec 3</dev/null 4</dev/null 5</dev/null 6</dev/null 7</dev/null 8</dev/null 9</dev/null
                    timeout 10 strace -o trace -e trace=linkat -e inject=linkat:error="$err":when=1 "${run[@]}" ../contrast_writer >out
                    grep -q "$err .*INJECTED" trace
                    grep -Eq '"/proc/self/fd/[0-9]{2,}".*AT_SYMLINK_FOLLOW.*= 0' trace
                    [[ $(cat out) == -7 && $(timeout 8 "${run[@]}" ../contrast_reader) == "contrast -7" ]]
                    rc=0
                    timeout 10 strace -o second -e inject=linkat:error="$err":when=1 "${run[@]}" ../opposite >out || rc=$?
                    [[ $rc == 1 && ! -s out ]]
                    grep -q 'AT_SYMLINK_FOLLOW.*EEXIST' second
                    [[ $(timeout 8 "${run[@]}" ../contrast_reader) == "contrast -7" ]]
                )
            done
            echo "$arch preserved exclusive publication with restricted AT_EMPTY_PATH"
        fi
        mkdir race
        cd race
        pids=()
        for n in {1..12};do
            cmd=contrast_writer
            if ((n%2));then cmd=opposite;fi
            timeout 10 "${run[@]}" "../$cmd" >"out$n" &
            pids+=("$!")
        done
        wins=0
        for pid in "${pids[@]}";do
            rc=0;wait "$pid" || rc=$?
            [[ $rc == 0 || $rc == 1 ]]
            if [[ $rc == 0 ]];then wins=$((wins+1));fi
        done
        [[ $wins == 1 && $(cat out* | wc -l) == 1 ]]
        answer=$(cat out*)
        [[ $answer == 7 || $answer == -7 ]]
        [[ $(timeout 8 "${run[@]}" ../contrast_reader) == "contrast $answer" ]]
        echo "$arch passed 54 records, 74 changed headers, malformed inputs and a 12-writer race"
    )
done
for f in "$tmp/host/"*.evd;do
    [[ ${f##*/} == policy.evd ]] || cmp "$f" "$tmp/arm/${f##*/}"
done
(cd "$tmp/host" && timeout 20 qemu-aarch64 ../arm/builtin_reader >cross && diff -u ../builtin.expected cross)
(cd "$tmp/arm" && timeout 20 ../host/builtin_reader >cross && diff -u ../builtin.expected cross)
echo 'Byte identity and both cross-target consumers passed'

reject() {
    local label=$1 fixture=$2 edit=$3 code=$4 rc=0
    sed "$edit" "$tmp/contrast_$fixture.sio" >"$tmp/$label.sio"
    if cmp -s "$tmp/contrast_$fixture.sio" "$tmp/$label.sio";then exit 1;fi
    "$SOUC_BIN" build "$tmp/$label.sio" -o "$tmp/$label" >"$tmp/log" 2>&1 || rc=$?
    if [[ $rc != 1 || -e "$tmp/$label" ]] || ! grep -Fq "error[$code]" "$tmp/log";then
        echo "expected $code for $label";tail -16 "$tmp/log";exit 1
    fi
}
reject writer_io writer 's/with IO, /with /; /print_int/d' E035
reject reader_io reader 's/with IO, /with /g; /^    print("/d; s/print_int(resolve_evidence(t,show,problem)).*/let answer = resolve_evidence(t,show,problem)/' E035
reject panic writer 's/, Panic//' E467
reject count writer 's/,12,5)/,12)/' E468
reject width writer 's/,12,5)/,12,5,0,0)/' E468
reject path reader 's/"contrast.evd"/1/' E468
reject extra reader 's/"contrast.evd"/"contrast.evd",1/' E468
reject stale reader 's/,S42>/,S43>/g' E471
reject unused reader '/print_int/d' E040
reject reuse reader '/print_int/p' E039
reject decimal writer 's/,12,5)/,12,5.0)/' E468
if "$SOUC_BIN" build "$tmp/contrast_writer.sio" --target aarch64-macos -o "$tmp/nonlinux" >"$tmp/log" 2>&1 ||
   [[ -e "$tmp/nonlinux" ]] || ! grep -Fq 'evidence records require Linux' "$tmp/log";then
    tail -12 "$tmp/log";exit 1
fi
echo 'Effects, arity, ownership, study identity and unsupported target controls passed'

if [[ ${SOUNIO_TRACE_RECORDS:-0} == 1 ]];then
    (
        cd "$tmp/host"
        for point in open:1 openat:1 write:1 fsync:1 linkat:1 fsync:2 close:1 close:2;do
            mkdir "$point"
            (
                cd "$point"
                rc=0
                call=${point%:*}
                timeout 10 strace -o trace -e inject="$call:error=EIO:when=${point#*:}" ../contrast_writer >out || rc=$?
                [[ $rc == 1 && ! -s out ]]
                grep -q "^$call(.*EIO.*INJECTED" trace
                case "$point" in
                    fsync:2|close:*) [[ $(../contrast_reader) == 'contrast -7' ]] ;;
                    *) [[ ! -e contrast.evd ]] ;;
                esac
            )
        done
        mkdir short
        cd short
        rc=0
        timeout 10 strace -o trace -e inject=write:retval=8:when=1 ../contrast_writer >out || rc=$?
        [[ $rc == 1 && ! -s out && ! -e contrast.evd ]]
        grep -q '^write(.*= 8 .*INJECTED' trace
    )
    echo 'Eight injected Linux errors and a short write preserved atomic visibility'
fi
