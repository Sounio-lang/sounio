#!/usr/bin/env bash
# ADR-009. V4 route selection and typed handler delivery.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/gate_assert.sh
gate_name study_route
source scripts/lib/resolve_souc.sh
sounio_require_souc
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export SOUNIO_STDLIB_PATH="$PWD/stdlib" LEAN_PATH="$tmp"
lean4() { "${LEAN_BIN:-lean}" -DwarningAsError=true "$@"; }
version=$(sed 's/.*:v//' formal/lean-toolchain)
[[ $(lean4 --version) == "Lean (version $version,"* ]]
for mod in EvidenceTransport OperationalPayload BuiltinRecord RuntimeStudy StudyRoute;do
    lean4 -o "$tmp/$mod.olean" "formal/$mod.lean" >"$tmp/$mod.log" || { cat "$tmp/$mod.log";exit 1; }
    if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/$mod.log";then exit 1;fi
done
require_nonempty_file "$tmp/StudyRoute.log" "empty Lean report for StudyRoute"
reports=$(count_matches "^'StudyRoute\." "$tmp/StudyRoute.log")
[[ $reports -eq 4 ]] || gate_fail "expected 4 StudyRoute axiom reports, got $reports"
printf 'import StudyRoute\n#eval StudyRoute.reader "%s"\n#eval RuntimeStudy.fixtures "%s"\n' "$tmp" "$tmp" >"$tmp/Generate.lean"
lean4 "$tmp/Generate.lean"
[[ $(wc -l <"$tmp/routes.expected") == 49 ]]
src=examples/epistemic/runtime_study
cp "$src"/{route,route_payload,handlers}.sio "$tmp/"
sed 's/FCausalEffect: accepted, FAcquisitionPolicy: policy/FAcquisitionPolicy: policy, FCausalEffect: accepted/' "$tmp/route.sio" >"$tmp/reversed.sio"
sed 's/FAcquisitionPolicy: policy)/FAcquisitionPolicy: policy, ceiling: 999)/' "$tmp/route.sio" >"$tmp/limited.sio"
sed -e '/^fn main/i fn path() -> string with IO { print("path ") "incoming.evd" }' \
    -e 's/route_study("incoming.evd"/route_study(path()/' "$tmp/route.sio" >"$tmp/effect.sio"
for arch in host arm;do
    opts=() run=()
    if [[ $arch == arm ]];then opts=(--target aarch64-linux);run=(qemu-aarch64);fi
    dir=$tmp/$arch
    mkdir "$dir"
    for name in builtin_writer route route_payload reversed limited effect all_routes;do
        "$SOUC_BIN" build "$tmp/$name.sio" "${opts[@]}" -o "$dir/$name" >"$tmp/log" 2>&1 ||
            { echo "$arch failed to compile $name";tail -20 "$tmp/log";exit 1; }
    done
    (
        cd "$dir"
        timeout 20 "${run[@]}" ./builtin_writer >written
        diff -u ../builtin.expected written
        cmp 43.evd ../maximum.reference
        expect() {
            local got
            got=$(timeout 10 "${run[@]}" "./$1")
            [[ $got == "$2" ]] || { echo "$arch $1 expected '$2' got '$got'";exit 1; }
        }
        both() { expect route "$1";expect reversed "$1"; }
        both 'failure 1'
        cp 43.evd incoming.evd
        both 'study 9223372036854775807 policy 4'
        expect limited 'failure 1'
        expect effect 'path study 9223372036854775807 policy 4'
        expect route_payload '9223372036854775807 4'
        if [[ $arch == host && ${SOUNIO_TRACE_RECORDS:-0} == 1 ]];then
            # Choose the final arm so misses must reuse the same buffer.
            cp 93.evd incoming.evd
            trace_route() {
                timeout 15 strace -qq -o trace -e trace=open,openat,read,close,mmap,munmap ./all_routes >out
                grep -qx -- "$1" out
                [[ $(grep -c '"incoming.evd"' trace) == 1 ]]
                [[ $(grep -c '^close(' trace) == 1 ]]
                # One payload read on the regular file, then an EOF probe.
                awk '/^read\(/ { n++; if ((n==1 && $NF!=bytes) || (n==2 && $NF!=0)) bad=1 }
                     /^mmap\(/ && !/MAP_NORESERVE/ { live[$NF]++; allocated++ }
                     /^munmap\(/ { split($1,a,"[,()]"); if ($NF!=0 || --live[a[2]]!=0) bad=1; freed++ }
                     END { exit (bad || n!=2 || allocated!=1 || freed!=1) }' bytes="$(wc -c <incoming.evd)" trace
            }
            trace_route '93 9223372036854775807 1'
        fi
        cp 67.evd incoming.evd
        both 'study 9223372036854775807 contrast 5'
        expect route_payload '42 5'
        cp 68.evd incoming.evd
        both 'failure 1'
        expect all_routes '68 9223372036854775807 1'
        # A malformed contract or inconsistent claim never calls a witness handler.
        mutate() {
            cp 43.evd incoming.evd
            printf '%019d' "$2" | dd of=incoming.evd bs=1 seek=$((19*$1)) conv=notrunc status=none
            both "failure $3"
            expect all_routes "-$3"
        }
        n=$(( $(wc -c <43.evd) / 19 ))
        mutate 2 0 1
        mutate 3 999 1
        expect limited 'study 9223372036854775807 policy 4'
        mutate 8 0 1
        mutate $((n-5)) 999 1
        mutate $((n-1)) 5 1
        mutate $((n-3)) 0 2
        if [[ $arch == host && ${SOUNIO_TRACE_RECORDS:-0} == 1 ]];then trace_route '-2';fi
        printf '%019d' 2 | dd of=incoming.evd bs=1 seek=$((19*(n-2))) conv=notrunc status=none
        both 'failure 1'
        expect all_routes '-1'
        if [[ $arch == host && ${SOUNIO_TRACE_RECORDS:-0} == 1 ]];then trace_route '-1';fi
        head -c -1 43.evd >incoming.evd
        both 'failure 1'
        cat 43.evd 43.evd >incoming.evd
        both 'failure 1'
        echo "$arch matched both route orders, payload, path effects, ceilings and failure controls"
    )
done
for writer in host arm;do
    for reader in host arm;do
        run=()
        if [[ $reader == arm ]];then run=(qemu-aarch64);fi
        (
            cd "$tmp/$writer"
            while read -r k rest;do
                cp "$k.evd" incoming.evd
                timeout 10 "${run[@]}" "../$reader/all_routes"
            done <../routes.expected >actual
            diff -u ../routes.expected actual
            echo "$writer to $reader passed 49 typed routes"
        )
    done
done
reject() {
    local name=$1 code=$2 edit=$3 rc=0
    sed "$edit" "$tmp/${4:-route}.sio" >"$tmp/$name.sio"
    "$SOUC_BIN" build "$tmp/$name.sio" -o "$tmp/$name" >"$tmp/log" 2>&1 || rc=$?
    if [[ $rc != 1 || -e "$tmp/$name" ]] || ! grep -Fq "error[$code]" "$tmp/log";then
        echo "expected $code for $name";tail -16 "$tmp/log";exit 1
    fi
}
reject swapped E471 's/FCausalEffect: accepted/FCausalEffect: policy/'
reject duplicate E471 's/FAcquisitionPolicy: policy/FCausalEffect: accepted/'
reject wrong_index E471 's/FAcquisitionPolicy,RuntimeStudy/FAcquisitionPolicy,S42/'
reject unknown E471 's/FCausalEffect:/FUnsupported:/'
reject missing E471 's/FCausalEffect: accepted, FAcquisitionPolicy: policy,\{0,1\}//;s/rejected,$/rejected/'
reject path_type E471 's/"incoming.evd"/42/'
reject fallback E471 's/, rejected,/, accepted,/'
reject ceiling E471 's/Policy: policy)/Policy: policy, ceiling: true)/'
reject unlabelled E471 's/FCausalEffect: accepted/accepted/'
reject effects E035 's/fn main() -> i64 with Epistemic, IO/fn main() -> i64 with Epistemic/'
reject result E471 '/fn reserve/,/^}/c\fn reserve(code:i64) -> i64 { code }' route_payload
reject epistemic E465 's/fn main() -> i64 with IO, Epistemic/fn main() -> i64 with IO/' route_payload
echo 'Twelve route contract controls passed'
