#!/usr/bin/env bash
# ADR-009. V4 keeps the full requested ID across static and dynamic callers.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/gate_assert.sh
gate_name runtime_study
source scripts/lib/resolve_souc.sh
sounio_require_souc
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export SOUNIO_STDLIB_PATH="$PWD/stdlib" LEAN_PATH="$tmp"
lean4() { "${LEAN_BIN:-lean}" -DwarningAsError=true "$@"; }
version=$(sed 's/.*:v//' formal/lean-toolchain)
[[ $(lean4 --version) == "Lean (version $version,"* ]]
for mod in EvidenceTransport OperationalPayload BuiltinRecord RuntimeStudy;do
    lean4 -o "$tmp/$mod.olean" "formal/$mod.lean" >"$tmp/$mod.log" || { cat "$tmp/$mod.log";exit 1; }
    if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/$mod.log";then exit 1;fi
done
require_nonempty_file "$tmp/RuntimeStudy.log" "empty Lean report for RuntimeStudy"
reports=$(count_matches "^'RuntimeStudy\." "$tmp/RuntimeStudy.log")
[[ $reports -eq 6 ]] || gate_fail "expected 6 RuntimeStudy axiom reports, got $reports"
printf 'import RuntimeStudy\n#eval RuntimeStudy.fixtures "%s"\n' "$tmp" >"$tmp/Generate.lean"
printf '#eval RuntimeStudy.matrix "%s"\n' "$tmp" >>"$tmp/Generate.lean"
lean4 "$tmp/Generate.lean"
[[ $(wc -l <"$tmp/matrix.expected") == 36 && $(grep -c ' 4$' "$tmp/matrix.expected") == 6 ]]
[[ $(wc -l <"$tmp/builtin.expected") == 54 ]]
src=examples/epistemic/runtime_study
cp "$src/"*.sio examples/epistemic/evidence_records/contrast_{reader,writer}.sio "$tmp/"
sed 's/parallel_evidence_until(a,b,receipt,receipt,compare,.*/parallel_evidence(a,b,receipt,receipt,compare)/' "$src/pair.sio" >"$tmp/local.sio"
cat >"$tmp/order.sio" <<'SIO'
use handlers::report
fn mark(n:i64) -> i64 with IO { print_int(n) print(" ") n }
fn path() -> string with IO { print("path ") "ordered.evd" }
fn main() -> i64 with Epistemic, IO {
    let a = try_record_study(mark(10000000),"FCausalEffect",path(),mark(12),mark(5))
    print_int(report(a)) print("\n")
    let b = replay_study(mark(10000000),"FCausalEffect",path())
    print_int(report(b)) print("\n")
    let c = try_study(0-1,"FCausalEffect",12,5)
    print_int(report(c)) print("\n")
    0
}
SIO
cat >"$tmp/promote.sio" <<'SIO'
fn main() -> i64 with Epistemic, IO {
    let w = finite_evidence(9999999,"FCausalEffect",12,5)
    let p = freeze_payload(w)
    let r = runtime_payload(p)
    print_int(study_id(r)) print(" ") print_int(payload_i64(r)) print(" ")
    print_int(seal_id(p)) print(" ") print_int(seal_family(p)) print("\n")
    0
}
SIO
cat >"$tmp/matrix.sio" <<'SIO'
fn ok(id:i64,w:FiniteEvidence<FAcquisitionPolicy,RuntimeStudy>) -> i64 with Epistemic, IO {
    if study_id(w) != id { return 99 }
    print_int(id) print(" ")
    payload_i64(freeze_payload(w))
}
fn bad(id:i64,e:EvidenceFailure<FAcquisitionPolicy,RuntimeStudy>) -> i64 with Epistemic, IO {
    print_int(id) print(" ")
    0-failure_code(e)
}
fn main() -> i64 with Epistemic, IO {
SIO
cat "$tmp/calls" >>"$tmp/matrix.sio"
cat >>"$tmp/matrix.sio" <<'SIO'
    let t = try_record_study(9223372036854775807,"FAcquisitionPolicy","invalid.evd",12,0)
    print_int(resolve_study(t,ok,bad)) print("\n")
    0
}
SIO
echo '9223372036854775807 -2' >>"$tmp/matrix.expected"
for arch in host arm;do
    dir=$tmp/$arch
    mkdir "$dir"
    opts=() run=()
    if [[ $arch == arm ]];then opts=(--target aarch64-linux);run=(qemu-aarch64);fi
    for name in writer reader contrast_writer contrast_reader builtin_writer builtin_reader pair local order promote matrix identity;do
        "$SOUC_BIN" build "$tmp/$name.sio" "${opts[@]}" -o "$dir/$name" >"$tmp/log" 2>&1 ||
            { echo "$arch failed to compile $name";tail -18 "$tmp/log";exit 1; }
    done
    (
        cd "$dir"
        expect() {
            local got
            got=$(timeout 15 "${run[@]}" "./$1")
            [[ $got == "$2" ]] || { echo "$arch $1 expected '$2' got '$got'";exit 1; }
        }
        for bin in builtin_writer builtin_reader;do
            timeout 20 "${run[@]}" "./$bin" >out
            diff -u ../builtin.expected out
        done
        cmp 43.evd ../maximum.reference
        (cd .. && timeout 15 "${run[@]}" "./$arch/matrix" >matrix.got &&
            diff -u matrix.expected matrix.got && [[ ! -e invalid.evd ]])
        echo "$arch matched 36 ID comparisons and a rejected publication"
        [[ $(find . -name '*.evd' | wc -l) == 54 ]]
        expect identity 'study 42 contrast -7
study 42 contrast -7
study 0 failure 1'
        : >study.dat
        expect writer 'study 0 failure 1'
        [[ ! -e contrast.evd ]]
        printf '%42s' '' >study.dat
        expect reader 'study 42 failure 1'
        expect writer 'study 42 contrast -7'
        expect writer 'study 42 failure 1'
        expect contrast_reader 'contrast -7'
        expect reader 'study 42 contrast -7'
        printf x >>study.dat
        expect reader 'study 43 failure 1'
        mv contrast.evd dynamic.evd
        expect contrast_writer '-7'
        cmp dynamic.evd contrast.evd
        expect reader 'study 43 failure 1'
        printf '%42s' '' >study.dat
        expect reader 'study 42 contrast -7'
        expect order $'10000000 path 12 5 study 10000000 contrast -7\n10000000 path study 10000000 contrast -7\nstudy -1 failure 1'
        expect promote '9999999 -7 9999999 67'
        expect pair '12 -1 42'
        expect local '12 -1 42'
        echo "$arch passed 54 maximum-ID records, static interchange, order, recovery and both worker joins"
    )
done
(cd "$tmp/host" && timeout 20 qemu-aarch64 ../arm/builtin_reader >cross && diff -u ../builtin.expected cross)
(cd "$tmp/arm" && timeout 20 ../host/builtin_reader >cross && diff -u ../builtin.expected cross)
echo 'Full-width study IDs replayed across architectures'
reject() {
    local name=$1 code=$2 body=$3 rc=0
    cat >"$tmp/$name.sio" <<SIO
use handlers::*
fn typed(w:FiniteEvidence<FCausalEffect,S42>) -> i64 with Epistemic { payload_i64(freeze_payload(w)) }
fn noid(w:FiniteEvidence<FCausalEffect,RuntimeStudy>) -> i64 with Epistemic { study_id(w) }
fn wrong(id:bool,w:FiniteEvidence<FCausalEffect,RuntimeStudy>) -> i64 with Epistemic { study_id(w) }
fn main() -> i64 with Epistemic, IO {
    $body
    0
}
SIO
    "$SOUC_BIN" build "$tmp/$name.sio" -o "$tmp/$name" >"$tmp/log" 2>&1 || rc=$?
    if [[ $rc != 1 || -e "$tmp/$name" ]] || ! grep -Fq "error[$code]" "$tmp/log";then
        echo "expected $code for $name";tail -15 "$tmp/log";exit 1
    fi
}
live='let t = try_study(42,"FCausalEffect",12,5)'
fixed='let w = finite_evidence(42,"FCausalEffect",12,5)'
reject missing E040 "$live"
reject twice E039 "$live let a = report(t) let b = report(t)"
reject static_attempt E471 'let a = resolve_study(try_evidence(42,"FCausalEffect",12,5),accepted,failed)'
reject no_id E471 "$live let a = resolve_study(t,noid,failed)"
reject wrong_id E471 "$live let a = resolve_study(t,wrong,failed)"
reject marked E466 "$fixed let a = study_id(w)"
reject invalid E468 'let a = report(try_study(true,"FCausalEffect",12,5))'
reject changed E009 'let a = report(try_study(42,"FAcquisitionPolicy",12,5))'
reject literal E468 'let id = 42 let a = try_evidence(id,"FCausalEffect",12,5)'
reject erase E001 "$live let a: EvidenceAttempt<FCausalEffect,S42> = t"
reject relabel E001 "$fixed let a: EvidencePayload<FCausalEffect,CausalContrast,i64,RuntimeStudy> = freeze_payload(w)"
reject promoted_twice E466 "$fixed let a = runtime_payload(runtime_payload(freeze_payload(w)))"
reject wrong_projection E466 "$fixed let a = seal_id(runtime_payload(freeze_payload(w)))"
reject wrong_family E466 "$fixed let a = seal_family(runtime_payload(freeze_payload(w)))"
reject scalar_cast E466 'let a = 42 as EvidenceAttempt<FCausalEffect,RuntimeStudy>'
reject illegal_id E468 'let a = replay_study(false,"FCausalEffect","file.evd")'
for name in reader writer;do
    sed -e '/use handlers/d' -e 's/with Epistemic, IO, Mut, Alloc, Div, Panic/with Epistemic/' \
        -e 's/let id = .*/let id = 42/' -e '/print_int/d' "$src/$name.sio" >"$tmp/no_io.sio"
    if "$SOUC_BIN" build "$tmp/no_io.sio" -o "$tmp/no_io" >"$tmp/log" 2>&1 ||
        [[ -e "$tmp/no_io" ]] || ! grep -Fq 'error[E035]' "$tmp/log";then
        echo "expected IO requirement for $name";tail -12 "$tmp/log";exit 1
    fi
done
echo '18 negative ownership, identity, projection, signature and effect controls passed'

# A late error leaves a complete but unconfirmed record. The handler must
# receive the requested ID even when publication fails after linking.
if [[ ${SOUNIO_TRACE_RECORDS:-0} == 1 ]];then
    (
        cd "$tmp/host"
        mkdir faults
        cd faults
        printf '%42s' '' >study.dat
        for point in fsync:1 linkat:1 fsync:2;do
            call=${point%:*}
            got=$(timeout 10 strace -o trace -e inject="$call:error=EIO:when=${point#*:}" ../writer)
            grep -q "^$call(.*EIO.*INJECTED" trace
            [[ $got == 'study 42 failure 1' ]]
            if [[ $point == fsync:2 ]];then
                cmp contrast.evd ../dynamic.evd
                [[ $(timeout 8 ../reader) == 'study 42 contrast -7' ]]
            else
                [[ ! -e contrast.evd ]]
            fi
        done
    )
    echo 'Recoverable pre-link and post-link failure retained study 42'
fi
