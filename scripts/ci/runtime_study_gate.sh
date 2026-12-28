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
for mod in EvidenceTransport OperationalPayload BuiltinRecord RuntimeStudy BoundObservations;do
    lean4 -o "$tmp/$mod.olean" "formal/$mod.lean" >"$tmp/$mod.log" || { cat "$tmp/$mod.log";exit 1; }
    if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/$mod.log";then exit 1;fi
done
require_nonempty_file "$tmp/RuntimeStudy.log" "empty Lean report for RuntimeStudy"
reports=$(count_matches "^'RuntimeStudy\." "$tmp/RuntimeStudy.log")
[[ $reports -eq 8 ]] || gate_fail "expected 8 RuntimeStudy axiom reports, got $reports"
require_nonempty_file "$tmp/BoundObservations.log" "empty Lean report for BoundObservations"
reports=$(count_matches "^'BoundObservations\." "$tmp/BoundObservations.log")
[[ $reports -eq 3 ]] || gate_fail "expected 3 BoundObservations axiom reports, got $reports"
cat >"$tmp/bound.sio" <<'SIO'
use handlers::report
fn mark(v:i64) -> i64 with IO { print_int(v) print(" ") v }
fn path() -> string with IO { print("path ") "contrast.evd" }
fn main() -> i64 with IO, Epistemic {
    let a = replay_study_inputs(mark(42),"FCausalEffect",path(),mark(12),mark(5))
    print_int(report(a)) print("\n")
    let b = replay_study_inputs(mark(42),"FCausalEffect",path(),mark(13),mark(6))
    print_int(report(b)) print("\n")
    let c = replay_study_inputs(mark(0),"FCausalEffect",path(),mark(12),mark(5))
    print_int(report(c)) print("\n")
    let d = replay_study_inputs(mark(42),"FCausalEffect","missing.evd",mark(12),mark(5))
    print_int(report(d)) print("\n")
    0
}
SIO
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
sed 's/replay_study(9223372036854775807,/discover_study(/g' "$tmp/builtin_reader.sio" >"$tmp/builtin_discover.sio"
[[ $(grep -c 'discover_study(' "$tmp/builtin_discover.sio") == 54 ]]
sed '/^fn main/,$d' "$tmp/matrix.sio" >"$tmp/policy.sio"
cat >>"$tmp/policy.sio" <<'SIO'
fn main() -> i64 with Epistemic, IO {
    let t = discover_study("FAcquisitionPolicy","policy.evd")
    print_int(resolve_study(t,ok,bad)) print("\n")
    0
}
SIO
# ADR-009. Use the full V6 writer and an independently compiled reader.
lean4 -o "$tmp/SampleWindow.olean" formal/SampleWindow.lean >"$tmp/window.audit"
require_nonempty_file "$tmp/window.audit" "empty Lean report for SampleWindow"
reports=$(count_matches "^'SampleWindow\." "$tmp/window.audit")
[[ $reports -eq 6 ]] || gate_fail "expected 6 SampleWindow axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/window.audit";then exit 1;fi
lean4 -o "$tmp/SampleConsumption.olean" formal/SampleConsumption.lean >"$tmp/consume.audit" || { cat "$tmp/consume.audit";exit 1; }
require_nonempty_file "$tmp/consume.audit" "empty Lean report for SampleConsumption"
reports=$(count_matches "^'SampleConsumption\." "$tmp/consume.audit")
[[ $reports -eq 6 ]] || gate_fail "expected 6 SampleConsumption axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/consume.audit";then exit 1;fi
lean4 -o "$tmp/AcquisitionIdentity.olean" formal/AcquisitionIdentity.lean >"$tmp/key.audit" || { cat "$tmp/key.audit";exit 1; }
require_nonempty_file "$tmp/key.audit" "empty Lean report for AcquisitionIdentity"
reports=$(count_matches "^'AcquisitionIdentity\." "$tmp/key.audit")
[[ $reports -eq 10 ]] || gate_fail "expected 10 AcquisitionIdentity axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/key.audit";then exit 1;fi
printf 'import AcquisitionIdentity\n#eval AcquisitionIdentity.rows\n' >"$tmp/keys.lean"
lean4 "$tmp/keys.lean" >"$tmp/keys"
[[ $(wc -l <"$tmp/keys") == 10 && $(cut -d' ' -f3 "$tmp/keys" | sort -u | wc -l) == 10 ]]
lean4 -o "$tmp/AcquisitionDirectory.olean" formal/AcquisitionDirectory.lean >"$tmp/dir.audit" || { cat "$tmp/dir.audit";exit 1; }
require_nonempty_file "$tmp/dir.audit" "empty Lean report for AcquisitionDirectory"
reports=$(count_matches "^'AcquisitionDirectory\." "$tmp/dir.audit")
[[ $reports -eq 6 ]] || gate_fail "expected 6 AcquisitionDirectory axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/dir.audit";then exit 1;fi
printf 'import AcquisitionDirectory\n#eval AcquisitionDirectory.rows\n' >"$tmp/dirs.lean"
lean4 "$tmp/dirs.lean" >"$tmp/dirs"
[[ $(wc -l <"$tmp/dirs") == 10 ]]
sed 's/sample.evd/other.evd/' "$tmp/consume_acquisition.sio" >"$tmp/key_alias.sio"
cat >"$tmp/key_matrix.sio" <<'SIO'
use handlers::report
fn check_pair(d:i64,s:i64,path:string) -> i64 with IO, Epistemic {
    let a = try_record_sample(42,"FCausalEffect",path,d,s,100,12,5)
    print_int(report(a)) print("\n")
    let b = consume_acquisition_at(42,"FCausalEffect",path,d,s,100,111,10,12,5)
    print_int(report(b)) print("\n")
    let c = consume_acquisition_at(42,"FCausalEffect",path,d,s,100,110,10,12,5)
    print_int(report(c)) print("\n")
    let r = consume_acquisition_at(42,"FCausalEffect",path,d,s,100,110,10,12,5)
    print_int(report(r)) print("\n")
    0
}
fn main() -> i64 with IO, Epistemic {
SIO
while read -r device seq key;do
    printf '    check_pair(%s,%s,"%s.src")\n' "$device" "$seq" "$key" >>"$tmp/key_matrix.sio"
    printf 'study 42 contrast -7\nstudy 42 failure 1\nstudy 42 contrast -7\nstudy 42 failure 1\n' >>"$tmp/key.expected"
done <"$tmp/keys"
# Study, tick and observations can all change without allocating another
# slot for the same device/sequence. Ordinary validation still succeeds.
cat >>"$tmp/key_matrix.sio" <<'SIO'
    let a = try_record_sample(43,"FCausalEffect","another.src",17,23,101,14,6)
    print_int(report(a)) print("\n")
    let b = replay_sample_at(43,"FCausalEffect","another.src",17,23,101,110,10,14,6)
    print_int(report(b)) print("\n")
    let c = consume_acquisition_at(43,"FCausalEffect","another.src",17,23,101,110,10,14,6)
    print_int(report(c)) print("\n")
    0
}
SIO
printf 'study 43 contrast -8\nstudy 43 contrast -8\nstudy 43 failure 1\n' >>"$tmp/key.expected"
printf 'import SampleWindow\n#eval SampleWindow.rows\n' >"$tmp/window.lean"
lean4 "$tmp/window.lean" >"$tmp/windows"
[[ $(wc -l <"$tmp/windows") == 160 ]]
printf 'import SampleWindow\n#eval IO.FS.writeFile "%s/sample.reference" SampleWindow.policyBytes\n' "$tmp" >"$tmp/oracle.lean"
lean4 "$tmp/oracle.lean"
cp examples/epistemic/source_models/models.sio "$tmp/"
cat >"$tmp/stamp.sio" <<'SIO'
use models::loss
fn ok(w:FiniteEvidence<loss,RuntimeStudy>) -> i64 with Epistemic {
    payload_i64(freeze_payload(w))
}
fn bad(e:EvidenceFailure<loss,RuntimeStudy>) -> i64 with Epistemic {
    0-failure_code(e)
}
fn save(path:string,tick:i64) -> i64 with IO, Epistemic {
    let a = try_record_sample(9223372036854775807,loss,path,17,23,tick,3,20)
    resolve_evidence(a,ok,bad)
}
fn main() -> i64 with IO, Epistemic {
    print_int(save("s0",0)) print("\n")
    print_int(save("s100",100)) print("\n")
    print_int(save("s9223372036854775806",9223372036854775806)) print("\n")
    print_int(save("s9223372036854775807",9223372036854775807)) print("\n")
    print_int(save("invalid",0-1)) print("\n")
    0
}
SIO
sed '/^fn save/,$d' "$tmp/stamp.sio" >"$tmp/consume_source.sio"
cat >>"$tmp/consume_source.sio" <<'SIO'
fn take_loss(now:i64) -> i64 with IO, Epistemic {
    let a = consume_sample_at(9223372036854775807,loss,"s100",17,23,100,now,10,"loss.used",3,20)
    resolve_evidence(a,ok,bad)
}
fn main() -> i64 with IO, Epistemic {
    print_int(take_loss(111)) print(" ")
    print_int(take_loss(110)) print(" ")
    print_int(take_loss(110)) print("\n")
    0
}
SIO
echo 'use handlers::report' >"$tmp/dir_matrix.sio"
sed '/^fn save/,$d' "$tmp/stamp.sio" >>"$tmp/dir_matrix.sio"
cat >>"$tmp/dir_matrix.sio" <<'SIO'
fn claim(fd:i64, tick:i64, path:string) -> i64 with IO, Epistemic {
    let a = consume_acquisition_at(9223372036854775807,loss,path,17,23,tick,tick,0,directory_fd: fd,3,20)
    resolve_evidence(a,ok,bad)
}
fn main() -> i64 with IO, Epistemic {
SIO
while read -r fd expected;do
    printf '    print_int(claim(%s,100,"s100")) print("\\n")\n' "${fd/#-/0-}" >>"$tmp/dir_matrix.sio"
    echo "$expected" >>"$tmp/dir.expected"
done <"$tmp/dirs"
# A successful publication must leave the caller's descriptor usable.
cat >>"$tmp/dir_matrix.sio" <<'SIO'
    let b = try_record_sample(42,"FCausalEffect","next.evd",17,24,100,12,5)
    print_int(report(b)) print("\n")
    let c = consume_acquisition_at(42,"FCausalEffect","next.evd",17,24,100,110,10,directory_fd: 9,12,5)
    print_int(report(c)) print("\n")
    0
}
SIO
printf 'study 42 contrast -7\nstudy 42 contrast -7\n' >>"$tmp/dir.expected"
sed 's/directory_fd: 9/directory_fd: 8/' "$tmp/consume_shared.sio" >"$tmp/shared_alias.sio"
sed 's/consume_sample_at/consume_acquisition_at/;s/"loss.used",//' "$tmp/consume_source.sio" >"$tmp/keyed_source.sio"
sed '/^fn save/,$d' "$tmp/stamp.sio" >"$tmp/window_matrix.sio"
cat >>"$tmp/window_matrix.sio" <<'SIO'
fn read_timed_loss(path:string,tick:i64,now:i64,age:i64) -> i64 with IO, Epistemic {
    let a = replay_sample_at(9223372036854775807,loss,path,17,23,tick,now,age,3,20)
    resolve_evidence(a,ok,bad)
}
fn main() -> i64 with IO, Epistemic {
SIO
while read -r tick now age expected;do
    printf '    print_int(read_timed_loss("s%s",%s,%s,%s)) print("\\n")\n' "$tick" "$tick" "${now/-1/0-1}" "${age/-1/0-1}" >>"$tmp/window_matrix.sio"
    echo "$expected" >>"$tmp/window.expected"
done <"$tmp/windows"
printf '    0\n}\n' >>"$tmp/window_matrix.sio"
cat >"$tmp/stamp_checks.sio" <<'SIO'
use handlers::report
fn mark(x:i64) -> i64 with IO { print_int(x) print(" ") x }
fn path() -> string with IO { print("path ") "sample.evd" }
fn check(id:i64,d:i64,s:i64,t:i64,x:i64,y:i64) -> i64 with Epistemic, IO {
    let a = replay_sample_at(id,"FCausalEffect","sample.evd",d,s,t,110,20,x,y)
    report(a)
}
fn main() -> i64 with Epistemic, IO {
    let a = replay_sample_at(mark(42),"FCausalEffect",path(),mark(17),mark(23),mark(100),mark(110),mark(10),mark(12),mark(5))
    print_int(report(a)) print("\n")
    print_int(check(42,18,23,100,12,5)) print("\n")
    print_int(check(42,17,24,100,12,5)) print("\n")
    print_int(check(42,17,23,101,12,5)) print("\n")
    print_int(check(42,17,23,100,13,6)) print("\n")
    print_int(check(43,17,23,100,12,5)) print("\n")
    let old = replay_study(42,"FCausalEffect","sample.evd")
    print_int(report(old)) print("\n")
    let b = try_record_sample(42,"FCausalEffect","bad_device",0,23,100,12,5)
    print_int(report(b)) print("\n")
    let c = try_record_sample(42,"FCausalEffect","bad_seq",17,0,100,12,5)
    print_int(report(c)) print("\n")
    0
}
SIO
for arch in host arm;do
    dir=$tmp/$arch
    mkdir "$dir"
    opts=() run=()
    if [[ $arch == arm ]];then opts=(--target aarch64-linux);run=(qemu-aarch64);fi
    for name in consume_shared shared_alias dir_matrix keyed_source consume_acquisition key_alias key_matrix keyed_reader consume_source consume consume_reader sample_writer sample_reader stale_reader window stamp stamp_checks window_matrix pinned mismatch acquire verify bound writer reader contrast_writer contrast_reader builtin_writer builtin_reader pair local order promote matrix builtin_discover discover policy;do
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
        for bin in builtin_writer builtin_reader builtin_discover pinned sample_writer sample_reader;do
            timeout 20 "${run[@]}" "./$bin" >out
            diff -u ../builtin.expected out
        done
        # Every generated model here uses the same acquisition (17,23).
        timeout 30 "${run[@]}" ./keyed_reader >keyed
        head -1 ../builtin.expected >one.expected
        for i in {2..54};do echo -1 >>one.expected;done
        diff -u one.expected keyed
        [[ $(find . -name 'acq-*.used' | wc -l) == 1 ]]
        mkdir keys
        (
            cd keys
            timeout 30 "${run[@]}" ../key_matrix >got
            diff -u ../../key.expected got
            while read -r device seq key;do cmp "$key.src" "$key";done <../../keys
        )
        timeout 30 "${run[@]}" ./consume_reader >out
        diff -u ../builtin.expected out
        for file in *.sample;do cmp "$file" "${file%.sample}.used";done
        timeout 30 "${run[@]}" ./consume_reader >out
        [[ $(wc -l <out) == 54 && $(grep -cx -- '-1' out) == 54 ]]
        cmp 43.sample ../sample.reference
        timeout 20 "${run[@]}" ./stale_reader >out
        [[ $(wc -l <out) == 54 && $(grep -cx -- '-1' out) == 54 ]]
        echo "$arch delivered 54 V6 records at the deadline and refused all one tick later"
        timeout 20 "${run[@]}" ./mismatch >out
        [[ $(wc -l <out) == 54 && $(grep -cx -- '-1' out) == 54 ]]
        echo "$arch validated 54 pinned records and refused 54 first-word substitutions"
        cmp 43.evd ../maximum.reference
        (cd .. && timeout 15 "${run[@]}" "./$arch/matrix" >matrix.got &&
            diff -u matrix.expected matrix.got && [[ ! -e invalid.evd ]])
        echo "$arch matched 36 ID comparisons and a rejected publication"
        [[ $(find . -name '*.evd' | wc -l) == 54 ]]
        expect discover 'study 0 failure 1'
        # A different family, zero ID, too-large ID, mismatched ceiling,
        # changed program, bad claim and false premise all withhold the ID.
        cp 43.evd contrast.evd
        expect discover 'study 0 failure 1'
        rm contrast.evd
        for file in ../id*.evd;do
            cp "$file" policy.evd
            id=${file#../id}
            expect policy "${id%.evd} 4"
        done
        corrupt() {
            local offset=$1 digits=$2
            cp ../maximum.reference policy.evd
            printf '%019s' "$digits" | tr ' ' 0 | dd of=policy.evd bs=1 seek=$((19*offset)) conv=notrunc status=none
            expect policy "0 -$3"
        }
        words=$(( $(wc -c <../maximum.reference) / 19 ))
        corrupt 2 0 1
        corrupt 2 9223372036854775808 1
        # The final four words are inputs, sign and magnitude. Each earlier
        # word except study must agree with the locally compiled contract.
        ref=$(cat ../maximum.reference)
        for ((idx=0; idx<words-4; idx++));do
            if ((idx == 2));then continue;fi
            digit=0
            if [[ ${ref:idx*19:19} == 0000000000000000000 ]];then digit=1;fi
            corrupt "$idx" "$digit" 1
        done
        corrupt $((words-2)) 1 1
        corrupt $((words-1)) 5 1
        corrupt $((words-3)) 0 2
        rm policy.evd
        echo "$arch discovered 54 records and six IDs, withheld identity on $((words+2)) failures"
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
        expect discover 'study 42 contrast -7'
        mv contrast.evd dynamic.evd
        expect contrast_writer '-7'
        cmp dynamic.evd contrast.evd
        expect reader 'study 43 failure 1'
        printf '%42s' '' >study.dat
        expect reader 'study 42 contrast -7'
        expect order $'10000000 path 12 5 study 10000000 contrast -7\n10000000 path study 10000000 contrast -7\nstudy -1 failure 1'
        expect bound $'42 path 12 5 study 42 contrast -7\n42 path 13 6 study 42 failure 1\n0 path 12 5 study 0 failure 1\n42 12 5 study 42 failure 1'
        # Same model and same result. Require the actual instrument,
        # acquisition and raw counts, even when the rate remains 150.
        printf 00420017002300030020 >observed.dat
        expect acquire 150
        expect verify -1
        for frame in 00430017002300030020 00420018002300030020 00420017002400030020 \
                     00420017002300060040 00420017002300030021 00420017002300040020 \
                     0042001700230003002 004200170023000300200 00420017002x00030020;do
            printf %s "$frame" >expected.dat
            expect verify -1
        done
        cp observed.dat expected.dat
        printf '\0x' >>expected.dat
        expect verify -1
        cp observed.dat expected.dat
        expect verify 150
        cp reading.evd original
        printf 00420017002300060040 >observed.dat
        mv reading.evd first.evd
        expect acquire 150
        expect verify -1
        mv first.evd reading.evd
        expect verify 150
        cmp original reading.evd
        echo "$arch bound instrument, sample and counts across equal-result records"
        expect promote '9999999 -7 9999999 67'
        expect stamp $'150\n150\n150\n150\n-1'
        [[ ! -e invalid ]]
        expect consume_source '-1 150 -1'
        cmp s100 loss.used
        # Run invalid descriptors before the valid one. Neither a prior
        # receipt nor a local fallback may mask narrowing to fd 9.
        (
            mkdir dir_test
            cd dir_test
            mkdir registry
            cp ../s100 .
            timeout 20 "${run[@]}" ../dir_matrix </dev/null 8<s100 9<registry 10<&- >dir.got
            diff -u ../../dir.expected dir.got
            cmp s100 registry/acq-0000000000000000017-0000000000000000023.used
            cmp next.evd registry/acq-0000000000000000017-0000000000000000024.used
            [[ $(find . -maxdepth 1 -name 'acq-*.used' | wc -l) == 0 ]]
        )
        # The built-in reader already claimed (17,23). A source-defined
        # contract cannot claim that acquisition again in the same directory.
        expect keyed_source '-1 -1 -1'
        mkdir source_keys
        cp s100 source_keys/
        (
            cd source_keys
            expect ../keyed_source '-1 150 -1'
            cmp s100 acq-0000000000000000017-0000000000000000023.used
        )
        timeout 30 "${run[@]}" ./window_matrix >window.got
        diff -u ../window.expected window.got
        expect window $'study 42 contrast -7\nstudy 42 contrast -7\nstudy 42 failure 1\nstudy 42 failure 1'
        expected_stamp=$'17 23 100 110 10 12 5 study 42 contrast -7'
        expected_stamp="42 path $expected_stamp"
        for id in 42 42 42 42 43 42 42 42;do
            expected_stamp+=$'\n'"study $id failure 1"
        done
        expect stamp_checks "$expected_stamp"
        [[ ! -e bad_device && ! -e bad_seq ]]
        [[ $(dd if=sample.evd bs=19 skip=1 count=1 status=none) == 0000000000000000006 ]]
        cp sample.evd pristine
        for version in 4 5;do
            printf '%019d' "$version" | dd of=sample.evd bs=19 seek=1 conv=notrunc status=none
            expect stamp_checks "${expected_stamp/contrast -7/failure 1}"
        done
        mv pristine sample.evd
        mkdir keyrace
        cp sample.evd keyrace/sample.evd
        cp sample.evd keyrace/other.evd
        mkdir race
        cp sample.evd race/
        # A false claim must leave the receipt available for a corrected retry.
        cp sample.evd pristine
        printf '8' | dd of=sample.evd bs=1 seek=$(($(wc -c <sample.evd)-1)) conv=notrunc status=none
        expect consume 'study 42 failure 1'
        mkdir invalid_key
        cp sample.evd invalid_key/
        (
            cd invalid_key
            expect ../consume_acquisition 'study 42 failure 1'
            [[ ! -e acq-0000000000000000017-0000000000000000023.used ]]
        )
        [[ ! -e 17-23.used ]]
        mv pristine sample.evd
        expect consume 'study 42 contrast -7'
        cmp sample.evd 17-23.used
        expect consume 'study 42 failure 1'
        rm sample.evd
        echo "$arch verified 160 temporal cases, identity, order, version and invalid publication"
        expect pair '12 -1 42'
        expect local '12 -1 42'
        echo "$arch passed 54 maximum-ID records, static interchange, order, recovery and both worker joins"
    )
done
(cd "$tmp/host" && timeout 20 qemu-aarch64 ../arm/builtin_reader >cross && diff -u ../builtin.expected cross)
(cd "$tmp/arm" && timeout 20 ../host/builtin_reader >cross && diff -u ../builtin.expected cross)
(cd "$tmp/host" && timeout 20 qemu-aarch64 ../arm/builtin_discover >cross && diff -u ../builtin.expected cross)
(cd "$tmp/arm" && timeout 20 ../host/builtin_discover >cross && diff -u ../builtin.expected cross)
for tick in 0 100 9223372036854775806 9223372036854775807;do
    cmp "$tmp/host/s$tick" "$tmp/arm/s$tick"
done
(cd "$tmp/host" && timeout 30 qemu-aarch64 ../arm/window_matrix >cross && diff -u ../window.expected cross)
(cd "$tmp/arm" && timeout 30 ../host/window_matrix >cross && diff -u ../window.expected cross)
cmp "$tmp/host/reading.evd" "$tmp/arm/reading.evd"
[[ $(cd "$tmp/arm" && timeout 10 ../host/verify) == 150 ]]
[[ $(cd "$tmp/host" && timeout 10 qemu-aarch64 ../arm/verify) == 150 ]]
# Every process competes for the same leaf, including across Linux ABIs.
race_receipt() (
    cd "$1"
    pids=()
    for i in {1..8};do
        timeout 20 "../../host/$2" >"x$i" & pids+=($!)
        timeout 20 qemu-aarch64 "../../arm/$3" >"a$i" & pids+=($!)
    done
    for pid in "${pids[@]}";do wait "$pid";done
    cat x[1-8] a[1-8] >all
    [[ $(wc -l <all) == 16 && $(grep -cx 'study 42 contrast -7' all) == 1 ]]
    [[ $(grep -cx 'study 42 failure 1' all) == 15 ]]
    cmp sample.evd "$4"
)
for arch in host arm;do
    race_receipt "$tmp/$arch/race" consume consume 17-23.used
    # Different paths and binaries, same device and sequence.
    race_receipt "$tmp/$arch/keyrace" consume_acquisition key_alias acq-0000000000000000017-0000000000000000023.used
done
# Same open directory, two descriptor numbers, different working directories.
# Replacing the old pathname must not redirect either consumer.
(
    cd "$tmp"
    mkdir left right ledger
    cp host/race/sample.evd left/
    cp arm/race/sample.evd right/
    exec 9<ledger 8<&9
    mv ledger original
    mkdir ledger
    key=acq-0000000000000000017-0000000000000000023.used
    pids=()
    for i in {1..8};do
        (cd left && timeout 20 ../host/consume_shared) >"left/x$i" & pids+=($!)
        (cd right && timeout 20 qemu-aarch64 ../arm/shared_alias) >"right/a$i" & pids+=($!)
    done
    for pid in "${pids[@]}";do wait "$pid";done
    cat left/x? right/a? >results
    [[ $(wc -l <results) == 16 && $(grep -cx 'study 42 contrast -7' results) == 1 ]]
    [[ $(grep -cx 'study 42 failure 1' results) == 15 ]]
    cmp left/sample.evd "original/$key"
    [[ ! -e ledger/$key && ! -e left/$key && ! -e right/$key ]]
    [[ $(cd right && timeout 20 qemu-aarch64 ../arm/consume_shared 9<../ledger) == 'study 42 contrast -7' ]]
    [[ $(cd left && timeout 20 ../host/shared_alias 8<../ledger) == 'study 42 failure 1' ]]
    cmp right/sample.evd "ledger/$key"
    [[ $(cd left && timeout 20 ../host/consume_shared 9<&-) == 'study 42 failure 1' ]]
    [[ ! -e left/$key ]]
)
echo 'Directory identity passed 10 Lean cases per ABI and 16 cross-directory consumers'
echo 'Verified 10 Lean acquisition names per ABI, 54 competing records and two alias races'
echo 'Exclusive consumption passed on 54 records per ABI and two mixed 16-process races'
echo 'Full-width study IDs replayed and discovered across architectures'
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
reject discover_id E468 'let a = report(discover_study(42,"FCausalEffect","file.evd"))'
reject discover_path E468 'let a = report(discover_study("FCausalEffect",42))'
reject discover_missing E040 'let t = discover_study("FCausalEffect","file.evd")'
reject discover_family E009 'let a = report(discover_study("FAcquisitionPolicy","file.evd"))'
reject dir_type E468 'let t = report(consume_acquisition_at(42,"FCausalEffect","x",1,2,3,4,5,directory_fd: true,12,5))'
reject dir_duplicate E468 'let t = report(consume_acquisition_at(42,"FCausalEffect","x",1,2,3,4,5,directory_fd: 8,directory_fd: 9,12,5))'
reject dir_replay E468 'let t = report(replay_sample_at(42,"FCausalEffect","x",1,2,3,4,5,directory_fd: 9,12,5))'
reject dir_late E468 'let t = report(consume_acquisition_at(42,"FCausalEffect","x",1,2,3,4,5,12,5,directory_fd: 9))'
reject dir_unlabelled E468 'let t = report(consume_acquisition_at(42,"FCausalEffect","x",1,2,3,4,5,9,12,5))'
reject key_path E468 'let t = report(consume_acquisition_at(42,"FCausalEffect","x",1,2,3,4,5,"y",12,5))'
reject key_drop E040 'let t = consume_acquisition_at(42,"FCausalEffect","x",1,2,3,4,5,12,5)'
reject key_twice E039 'let t = consume_acquisition_at(42,"FCausalEffect","x",1,2,3,4,5,12,5) let x = report(t) let y = report(t)'
reject consume_path E468 'let t = report(consume_sample_at(42,"FCausalEffect","x",1,2,3,4,5,0,12,5))'
reject consume_missing E468 'let t = report(consume_sample_at(42,"FCausalEffect","x",1,2,3,4,5,12,5))'
reject consume_drop E040 'let t = consume_sample_at(42,"FCausalEffect","x",1,2,3,4,5,"y",12,5)'
reject consume_twice E039 'let t = consume_sample_at(42,"FCausalEffect","x",1,2,3,4,5,"y",12,5) let x = report(t) let y = report(t)'
reject stamp_arity E468 'let t = report(try_record_sample(42,"FCausalEffect","x",1,2,3,12))'
reject stamp_device E468 'let t = report(try_record_sample(42,"FCausalEffect","x",true,2,3,12,5))'
reject stamp_age E468 'let t = report(replay_sample_at(42,"FCausalEffect","x",1,2,3,4,true,12,5))'
reject stamp_short E468 'let t = report(replay_sample_at(42,"FCausalEffect","x",1,2,3,4,5,12))'
reject stamp_drop E040 'let t = replay_sample_at(42,"FCausalEffect","x",1,2,3,4,5,12,5)'
reject stamp_twice E039 'let t = replay_sample_at(42,"FCausalEffect","x",1,2,3,4,5,12,5) let x = report(t) let y = report(t)'
reject bound_missing E468 'let a = report(replay_study_inputs(42,"FCausalEffect","x",12))'
reject bound_extra E468 'let a = report(replay_study_inputs(42,"FCausalEffect","x",12,5,0))'
reject bound_type E468 'let a = report(replay_study_inputs(42,"FCausalEffect","x",12,true))'
reject bound_path E468 'let a = report(replay_study_inputs(42,"FCausalEffect",1,12,5))'
reject bound_drop E040 'let a = replay_study_inputs(42,"FCausalEffect","x",12,5)'
reject bound_twice E039 'let a = replay_study_inputs(42,"FCausalEffect","x",12,5) let x = report(a) let y = report(a)'
sed 's/replay_study(id,"FCausalEffect","contrast.evd")/replay_study_inputs(id,"FCausalEffect","contrast.evd",12,5)/' "$src/reader.sio" >"$tmp/bound_reader.sio"
for name in reader writer discover bound_reader consume consume_acquisition consume_shared;do
    sed -e '/use handlers/d' -E -e 's/with (Epistemic, IO|IO, Epistemic).*\{/with Epistemic {/' \
        -e 's/let id = .*/let id = 42/' -e '/print_int/d' "$tmp/$name.sio" >"$tmp/no_io.sio"
    if "$SOUC_BIN" build "$tmp/no_io.sio" -o "$tmp/no_io" >"$tmp/log" 2>&1 ||
        [[ -e "$tmp/no_io" ]] || ! grep -Fq 'error[E035]' "$tmp/log";then
        echo "expected IO requirement for $name";tail -12 "$tmp/log";exit 1
    fi
done
cat >"$tmp/no_epistemic.sio" <<'SIO'
fn take() -> EvidenceAttempt<FCausalEffect,RuntimeStudy> with IO {
    consume_acquisition_at(42,"FCausalEffect","sample.evd",17,23,100,110,10,12,5)
}
fn main() -> i64 { 0 }
SIO
if "$SOUC_BIN" build "$tmp/no_epistemic.sio" -o "$tmp/no_epistemic" >"$tmp/log" 2>&1 ||
    [[ -e "$tmp/no_epistemic" ]] || ! grep -Fq 'error[E465]' "$tmp/log";then
    echo "expected Epistemic requirement for consume_acquisition_at";tail -12 "$tmp/log";exit 1
fi
sed 's/with IO/with IO, Epistemic/' "$tmp/no_epistemic.sio" >"$tmp/with_epistemic.sio"
"$SOUC_BIN" build "$tmp/with_epistemic.sio" -o "$tmp/with_epistemic" >"$tmp/log" 2>&1
echo '52 negative ownership, identity, projection, signature and effect controls passed'

# A late error leaves a complete but unconfirmed record. The handler must
# receive the requested ID even when publication fails after linking.
if [[ ${SOUNIO_TRACE_RECORDS:-0} == 1 ]];then
    (
        cd "$tmp/host"
        mkdir faults
        cd faults
        printf '%42s' '' >study.dat
        for program in consume consume_acquisition;do
            receipt=17-23.used
            if [[ $program == consume_acquisition ]];then receipt=acq-0000000000000000017-0000000000000000023.used;fi
            for point in fsync:1 linkat:1 fsync:2;do
                (
                    mkdir "$program-$point"
                    cd "$program-$point"
                    cp ../../race/sample.evd .
                    call=${point%:*}
                    got=$(timeout 10 strace -o trace -e inject="$call:error=EIO:when=${point#*:}" "../../$program")
                    grep -q "^$call(.*EIO.*INJECTED" trace
                    [[ $got == 'study 42 failure 1' ]]
                    if [[ $point == fsync:2 ]];then
                        cmp sample.evd "$receipt"
                        [[ $(timeout 8 "../../$program") == 'study 42 failure 1' ]]
                    else
                        [[ ! -e "$receipt" ]]
                        [[ $(timeout 8 "../../$program") == 'study 42 contrast -7' ]]
                    fi
                )
            done
        done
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
