#!/usr/bin/env bash
# ADR-009. Independent replay for open linear studies.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/gate_assert.sh
gate_name open_study
source scripts/lib/resolve_souc.sh
sounio_require_souc
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export SOUNIO_STDLIB_PATH="$PWD/stdlib" LEAN_PATH="$tmp"
lean4() { "${LEAN_BIN:-lean}" -DwarningAsError=true "$@"; }
version=$(sed 's/.*:v//' formal/lean-toolchain)
[[ $(lean4 --version) == "Lean (version $version,"* ]]
for mod in EvidenceTransport OperationalPayload BuiltinRecord OpenStudy;do
    lean4 -o "$tmp/$mod.olean" "formal/$mod.lean" >"$tmp/$mod.log" || { cat "$tmp/$mod.log";exit 1; }
    if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/$mod.log";then exit 1;fi
done
require_nonempty_file "$tmp/OpenStudy.log" "empty Lean report for OpenStudy"
reports=$(count_matches "^'OpenStudy\." "$tmp/OpenStudy.log")
[[ $reports -eq 8 ]] || gate_fail "expected 8 OpenStudy axiom reports, got $reports"
printf 'import BuiltinRecord\nimport OpenStudy\n#eval BuiltinRecord.generate "%s" (some 9223372036854775807)\n#eval OpenStudy.rows\n' "$tmp" >"$tmp/Models.lean"
lean4 "$tmp/Models.lean" >"$tmp/rows" || { head "$tmp/rows";exit 1; }
[[ $(wc -l <"$tmp/builtin.expected") == 54 && $(wc -l <"$tmp/rows") == 10004 ]]
printf "6\n-23 44 1\n9223372036854775807 44 2\n0 44 1\n" >"$tmp/limits"
cp examples/epistemic/open_study/*.sio "$tmp/"
for arch in host arm;do
    opts=() run=()
    if [[ $arch == arm ]];then opts=(--target aarch64-linux);run=(qemu-aarch64);fi
    for p in open_cases open_study boundary;do
        "$SOUC_BIN" build "$tmp/$p.sio" "${opts[@]}" -o "$tmp/$p" >"$tmp/build.log" 2>&1 || { tail -18 "$tmp/build.log";exit 1; }
        timeout 30 "${run[@]}" "$tmp/$p" >"$tmp/out"
        expected=rows
        if [[ $p == open_cases ]];then expected=builtin.expected;fi
        if [[ $p == boundary ]];then expected=limits;fi
        diff -u "$tmp/$expected" "$tmp/out"
        echo "$arch $p matched $(wc -l <"$tmp/out") rows"
    done
done

rejected=0
reject_open() {
    local unit=$1 edit=$2 code=$3
    cp examples/epistemic/open_study/*.sio "$tmp/"
    sed -i "$edit" "$tmp/$unit.sio"
    if cmp -s "examples/epistemic/open_study/$unit.sio" "$tmp/$unit.sio" ||
        "$SOUC_BIN" build "$tmp/open_study.sio" -o "$tmp/invalid" >"$tmp/log" 2>&1 ||
        [[ -e $tmp/invalid ]] || ! grep -Fq "error[E$code]" "$tmp/log";then
        echo "Failed check $unit $edit expected $code"
        tail -12 "$tmp/log"
        exit 1
    fi
    rejected=$((rejected+1))
}
reject_open open_study 's/,abstain)/)/' 471
reject_open open_study 's/"FCondIndep",read_flag/"FAcquisitionPlan",read_count/' 471
reject_open open_study 's/"FCondIndep",read_flag/"FCondIndep",read_count/' 471
reject_open open_study 's/"FCondIndep"/"Unknown"/' 471
reject_open open_study 's/dispatch_study(t,.*/dispatch_study(t,read_flag)/' 471
reject_open open_study 's/reason:i64/reason:bool/;s/if reason != 0 { return 0-reason }/if reason { return 0 }/' 471
reject_open open_study 's/abstain(id:i64,family:i64,reason:i64)/abstain(id:i64,family:i64)/; /if reason/d' 471
reject_open open_study 's/decide(t:EvidenceChoice<RuntimeStudy>)/decide(t:EvidenceAttempt<FAcquisitionPlan,RuntimeStudy>)/' 471
reject_open open_study 's/decide(t:EvidenceChoice<RuntimeStudy>)/decide(t:EvidenceChoice<EvidenceAttempt<FAcquisitionPlan,S1>,EvidenceAttempt<FCondIndep,S2> >)/' 466
reject_open open_study '/fn decide/s/, IO//' 035
reject_open open_study '/let result = decide(t)/a\        let second = decide(t)' 039
reject_open open_study '/let result = decide(t)/s/decide(t)/0/' 040
reject_open open_study '/print_int(decide(t))/d' 040
reject_open open_study 's/t = acquire(10000000+n,n,result)/t = measure_count(44,2)/' 002
reject_open study_policy 's/try_open_study(id,rise/try_study(id,rise/' 008
reject_open study_policy 's/try_open_study(id,rise/try_open_study(true,rise/' 468
reject_open open_study 's/dispatch_study(t,.*/t as i64/' 466
reject_open open_study 's/dispatch_study(t,.*/dispatch_study(t,abstain)+dispatch_study(t,abstain)/' 039
reject_open open_study 's/dispatch_study(t,.*/study_id(t)/' 466
reject_open open_study 's/dispatch_study(t,.*/failure_code(t)/' 471
reject_open open_study 's/t,"FAcquisitionPlan"/t,rise/' 471
reject_open open_study 's/t,"FAcquisitionPlan"/t,selector: "FAcquisitionPlan"/' 471
reject_open open_study 's/dispatch_study(t,.*/resolve_study(t,observed,failed)/' 471
echo "Open studies rejected $rejected invalid programs"
