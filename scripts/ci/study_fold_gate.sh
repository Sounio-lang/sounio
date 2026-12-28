#!/usr/bin/env bash
# ADR-009. Ordered reduction of attempt batches.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/gate_assert.sh
gate_name study_fold
source scripts/lib/resolve_souc.sh
sounio_require_souc
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export SOUNIO_STDLIB_PATH="$PWD/stdlib" LEAN_PATH="$tmp"
lean4() { "${LEAN_BIN:-lean}" -DwarningAsError=true "$@"; }
version=$(sed 's/.*:v//' formal/lean-toolchain)
[[ $(lean4 --version) == "Lean (version $version,"* ]]
for mod in OpenStudy StudyFold;do
    lean4 -o "$tmp/$mod.olean" "formal/$mod.lean" >"$tmp/$mod.log" || { cat "$tmp/$mod.log";exit 1; }
    if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/$mod.log";then exit 1;fi
done
require_nonempty_file "$tmp/StudyFold.log" "empty Lean report for StudyFold"
reports=$(count_matches "^'StudyFold\." "$tmp/StudyFold.log")
[[ $reports -eq 6 ]] || gate_fail "expected 6 StudyFold axiom reports, got $reports"
for p in open_batch queue fixed_batch;do
  fn=$p; if [[ $p == open_batch ]];then fn=mixed;fi
  printf 'import StudyFold\n#eval StudyFold.%s\n' "$fn" >"$tmp/Expected.lean"
  lean4 "$tmp/Expected.lean" >"$tmp/$p.expected"
  rows=4099
  if [[ $p == open_batch ]];then rows=7;fi
  if [[ $p == fixed_batch ]];then rows=1;fi
  [[ $(wc -l <"$tmp/$p.expected") == "$rows" ]]
  for arch in host arm;do
    opts=() run=()
    if [[ $arch == arm ]];then opts=(--target aarch64-linux);run=(qemu-aarch64);fi
    "$SOUC_BIN" build examples/epistemic/open_study/$p.sio "${opts[@]}" -o "$tmp/$p-$arch" >"$tmp/$p-$arch.log" 2>&1 || { tail -18 "$tmp/$p-$arch.log";exit 1; }
    timeout 20 "${run[@]}" "$tmp/$p-$arch" >"$tmp/$p-$arch.out"
    diff -u "$tmp/$p.expected" "$tmp/$p-$arch.out" || exit 1
    wc -l "$tmp/$p-$arch.out"
  done
done
rejected=0
reject() {
    local unit=$1 edit=$2 code=$3
    cp examples/epistemic/open_study/*.sio "$tmp/"
    sed -i "$edit" "$tmp/$unit.sio"
    if cmp -s "examples/epistemic/open_study/$unit.sio" "$tmp/$unit.sio" ||
        "$SOUC_BIN" build "$tmp/$unit.sio" -o "$tmp/invalid" >"$tmp/log" 2>&1 ||
        [[ -e $tmp/invalid ]] || ! grep -Fq "error[E$code]" "$tmp/log";then
        echo "Failed check $unit $edit expected $code"
        tail -12 "$tmp/log"
        exit 1
    fi
    rejected=$((rejected+1))
}
reject open_batch 's/append_evidence(pending,acquire(44,3,0))/append_evidence(pending,measure_count(44,3))/' 471
reject open_batch 's/7,combine/7,read_count/' 471
reject open_batch 's/7,combine/true,combine/' 471
reject open_batch 's/7,combine/7,combine,combine/' 471
reject open_batch 's/7,combine/7,step: combine/' 471
reject open_batch 's/append_evidence(pending,acquire(44,3,0))/append_evidence(pending,4)/' 471
reject open_batch '/print_int(fold_evidence/d' 040
reject open_batch '/print_int(fold_evidence/p' 039
reject open_batch '/var pending/p' 040
reject open_batch 's/empty_evidence_batch::<EvidenceChoice<RuntimeStudy>>()/empty_evidence_batch::<i64>()/' 466
reject open_batch 's/empty_evidence_batch::<EvidenceChoice<RuntimeStudy>>()/empty_evidence_batch()/' 466
reject open_batch 's/empty_evidence_batch::<EvidenceChoice<RuntimeStudy>>()/empty_evidence_batch::<EvidenceChoice<RuntimeStudy>>(2)/' 471
reject open_batch 's/fold_evidence(pending,7/fold_evidence::<i64>(pending,7/' 466
reject open_batch 's/dispatch_study(t,/dispatch_study::<i64>(t,/' 466
reject queue '/^fn finish/s/, IO//' 035
reject queue 's/try_study(i,"FAcquisitionPlan",10,2,i%8,0)/try_study(i,"FCausalEffect",12,5)/' 471
reject queue 's/try_study(i,"FAcquisitionPlan",10,2,i%8,0)/try_evidence(44,"FAcquisitionPlan",10,2,i%8,0)/' 471
reject queue '/q = append_evidence(q,attempt)/p' 039
reject queue '/let empty =/a\    let copied = empty as i64' 466
reject queue '/fn finish/s/EvidenceBatch<EvidenceAttempt<FAcquisitionPlan,RuntimeStudy>>/EvidenceBatch<EvidenceChoice<RuntimeStudy>>/' 471
reject queue 's/var q = empty_evidence_batch::<EvidenceAttempt<FAcquisitionPlan,RuntimeStudy>>/var q = empty_evidence_batch::<EvidenceAttempt<FAcquisitionPlan,S44>>/;s/try_study(i,/try_evidence(44,/' 009
reject queue 's/var q = empty_evidence_batch::<EvidenceAttempt<FAcquisitionPlan,RuntimeStudy>>/var q = empty_evidence_batch::<EvidenceAttempt<FCausalEffect,RuntimeStudy>>/;s/try_study(i,"FAcquisitionPlan",10,2,i%8,0)/try_study(i,"FCausalEffect",12,5)/' 009
reject queue 's/var q = empty_evidence_batch::<EvidenceAttempt<FAcquisitionPlan,RuntimeStudy>>/var q = empty_evidence_batch::<EvidenceChoice<RuntimeStudy>>/;s/try_study(i,/try_open_study(i,/' 009
reject queue 's/let empty = empty_evidence_batch::<EvidenceAttempt<FAcquisitionPlan,RuntimeStudy>>()/let empty = 17 as EvidenceBatch<EvidenceAttempt<FAcquisitionPlan,RuntimeStudy>>/' 466
echo "Study batches rejected $rejected invalid programs"
