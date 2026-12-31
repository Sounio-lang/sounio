#!/usr/bin/env bash
# ADR-009. Compare composed source models with independent checked evaluations.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/gate_assert.sh
gate_name model_composition
source scripts/lib/resolve_souc.sh
sounio_require_souc
export SOUNIO_STDLIB_PATH=$PWD/stdlib
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export LEAN_PATH=$tmp
lean4() { "${LEAN_BIN:-lean}" -DwarningAsError=true "$@"; }
version=$(sed 's/.*:v//' formal/lean-toolchain)
[[ $(lean4 --version) == "Lean (version $version,"* ]]
lean4 -o "$tmp/SourceModels.olean" formal/SourceModels.lean | tee "$tmp/audit"
require_nonempty_file "$tmp/audit" "empty Lean report for SourceModels"
reports=$(count_matches "^'SourceModels\." "$tmp/audit")
[[ $reports -eq 9 ]] || gate_fail "expected 9 SourceModels axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/audit"; then exit 1; fi
src=examples/epistemic/source_models
cp "$src/models.sio" "$tmp/"
target=()
runner=()
if [[ ${1:-} == --arm64 ]]; then
    target=(--target aarch64-linux)
    runner=(qemu-aarch64)
fi
build() {
    rm -f "$tmp/$1"
    "$SOUC_BIN" build "$tmp/$1.sio" "${target[@]}" -o "$tmp/$1" >"$tmp/log" 2>&1
}

cat >"$tmp/producer.sio" <<'SIO'
use producer::loss
fn main() -> i64 with IO, Epistemic, Panic {
    let w = record_evidence(42,loss,"loss.evd",3,20)
    print_int(payload_i64(freeze_payload(w))) print("\n")
    0
}
SIO
cat >"$tmp/consumer.sio" <<'SIO'
use consumer::loss
fn accept(w:FiniteEvidence<loss,S42>) -> i64 with Epistemic { payload_i64(freeze_payload(w)) }
fn reject(e:EvidenceFailure<loss,S42>) -> i64 with Epistemic { 0-failure_code(e) }
fn main() -> i64 with IO, Epistemic {
    let t = replay_evidence(42,loss,"loss.evd")
    print_int(resolve_evidence(t,accept,reject)) print("\n")
    0
}
SIO
lean4 formal/Arm64LabelFixups.lean | tee "$tmp/labels.audit"
require_nonempty_file "$tmp/labels.audit" "empty Lean report for Arm64LabelFixups"
reports=$(count_matches "^'Arm64LabelFixups\." "$tmp/labels.audit")
[[ $reports -eq 16 ]] || gate_fail "expected 16 Arm64LabelFixups axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/labels.audit";then exit 1;fi
lean4 -o "$tmp/ModelComposition.olean" formal/ModelComposition.lean | tee "$tmp/composition.audit"
require_nonempty_file "$tmp/composition.audit" "empty Lean report for ModelComposition"
reports=$(count_matches "^'ModelComposition\." "$tmp/composition.audit")
[[ $reports -eq 16 ]] || gate_fail "expected 16 ModelComposition axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool|warning:' "$tmp/composition.audit";then exit 1;fi
printf 'import ModelComposition\n#eval ModelComposition.generate\n' >"$tmp/ComposedGrid.lean"
(cd "$tmp" && lean4 ComposedGrid.lean)
cp "$src"/{rules,composed,diamond,split}.sio "$tmp/"
# A pair of 24-level diamonds with reversed inputs and two zero-argument
# calls on opposite branches. Neither branch nor parameter order may alias.
build diamond || { tail -12 "$tmp/log";exit 1; }
timeout 8 "${runner[@]}" "$tmp/diamond" | cmp "$tmp/diamond.expected" -
# The split recurrence has quadratically many distinct subproblems.
# Growing the table must preserve reversed arguments and gate identity.
build split || { tail -12 "$tmp/log";exit 1; }
timeout 20 "${runner[@]}" "$tmp/split" | cmp "$tmp/split.expected" -
# At 44 levels a conditional branch must reach beyond the signed
# imm19 range. Keep the full input grid to exercise both directions.
if [[ ${1:-} == --arm64 ]];then
    {
        sed '/^fn unit_score/,$d' "$tmp/split.sio"
        for ((i=25;i<=44;i++));do
            echo "fn layer$i(x:i64,y:i64) -> i64 { layer$((i-1))(x+1,y) + layer$((i-1))(x,y+1) }"
        done
        sed -n '/^fn unit_score/,$p' "$tmp/split.sio" | sed 's/layer24(/layer44(/g'
    } >"$tmp/long_split.sio"
    build long_split || { tail -12 "$tmp/log";exit 1; }
    # Require an actual B.cond +8 followed by B whose destination,
    # measured from the first word, is outside signed imm19 reach.
    read -r start size < <(LC_ALL=C readelf -lW "$tmp/long_split" |
        awk '$1=="LOAD" && $7=="R" && $8=="E" {print $2, $5}')
    (( start == 65536 && size > 1048576 && size % 4 == 0 ))
    od -j "$((start))" -N "$((size))" -An -v -tu4 --endian=little "$tmp/long_split" | awk '
        {
            for (i=1; i<=NF; i++) {
                if (skip && int($i/67108864)==5) {
                    delta=$i%67108864
                    if (delta>=33554432) delta-=67108864
                    if (delta+1>=262144 || delta+1 < -262144) wide++
                }
                skip=($i>=1409286208 && $i<1409286222)
            }
        }
        END { print "Long AArch64 conditional pairs:", wide+0; if (!wide) exit 1 }
    '
    timeout 30 "${runner[@]}" "$tmp/long_split" | cmp "$tmp/long_split.expected" -
    # Reuse the same large function and put new floating-point values
    # above the former 16,384-slot AArch64 ceiling. Include a second,
    # small integer-only function so stale float metadata is observable.
    sed '/^fn main()/,$d;s/    resolve_evidence(a,good,bad)/    let n = resolve_evidence(a,good,bad)/' "$tmp/long_split.sio" | sed '$d' >"$tmp/high_float.sio"
    cat >>"$tmp/high_float.sio" <<'SIO'
    let z = (x as f64) * 1.5 + (y as f64)
    if z == 12.5 { return n }
    0-99
}
fn integer_after(x:i64,y:i64) -> i64 { x*y+x }
fn main() -> i64 with IO, Epistemic {
    print_int(assess(5,5)) print(" ")
    print_int(assess(6,6)) print(" ")
    print_int(integer_after(5,5)) print("\n")
    0
}
SIO
    build high_float || { tail -12 "$tmp/log";exit 1; }
    timeout 10 "${runner[@]}" "$tmp/high_float" >"$tmp/high_float.actual"
    printf '9 -99 30\n' | cmp - "$tmp/high_float.actual"
    echo 'High-register f64 calculation and subsequent integer function passed'
fi
# Literals 1 and 2147483648 share a hash at every table size.
# Addition and subtraction of identical slots also share a hash.
sed 's/b - c + a/b - c + a + ((x + 2147483648) - (x + 1)) + ((x + y) - (x - y))/; /^fn main/,$d' "$tmp/split.sio" >"$tmp/collide.sio"
cat >>"$tmp/collide.sio" <<'SIO'
fn main() -> i64 with IO, Epistemic {
    print_int(assess(5,5)) print(" ") print_int(assess(9,5)) print("\n")
    0
}
SIO
build collide || { tail -12 "$tmp/log";exit 1; }
[[ $(timeout 8 "${runner[@]}" "$tmp/collide") == '2147483666 2281701394' ]]
# Every path encodes a distinct binary prefix. Sharing cannot make
# the full expansion fit and the compiler must fail without an ELF.
sed -E 's/\(x\+1,y\) \+ layer([0-9]+)\(x,y\+1\)/(x*2,y) + layer\1(x*2+1,y)/' "$tmp/split.sio" >"$tmp/exponential.sio"
if build exponential; then echo 'unexpected exponential expansion';exit 1;fi
grep -Fq 'error[E468]' "$tmp/log"
[[ ! -e "$tmp/exponential" ]]
echo 'Indexed split models matched 1024 Lean scores, three boundaries and two collisions'
# Exercise compact record production and independent reconstruction.
sed '/^fn good/,$d;s/^fn total/pub fn total/' "$tmp/diamond.sio" >"$tmp/layers.sio"
sed 's/producer::loss/layers::total/;s/loss.evd/layers.evd/;s/42,loss/42,total/;s/,3,20)/,9,5)/' "$tmp/producer.sio" >"$tmp/write_layers.sio"
sed 's/consumer::loss/layers::total/;s/<loss,/<total,/g;s/loss.evd/layers.evd/;s/42,loss/42,total/' "$tmp/consumer.sio" >"$tmp/read_layers.sio"
for name in write_layers read_layers;do
    build "$name" || { tail -12 "$tmp/log";exit 1; }
done
(
    cd "$tmp"
    [[ $(timeout 8 "${runner[@]}" ./write_layers) == 134217737 ]]
    [[ $(timeout 8 "${runner[@]}" ./read_layers) == 134217737 ]]
)
echo 'Shared 24-layer models matched Lean, distinct expansion rejected'
# Same computed arguments, not the same source slots. At the largest
# input even equal operands must still overflow on the first increment.
sed -E '/^fn layer[1-9]/s/\(x,y\)/(x+1,y+1)/g; s/9223372036854775807,0/9223372036854775807,9223372036854775807/' "$tmp/diamond.sio" >"$tmp/computed.sio"
# One input reaches the upper bound exactly. The next fails only
# in the innermost increment, long after the shared prefix.
sed -i '/^    print_int(assess(0,0))/i\    print_int(assess(9223372036854775783,9223372036854775783)) print(" ") print_int(assess(9223372036854775784,9223372036854775784)) print("\\n")' "$tmp/computed.sio"
build computed || { tail -12 "$tmp/log";exit 1; }
timeout 8 "${runner[@]}" "$tmp/computed" | cmp "$tmp/computed.expected" -
# Change both increments by the same amount. Scores still agree at
# (9,5), but the instruction graph and overflow frontier have changed.
sed '/^fn good/,$d;s/^fn total/pub fn total/' "$tmp/computed.sio" >"$tmp/shifts.sio"
sed 's/+1/+2/g' "$tmp/shifts.sio" >"$tmp/changed.sio"
for role in write read;do
    sed 's/layers::/shifts::/;s/layers.evd/shifts.evd/' "$tmp/${role}_layers.sio" >"$tmp/${role}_shifts.sio"
done
sed 's/shifts::/changed::/' "$tmp/read_shifts.sio" >"$tmp/reject_shifts.sio"
for name in write_shifts read_shifts reject_shifts;do
    build "$name" || { tail -12 "$tmp/log";exit 1; }
done
(
    cd "$tmp"
    [[ $(timeout 8 "${runner[@]}" ./write_shifts) == 134217737 ]]
    [[ $(timeout 8 "${runner[@]}" ./read_shifts) == 134217737 ]]
    [[ $(timeout 8 "${runner[@]}" ./reject_shifts) == -1 ]]
)
echo 'Computed arguments matched Lean, preserved overflow and rejected changed shifts'
build composed || { tail -12 "$tmp/log";exit 1; }
timeout 15 "${runner[@]}" "$tmp/composed" | cmp "$tmp/composed.expected" -
# A change to the helper invalidates replay even if this particular
# record would use the other arm and produce the same numeric result.
sed 's/producer::loss/rules::adapt/;s/42,loss/42,adapt/;s/,3,20)/,9,3)/' "$tmp/producer.sio" >"$tmp/write_model.sio"
sed 's/consumer::loss/rules::adapt/;s/<loss,/<adapt,/g;s/42,loss/42,adapt/' "$tmp/consumer.sio" >"$tmp/read_model.sio"
sed 's/{ x + y }/{ x + y + 1 }/' "$tmp/rules.sio" >"$tmp/changed_rules.sio"
sed 's/rules::adapt/changed_rules::adapt/' "$tmp/read_model.sio" >"$tmp/reject_model.sio"
for name in write_model read_model reject_model;do
    build "$name" || { tail -12 "$tmp/log";exit 1; }
done
(
    cd "$tmp"
    [[ $(timeout 8 "${runner[@]}" ./write_model) == 3 ]]
    [[ $(timeout 8 "${runner[@]}" ./read_model) == 3 ]]
    [[ $(timeout 8 "${runner[@]}" ./reject_model) == -1 ]]
)
# Both zero divisors and overflowing expressions occur on inactive paths.
# Negative helper returns can be recovered, but eager unused arguments
# are checked before entering even a constant helper.
cat >"$tmp/eager.sio" <<'SIO'
fn discard(x:i64) -> i64 { 19 }
fn sample(x:i64,y:i64) -> i64 {
    if y == 0 { discard(x) } else {
        if x == 0 { discard(y/x) } else { discard(x*y) }
    }
}
fn read_value(w:FiniteEvidence<sample,S42>) -> i64 with Epistemic { payload_i64(freeze_payload(w)) }
fn failed(e:EvidenceFailure<sample,S42>) -> i64 with Epistemic { 0-failure_code(e) }
fn attempt(x:i64,y:i64) -> i64 with Epistemic {
    let a = try_evidence(42,sample,x,y,ceiling: 9223372036854775807)
    resolve_evidence(a,read_value,failed)
}
fn main() -> i64 with IO, Epistemic {
    print_int(attempt(0,0)) print(" ") print_int(attempt(0,1)) print(" ")
    print_int(attempt(9223372036854775807,2)) print(" ")
    print_int(attempt(9223372036854775807,0)) print("\n")
    0
}
SIO
build eager || { tail -12 "$tmp/log";exit 1; }
[[ $(timeout 8 "${runner[@]}" "$tmp/eager") == '19 -2 -1 19' ]]
echo 'Composed source models matched 1024 Lean pairs, four boundary inputs, four eager arguments and separate replay'
# Both shapes were unsupported before composition. Retain them as positive
# regressions, including an ordinary helper returning the rejection value.
cat >"$tmp/alternatives.sio" <<'SIO'
use models::batches
fn choose(a:i64,b:i64) -> i64 { if a > b { a } else { 0 } }
fn call_batches(a:i64,b:i64) -> i64 { batches(a,b) }
fn recover_batch(a:i64,b:i64) -> i64 {
    let n = call_batches(a,b)
    if n < 0 { 7 } else { n }
}
fn main() -> i64 with Epistemic, IO, Panic {
    let a = finite_evidence(42,choose,1,2)
    let b = checked_evidence(42,call_batches,120,12)
    let c = checked_evidence(42,recover_batch,121,12)
    print_int(payload_i64(freeze_payload(a))) print(" ")
    print_int(payload_i64(freeze_payload(b))) print(" ")
    print_int(payload_i64(freeze_payload(c))) print("\n")
    0
}
SIO
build alternatives || { tail -15 "$tmp/log";exit 1; }
[[ $(timeout 8 "${runner[@]}" "$tmp/alternatives") == '0 10 7' ]]
echo 'Non-rejecting alternatives, imported helper and negative intermediate recovery passed'

cat >"$tmp/bits.sio" <<'SIO'
fn combine(x:i64,y:i64) -> i64 { ((x & y) | 16) ^ 3 }
fn bit_model(x:i64,y:i64) -> i64 { if x > 0 { combine(x,y) } else { y } }
fn main() -> i64 with IO, Epistemic, Panic {
    let a = finite_evidence(42,bit_model,7,6)
    let b = checked_evidence(42,bit_model,0,5)
    print_int(payload_i64(freeze_payload(a))) print(" ")
    print_int(payload_i64(freeze_payload(b))) print("\n")
    0
}
SIO
build bits || { tail -12 "$tmp/log";exit 1; }
[[ $(timeout 8 "${runner[@]}" "$tmp/bits") == '21 5' ]]
echo 'Bitwise helper and inactive branch passed'

# A qualifier must resolve through the imports of the helper's caller.
cat >"$tmp/nested.sio" <<'SIO'
use rules
use models
pub fn indirect_rate(x:i64,y:i64) -> i64 { rules::recover(x,y) }
SIO
cat >"$tmp/qualified.sio" <<'SIO'
use nested
fn qualified_rate(x:i64,y:i64) -> i64 { nested::indirect_rate(x,y) }
fn main() -> i64 with IO, Epistemic, Panic {
    let a = finite_evidence(42,qualified_rate,9,3)
    let b = checked_evidence(42,qualified_rate,8,3)
    print_int(payload_i64(freeze_payload(a))) print(" ")
    print_int(payload_i64(freeze_payload(b))) print("\n")
    0
}
SIO
build qualified || { tail -15 "$tmp/log";exit 1; }
[[ $(timeout 8 "${runner[@]}" "$tmp/qualified") == '3 11' ]]
sed -i 's/rules::recover/models::recover/' "$tmp/nested.sio"
if build qualified; then gate_fail 'wrong module supplied the helper'; fi
[[ ! -e "$tmp/qualified" ]]
grep -Fq 'error[E468]' "$tmp/log"
echo 'Qualified calls followed both module edges and rejected the wrong owner'
