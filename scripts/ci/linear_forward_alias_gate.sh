#!/usr/bin/env bash
# Differential check of renamings and argument permutations with a linear captured resource.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/gate_assert.sh
gate_name linear_forward_alias
source scripts/lib/resolve_souc.sh
sounio_require_souc
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export SOUNIO_STDLIB_PATH="$PWD/stdlib" LEAN_PATH="$tmp"
target=()
runner=()
case ${1:---native} in
    --native) ;;
    --arm64)
        target=(--target aarch64-linux)
        if [[ $(uname -m) != aarch64 ]];then runner=(qemu-aarch64);fi ;;
    *) exit 2 ;;
esac
lean4() { "${LEAN_BIN:-lean}" -DwarningAsError=true "$@"; }
version=$(sed 's/.*:v//' formal/lean-toolchain)
[[ $(lean4 --version) == "Lean (version $version,"* ]]
lean4 -o "$tmp/LinearForwardAlias.olean" formal/LinearForwardAlias.lean | tee "$tmp/audit"
require_nonempty_file "$tmp/audit" "empty Lean report for LinearForwardAlias"
reports=$(count_matches "^'LinearForwardAlias\." "$tmp/audit")
[[ $reports -eq 10 ]] || gate_fail "expected 10 LinearForwardAlias axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/audit";then exit 1;fi
cat >"$tmp/rows.lean" <<'LEAN'
import LinearForwardAlias
#eval show IO Unit from do
  for src in [0,1,2,3] do
    let callees := if src == 0 || src == 3 then [0,3,4] else [0,3]
    let inputs := if src == 0 || src == 3 then [1,2] else [1,2,4]
    for f in callees do
      for x in inputs do
        for y in inputs do
          let valid := LinearForwardAlias.row src 4 [f,x,y]
          let flipped := LinearForwardAlias.row src 4 [f,y,x]
          let expected := if flipped then 115 else 79
          IO.println s!"{src} {f} {x} {y} {valid || flipped} {expected}"
LEAN
lean4 "$tmp/rows.lean" >"$tmp/rows"
src=tests/compiler/linear_refill/forwardchain.sio
client=$tmp/client.sio
passed=0
rejected=0
fail() { cat "$client" "$tmp/log" >&2;exit 1; }
test_client() {
    rm -f "$tmp/run"
    if "$SOUC_BIN" build "$client" "${target[@]}" -o "$tmp/run" >"$tmp/log" 2>&1;then
        [[ $1 == true ]] || fail
        timeout 10 "${runner[@]}" "$tmp/run" >"$tmp/out"
        printf %s "${2:-79}" | cmp - "$tmp/out" || fail
        passed=$((passed+1))
    else
        [[ $1 == false && ! -e "$tmp/run" ]] || fail
        grep -Fq "error[${2:-E009}]" "$tmp/log" || fail
        if [[ $# == 1 ]];then grep -Fq 'a closure with linear captures' "$tmp/log" || fail;fi
        rejected=$((rejected+1))
    fi
}
names=(f x y g h)
while read -r from fn left right expected value;do
    sed -e "s/let h = g/let h = ${names[from]}/" \
        -e "s/h(x,y)/${names[fn]}(${names[left]},${names[right]})/" "$src" >"$client"
    if [[ $expected == true ]];then test_client true "$value";else test_client false;fi
done <"$tmp/rows"
[[ $passed == 6 && $rejected == 54 ]]
echo "FORWARD_ALIAS_ROWS_OK executed=$passed rejected=$rejected"
sed 's/    h(x,y)/    return h(x,y)/' "$src" >"$client"
test_client true
sed 's/    h(x,y)/    h(x,y) + h(x,y)/' "$src" >"$client"
test_client false
sed 's/let h = g/var h = g/' "$src" >"$client"
test_client false
sed '/let h = g/i\    let extra = x + 1' "$src" >"$client"
test_client false
sed '/print_int(invoke/a\    print_int(callback(3,7))' "$src" >"$client"
test_client false E039
sed -e "s/let h = g/var h = g/" -e "/^    h(x,y)/i\    h = f" "$src" >"$client"
test_client false
echo "FORWARD_ALIAS_OK executed=$passed rejected=$rejected"

# Now vary the binding of the forwarder at the caller, independently of
# the renamings in its body. Keep the two declarations type-compatible.
lean4 -o "$tmp/LinearCalleeAlias.olean" formal/LinearCalleeAlias.lean | tee "$tmp/callee-audit"
require_nonempty_file "$tmp/callee-audit" "empty Lean report for LinearCalleeAlias"
reports=$(count_matches "^'LinearCalleeAlias\." "$tmp/callee-audit")
[[ $reports -eq 6 ]] || gate_fail "expected 6 LinearCalleeAlias axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/callee-audit";then exit 1;fi
printf 'import LinearCalleeAlias\n#eval LinearCalleeAlias.rows\n' >"$tmp/callee.lean"
lean4 "$tmp/callee.lean" >"$tmp/callee-rows"
src=tests/compiler/linear_refill/calleealias.sio
passed=0
rejected=0
targets=(invoke duplicate)
while read -r choice mode depth expected;do
    {
        sed '/^fn main/,$d' "$src"
        echo 'fn duplicate(f: fn(i64,i64) -> i64,x:i64,y:i64) -> i64 { f(x,y)+f(x,y) }'
        sed -n '/^fn main/,/let callback/p' "$src"
        keyword=let
        if ((mode > 0));then keyword=var;fi
        echo "    $keyword via0 = ${targets[choice]}"
        if ((mode == 2));then echo "    via0 = ${targets[1-choice]}";fi
        for ((i=0;i<depth;i++));do
            echo "    let via$((i+1)) = via$i"
        done
        sed -n '/print_int/,$p' "$src" | sed "s/relay(/via$depth(/"
    } >"$client"
    test_client "$expected"
done <"$tmp/callee-rows"
[[ $passed == 4 && $rejected == 20 ]]
echo "CALLEE_ALIAS_ROWS_OK executed=$passed rejected=$rejected"
cp "$src" "$client"
test_client true
sed 's/let relay =/let relay: fn(fn(i64,i64) -> i64,i64,i64) -> i64 =/' "$src" >"$client"
test_client true
sed -e '/let callback/d' -e 's/relay(callback,/relay(|a:i64,b:i64| -> i64 { consume(e) + a * 10 + b },/' "$src" >"$client"
test_client true
sed 's/let relay = invoke/let invoke = invoke\n    let relay = invoke/' "$src" >"$client"
test_client true
sed -e '/fn main/i fn dup(f: fn(i64,i64) -> i64,x:i64,y:i64) -> i64 { f(x,y)+f(x,y) }' \
    -e 's/let relay = invoke/let invoke = dup\n    let relay = invoke/' "$src" >"$client"
test_client false
sed '/print_int(relay/a\    print_int(callback(1,2))' "$src" >"$client"
test_client false E039
sed 's/relay(f,b.control)/let aliasFn = relay\n    aliasFn(f,b.control)/' tests/compiler/linear_refill/forwardfield.sio >"$client"
test_client true $'77\n'
sed -i 's/aliasFn(f,b.control) + take_pair(b.group)/aliasFn(f,b.group.left) + take(b.control) + take(b.group.right)/' "$client"
test_client false E039
sed '/fn main/i fn dup(f: fn(i64,i64) -> i64,x:i64,y:i64) -> i64 { f(x,y)+f(x,y) }' "$src" >"$tmp/shadow.sio"
sed '/let relay = invoke/a\    let invoke = dup' "$tmp/shadow.sio" >"$client"
test_client true
sed '/let relay = invoke/a\    if true { let relay = dup }' "$tmp/shadow.sio" >"$client"
test_client true
sed 's/let relay = invoke/let flag = false\n    let relay = if flag { invoke } else { dup }/' "$tmp/shadow.sio" >"$client"
test_client false
# A parameter with the same spelling as a declaration has no proven
# target. A non-linear callback must still run with the actual callee.
sed -e 's/fn main() ->/fn caller(invoke:fn(fn(i64,i64) -> i64,i64,i64) -> i64) ->/' \
    -e '$a fn main() -> i64 with IO, Mut { caller(invoke) }' "$src" >"$client"
test_client false
cat >"$client" <<'SIO'
fn invoke(f:fn(i64) -> i64, x:i64) -> i64 { f(x) }
fn twice(f:fn(i64) -> i64, x:i64) -> i64 { f(x)+f(x) }
fn caller(invoke:fn(fn(i64) -> i64,i64) -> i64) -> i64 {
    let n = 3
    let cb = |i:i64| -> i64 { n+i }
    let via = invoke
    via(cb,2)
}
fn main() -> i64 with IO { print_int(caller(twice)) 0 }
SIO
test_client true 10
[[ $passed == 12 && $rejected == 25 ]]
echo "CALLEE_ALIAS_OK executed=$passed rejected=$rejected"

# A choice may retain a common contract even when its targets differ.
lean4 -o "$tmp/LinearCalleeChoice.olean" formal/LinearCalleeChoice.lean | tee "$tmp/choice-audit"
require_nonempty_file "$tmp/choice-audit" "empty Lean report for LinearCalleeAlias"
reports=$(count_matches "^'LinearCalleeAlias\." "$tmp/choice-audit")
[[ $reports -eq 5 ]] || gate_fail "expected 5 LinearCalleeAlias axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/choice-audit";then exit 1;fi
printf 'import LinearCalleeChoice\n#eval LinearCalleeAlias.choiceRows\n' >"$tmp/choice.lean"
lean4 "$tmp/choice.lean" >"$tmp/choice-rows"
src=tests/compiler/linear_refill/calleechoice.sio
passed=0
rejected=0
targets=(forward other via twice flexible)
choice() {
    sed -e '/^fn choose/i fn twice(f: fn(i64) -> i64, x:i64) -> i64 { f(x)+f(x) }' \
        -e '/let via/a\    var flexible = forward' \
        -e "s/if flag { forward } else { via }/$1/" "$src" >"$client"
}
choice_check() {
    if [[ $1 == true ]];then test_client true 4920;else test_client false;fi
}
while read -r i j expected;do
    choice "if flag { ${targets[i]} } else { ${targets[j]} }"
    choice_check "$expected"
    choice "match flag { true => ${targets[i]}, false => ${targets[j]} }"
    choice_check "$expected"
done <"$tmp/choice-rows"
[[ $passed == 18 && $rejected == 32 ]]
echo "CALLEE_CHOICE_ROWS_OK executed=$passed rejected=$rejected"
choice 'if flag { match flag { true => via, false => other } } else { forward }'
choice_check true
choice 'if flag { match flag { true => via, false => twice } } else { forward }'
choice_check false
choice 'if flag { let forward = twice \n forward } else { other }'
choice_check false
choice 'if flag { other } else { forward }'
sed -i '/let cb/a\    let result = relay(cb, 7)
s/^    relay(cb, 7)$/    result + cb(1)/' "$client"
test_client false E039
choice 'match flag { hidden => forward }'
choice_check true
choice 'match twice { forward => forward }'
choice_check false
for expr in 'if trace_flag(flag) { forward } else { via }' \
            'match trace_flag(flag) { true => forward, false => via }';do
    choice "$expr"
    sed -i -e '/^fn choose/i fn trace_flag(flag:bool) -> bool with IO { print_int(8) flag }' \
        -e 's/choose(flag:bool, e:Evidence) -> i64 {/choose(flag:bool, e:Evidence) -> i64 with IO {/' "$client"
    test_client true 849820
done
[[ $passed == 22 && $rejected == 36 ]]
echo "CALLEE_CHOICE_OK executed=$passed rejected=$rejected"

# Exercise the real decision-register table past the inline storage limit.
# A newer record for the same key must beat a hit in the inline array.
{
    sed -n '/^var IFC_KEY:/,/^fn ifc_expr_key(/{ /^fn ifc_expr_key(/!p; }
            /^fn ifc_note(/,/^}/p
            /^fn ifc_find(/,/^}/p' self-hosted/ir/lower.sio
    cat <<'SIO'
fn main() -> i64 with IO, Mut, Panic, Div, Alloc {
    var i: i64 = 1
    while i <= 4200 {
        ifc_note(i,i+10)
        i = i+1
    }
    if ifc_find(1) != 11 || ifc_find(4096) != 4106 { return 1 }
    if ifc_find(4097) != 4107 || ifc_find(4200) != 4210 { return 2 }
    ifc_note(1,99)
    if ifc_find(1) != 99 || ifc_find(0) != -1 { return 3 }
    IFC_N = 0
    IFC_SPILL = None
    IFC_EPOCH = IFC_EPOCH + 1
    if ifc_find(1) != -1 || ifc_find(4097) != -1 { return 4 }
    print_int(4200)
    0
}
SIO
} >"$client"
test_client true 4200
echo 'DECISION_REGISTERS_OK entries=4200'

# The checker substitutes aliases from the result backwards. Compute the
# reference independently by introducing each binding in source order.
lean4 -o "$tmp/LinearForwardScope.olean" formal/LinearForwardScope.lean | tee "$tmp/scope-audit"
require_nonempty_file "$tmp/scope-audit" "empty Lean report for LinearForwardScope"
reports=$(count_matches "^'LinearForwardScope\." "$tmp/scope-audit")
[[ $reports -eq 7 ]] || gate_fail "expected 7 LinearForwardScope axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/scope-audit";then exit 1;fi
printf 'import LinearForwardScope\n#eval LinearForwardScope.rows\n' >"$tmp/scope.lean"
lean4 "$tmp/scope.lean" >"$tmp/scope-rows"
passed=0
rejected=0
names=(forward other twice hidden)
while read -r binder original replacement second expected;do
    choice "match twice { ${names[binder]} => { let saved = ${names[original]}\\n let forward = ${names[replacement]}\\n if flag { saved } else { ${names[second]} } } }"
    choice_check "$expected"
done <"$tmp/scope-rows"
[[ $passed == 9 && $rejected == 27 ]]
echo "FORWARD_SCOPE_ROWS_OK executed=$passed rejected=$rejected"
choice 'match flag { decision => if decision { via } else { other } }'
choice_check true
choice 'match Some(flag) { Some(via) if via => other, _ => via }'
choice_check true
choice 'match (flag,true) { (decision,x) => if decision { via } else { forward } }'
choice_check true
choice 'match (twice,flag) { (forward,x) => forward }'
choice_check false
choice 'match Some(twice) { Some(forward) => { let saved = forward\n let forward = other\n saved }, None => other }'
choice_check false
choice 'if flag { let via = via\n via } else { forward }'
choice_check true
choice 'if flag { var slot = forward\n let saved = slot\n saved } else { other }'
choice_check true
choice 'match twice { forward => { let forward = other\n forward } }'
choice_check true
for field in 'decision' 'decision: flagAlias';do
    name=${field##* }
    choice "match packet { Selection { $field } => if $name { forward } else { other } }"
    sed -i '1i struct Selection { decision:bool }
        /let via = other/a\    let packet = Selection { decision:flag }' "$client"
    choice_check true
done
cp tests/compiler/linear_refill/guardforward.sio "$client"
choice_check true
cp tests/run-pass/match_guard_restores_shadow.sio "$client"
test_client true 4984
[[ $passed == 19 && $rejected == 29 ]]
echo "FORWARD_SCOPE_OK executed=$passed rejected=$rejected"

lean4 -o "$tmp/LinearForwardUpdate.olean" formal/LinearForwardUpdate.lean | tee "$tmp/update-audit"
require_nonempty_file "$tmp/update-audit" "empty Lean report for LinearForwardUpdate"
reports=$(count_matches "^'LinearForwardUpdate\." "$tmp/update-audit")
[[ $reports -eq 3 ]] || gate_fail "expected 3 LinearForwardUpdate axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/update-audit";then exit 1;fi
printf 'import LinearForwardUpdate\n#eval LinearForwardUpdate.rows\n' >"$tmp/updates.lean"
lean4 "$tmp/updates.lean" >"$tmp/update-rows"
passed=0
rejected=0
names=(forward other twice slot saved)
while read -r initial next last result expected;do
    choice "if flag { var slot = ${names[initial]}\\n let saved = slot\\n slot = ${names[next]}\\n slot = ${names[last]}\\n ${names[result]} } else { other }"
    choice_check "$expected"
done <"$tmp/update-rows"
[[ $passed == 100 && $rejected == 50 ]]
echo "FORWARD_UPDATE_ROWS_OK executed=$passed rejected=$rejected"
choice 'if flag { var slot = twice\n slot = if flag { forward } else { other }\n slot } else { forward }'
choice_check true
choice 'if flag { var slot = forward\n slot = if flag { other } else { twice }\n slot } else { other }'
choice_check false
choice 'if flag { var slot = forward\n if flag { slot = twice }\n slot } else { other }'
choice_check false
choice 'if flag { var slot = forward\n let saved = slot\n slot = twice\n if flag { saved } else { slot } } else { other }'
choice_check false
choice 'if flag { var slot = twice\n var second = slot\n slot = other\n second = slot\n second } else { other }'
choice_check true
choice 'if flag { var slot = forward\n slot = flexible\n slot } else { other }'
choice_check false
[[ $passed == 102 && $rejected == 54 ]]
echo "FORWARD_UPDATE_OK executed=$passed rejected=$rejected"
cp tests/run-pass/forward_slot_snapshot.sio "$client"
test_client true 8161
echo 'FORWARD_SLOT_SNAPSHOT_OK'
cp tests/run-pass/variance_slot_snapshot.sio "$client"
test_client true $'0.090000 0.360000 0.090000 0.360000 0.000000 0.810000\n'
echo 'VARIANCE_SLOT_SNAPSHOT_OK'

lean4 -o "$tmp/LinearForwardOrigin.olean" formal/LinearForwardOrigin.lean | tee "$tmp/origin-audit"
require_nonempty_file "$tmp/origin-audit" "empty Lean report for LinearForwardOrigin"
reports=$(count_matches "^'LinearForwardOrigin\." "$tmp/origin-audit")
[[ $reports -eq 8 ]] || gate_fail "expected 8 LinearForwardOrigin axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/origin-audit";then exit 1;fi
printf 'import LinearForwardOrigin\n#eval LinearForwardOrigin.rows\n' >"$tmp/origin.lean"
lean4 "$tmp/origin.lean" >"$tmp/origin-rows"
passed=0
rejected=0
names=(forward other twice)
bodies=('twice' 'other' 'if flag { twice } else { other }')
record_type='struct Choice { run: fn(fn(i64) -> i64,i64) -> i64, bad: fn(fn(i64) -> i64,i64) -> i64 }'
# Bindings deliberately collide with source functions. Each RHS must
# resolve in the outer context. Record field order is reversed as well.
while read -r i j body expected;do
    choice "match (${names[i]},${names[j]}) { (twice,other) => ${bodies[body]} }"
    choice_check "$expected"
    choice "match (Choice { bad: ${names[j]}, run: ${names[i]} }) { Choice { run: twice, bad: other } => ${bodies[body]} }"
    sed -i "1i $record_type" "$client"
    choice_check "$expected"
done <"$tmp/origin-rows"
[[ $passed == 32 && $rejected == 22 ]]
echo "FORWARD_ORIGIN_ROWS_OK executed=$passed rejected=$rejected"
for srcname in via twice;do
    expected=false
    if [[ $srcname == via ]];then expected=true;fi
    choice "match $srcname { f => f }"
    choice_check "$expected"
    choice "match (($srcname,other),forward) { ((f,g),h) => f }"
    choice_check "$expected"
    for ctor in Some Ok Err;do
        case $ctor in Some) alt=None ;; Ok) alt='Err(_)' ;; Err) alt='Ok(_)' ;; esac
        choice "match $ctor($srcname) { $ctor(f) => f, $alt => forward }"
        choice_check "$expected"
    done
done
cp tests/compiler/linear_refill/forwardorigin.sio "$client"
choice_check true
choice 'match (via,twice) { (f,g) => { let saved = g\n let g = f\n saved } }'
choice_check false
choice 'match (via,twice) { (f,g) => { let saved = f\n let f = g\n saved } }'
choice_check true
choice 'match flexible { f => f }'
choice_check false
[[ $passed == 39 && $rejected == 29 ]]
echo "FORWARD_ORIGIN_OK executed=$passed rejected=$rejected"
sed 's/run: via/run: consume/' tests/compiler/linear_refill/forwardorigin.sio >"$client"
test_client false E016
sed '/^fn other/s/ -> i64 {$/ -> i64 with IO {/; /let call = f/i\    print_int(9)' tests/compiler/linear_refill/forwardorigin.sio >"$client"
test_client false E016
cat >"$client" <<'SIO'
linear struct Evidence { serial:i64 }
struct Holder { run: fn(i64) -> i64 }
fn consume(e:Evidence)->i64 { e.serial }
fn stash(e:Evidence) -> Holder {
    let cb = |i:i64| -> i64 { consume(e) + i }
    Holder { run: cb }
}
fn main() -> i64 with IO, Mut { 0 }
SIO
test_client false E016
echo 'FORWARD_FIELD_REFUSALS_OK'
cp tests/run-pass/forward_pattern_values.sio "$client"
test_client true 810781078107
echo 'FORWARD_PATTERN_VALUES_OK'
cat >"$client" <<'SIO'
struct Holder { run: fn(i64) -> i64 }
fn test(value:i64)->i64 {
    let cb = |i:i64| -> i64 { value + i }
    let relay = match (Holder { run: cb }) { Holder { run: f } => f }
    relay(7)
}
fn main() -> i64 with IO, Mut { print_int(test(42)) 0 }
SIO
test_client true 49
echo 'FORWARD_FIELD_ENVIRONMENT_OK'
result_src=tests/run-pass/forward_result_values.sio
cp "$result_src" "$client"
test_client true 81078107
# The inactive arm of a stored Result remains part of its contract.
sed '/let left:/s/, fn(i64)/, fn(bool)/' "$result_src" >"$client"
test_client false E009
sed '/let right:/s/Result<fn(i64)/Result<fn(bool)/' "$result_src" >"$client"
test_client false E009
sed -e '/^fn small/i fn wrong(x:bool) -> i64 { 1 }' \
    -e 's/apply(Ok(small))/apply(Ok(wrong))/' "$result_src" >"$client"
test_client false E009
sed -e '/^fn small/i fn noisy(x:i64) -> i64 with IO { print_int(x) x }' \
    -e 's/apply(Err(big))/apply(Err(noisy))/' "$result_src" >"$client"
test_client false E009
echo 'FORWARD_RESULT_OK executed=1 rejected=4'
# A transport signature says nothing about how often an opaque callback
# argument will run. The caller can supply a repeat consumer.
sed -e 's/fn choose(flag:bool, e:Evidence)/fn choose(flag:bool, e:Evidence, supplied:fn(fn(i64) -> i64,i64) -> i64)/' \
    -e 's/if flag { forward } else { via }/match Some(supplied) { Some(forward) => forward, None => other }/' \
    -e 's/serial: 42 })/serial: 42 },forward)/' \
    -e 's/serial: 13 })/serial: 13 },other)/' tests/compiler/linear_refill/calleechoice.sio >"$client"
test_client false
echo 'FORWARD_OPAQUE_ARGUMENT_REFUSED'

# Replay the same oracle through stored aggregates and an immutable alias.
passed=0
rejected=0
names=(forward other twice)
src=tests/compiler/linear_refill/calleechoice.sio
while read -r i j body expected;do
    choice "match saved { (twice,other) => ${bodies[body]} }"
    sed -i "/let relay/i\    let obj = (${names[i]},${names[j]})\n    let saved = obj" "$client"
    choice_check "$expected"
    choice "match saved { Choice { run: twice, bad: other } => ${bodies[body]} }"
    sed -i "1i $record_type
/let relay/i\    let obj = Choice { bad: ${names[j]}, run: ${names[i]} }\n    let saved = obj" "$client"
    choice_check "$expected"
done <"$tmp/origin-rows"
[[ $passed == 32 && $rejected == 22 ]]
echo "FORWARD_STORED_ROWS_OK executed=$passed rejected=$rejected"
stored=tests/compiler/linear_refill/forwardstored.sio
cp "$stored" "$client"
choice_check true
sed -e 's/let via = other/let via = twice/' -e '/let saved/,$s/let via = twice/let via = other/' "$stored" >"$client"
choice_check false
sed 's/let obj/var obj/' "$stored" >"$client"
choice_check false
for name in via twice;do
    expected=false
    if [[ $name == via ]];then expected=true;fi
    choice "match stored { Some(f) => f, None => forward }"
    sed -i "/let relay/i\    let stored = Some($name)" "$client"
    choice_check "$expected"
    choice "match stored { ((f,g),h) => f }"
    sed -i "/let relay/i\    let pair = ($name,other)\n    let stored = (pair,forward)" "$client"
    choice_check "$expected"
    choice "{ let pair = ($name,other)\n let saved = pair\n match saved { (f,g) => f } }"
    choice_check "$expected"
done
echo "FORWARD_STORED_OK executed=$passed rejected=$rejected"
# Nested matches compose two selections before the outer subject resolves.
for name in via twice;do
    sed -e "s/let obj = .*/let obj = ($name, other)/" \
        -e 's/let saved = obj/let saved = Some(obj)/' \
        -e 's/Choice { run: twice, bad: via } => twice/Some(pair) => match pair { (a, b) => a }, None => forward/' \
        "$stored" >"$client"
    if [[ $name == via ]];then choice_check true;else choice_check false;fi
done
[[ $passed == 37 && $rejected == 28 ]]
echo "FORWARD_NESTED_STORED_OK executed=$passed rejected=$rejected"
src=tests/compiler/linear_refill/forwardorder.sio
passed=0
rejected=0
sed '/^fn main/i fn mark(x:i64) -> i64 with IO { print_int(x) x }
s/invoke(f, 3, 7)/invoke(f, mark(3), mark(7))/' "$src" >"$client"
test_client true 37115
sed '/    let f =/d;s/invoke(f, 3/invoke(|a:i64, b:i64| -> i64 { consume(e) + a * 10 + b }, 3/' "$src" >"$client"
test_client true 115
sed 's/h(x,y)/h(y,x)/' tests/compiler/linear_refill/calleealias.sio >"$client"
test_client true 115
sed '/^fn main/i fn flip(f:fn(i64,i64) -> i64, x:i64, y:i64) -> i64 { f(y,x) }
s/^fn main()/fn apply(flag:bool)/
s/let relay = invoke/let relay = if flag { flip } else { invoke }/
$a fn main() -> i64 with IO, Mut { apply(true) apply(false) 0 }' tests/compiler/linear_refill/calleealias.sio >"$client"
test_client true 11579
sed '/print_int(invoke/a\    print_int(f(3,7))' "$src" >"$client"
test_client false E039
sed 's/f(y,x)/f(y,y)/' "$src" >"$client"
test_client false
sed 's/f(y,x)/f(y,x) + f(y,x)/' "$src" >"$client"
test_client false
for perm in 123 132 213 231 312 321;do
    names=(_ x y z)
    a=${perm:0:1}; b=${perm:1:1}; c=${perm:2:1}
    sed -e 's/fn(i64,i64)/fn(i64,i64,i64)/;s/x:i64, y:i64/x:i64, y:i64, z:i64/' \
        -e "s/f(y,x)/f(${names[a]},${names[b]},${names[c]})/" \
        -e 's/|a:i64, b:i64|/|a:i64, b:i64, c:i64|/;s/a \* 10 + b/a * 100 + b * 10 + c/;s/invoke(f, 3, 7)/invoke(f, 1, 2, 3)/' "$src" >"$client"
    test_client true "$((42+perm))"
done
[[ $passed == 10 && $rejected == 3 ]]
echo "FORWARD_ORDER_OK executed=$passed rejected=$rejected"

# Calling exactly once does not imply the body can be skipped.
lean4 -o "$tmp/CallbackPaths.olean" formal/CallbackPaths.lean | tee "$tmp/path-audit"
require_nonempty_file "$tmp/path-audit" "empty Lean report for CallbackPaths"
reports=$(count_matches "^'CallbackPaths\." "$tmp/path-audit")
[[ $reports -eq 3 ]] || gate_fail "expected 3 CallbackPaths axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/path-audit";then exit 1;fi
printf 'import CallbackPaths\n#eval CallbackPaths.rows\n' >"$tmp/paths.lean"
lean4 "$tmp/paths.lean" >"$tmp/paths"
[[ $(wc -l <"$tmp/paths") == 18 ]]
passed=0
rejected=0
yes=('x' 'f(x+1)+2' 'f(f(x))')
no=('x' 'f(x*2)-1' 'f(f(x))')
while read -r a b flag expected;do
    cat >"$client" <<SIO
linear struct Evidence { serial: i64 }
fn consume(e:Evidence) -> i64 { e.serial }
fn apply(f:fn(i64) -> i64, flag:bool, x:i64) -> i64 {
    if flag { ${yes[a]} } else { ${no[b]} }
}
fn main() -> i64 with IO, Mut {
    let e = Evidence { serial: 42 }
    let cb = |x:i64| -> i64 { consume(e) + x }
    print_int(apply(cb,$flag,7))
    0
}
SIO
    if [[ $expected == false ]];then test_client false
    elif [[ $flag == true ]];then test_client true 52
    else test_client true 55
    fi
done <"$tmp/paths"
src=tests/compiler/linear_refill/forwardtransform.sio
sed '/print_int(invoke/a\    print_int(f(3,7))' "$src" >"$client"
test_client false E039
sed 's/f(y+1,x\*2)/f(y+1,y*2)/' "$src" >"$client"
test_client false
sed 's/f(y+1,x\*2)/let g = f let z = x return g(y+1,z*2) + 1/' "$src" >"$client"
test_client true 129
sed 's/print_int(invoke/let relay = invoke\n    print_int(relay/' "$src" >"$client"
test_client true 128
sed '/    let f =/d;s/invoke(f, 3/invoke(|a:i64, b:i64| -> i64 { consume(e) + a * 10 + b }, 3/' "$src" >"$client"
test_client true 128
[[ $passed == 5 && $rejected == 18 ]]
echo "CALLBACK_PATHS_OK executed=$passed rejected=$rejected"
for op in '&&' '||';do
    cat >"$client" <<SIO
linear struct Evidence { serial:i64 }
fn consume(e:Evidence) -> bool { e.serial > 0 }
fn invoke(f:fn() -> bool, flag:bool) -> bool { flag $op f() }
fn main() -> i64 with IO, Mut {
    let e = Evidence { serial:42 }
    let cb = || -> bool { consume(e) }
    if invoke(cb,true) { print_int(1) }
    0
}
SIO
    test_client false
done
[[ $rejected == 20 ]]
echo "CALLBACK_SHORT_CIRCUIT_OK rejected=2"
cp tests/compiler/linear_refill/forwardmixed.sio "$client"
test_client true 12879
[[ $passed == 6 && $rejected == 20 ]]
echo "CALLBACK_DISPATCH_OK executed=$passed rejected=$rejected"

lean4 -o "$tmp/CallbackLocals.olean" formal/CallbackLocals.lean | tee "$tmp/local-audit"
require_nonempty_file "$tmp/local-audit" "empty Lean report for CallbackLocals"
reports=$(count_matches "^'CallbackLocals\." "$tmp/local-audit")
[[ $reports -eq 4 ]] || gate_fail "expected 4 CallbackLocals axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/local-audit";then exit 1;fi
printf 'import CallbackLocals\n#eval CallbackLocals.rows\n' >"$tmp/locals.lean"
lean4 "$tmp/locals.lean" >"$tmp/locals"
[[ $(wc -l <"$tmp/locals") == 16 ]]
passed=0
rejected=0
src=tests/compiler/linear_refill/forwardlocals.sio
names=(x y z w)
while read -r a b valid value;do
    sed "s/f(z,w)/f(${names[a]},${names[b]})/" "$src" >"$client"
    if [[ $valid == true ]];then test_client true "$value";else test_client false;fi
done <"$tmp/locals"
local_body() {
    sed "s/let z = y+1 let w = x\*2 f(z,w)/$1/" "$src" >"$client"
    test_client "${@:2}"
}
local_body 'let g = f let z = y+1 let w = x*2 let a = g(z,w) return a+1' true 129
local_body 'let z:i64 = y+1 let w:i64 = x*2 f(z,w)' true 128
local_body 'let t = x+y let u = t+1 f(u,2)' true 154
local_body 'if x > 0 { let t = y+1 f(t,2) } else { let t = y*2 f(1,t) }' true 124
local_body 'let g = f let h = g let r = h(x,y) let s = r*2 s+1' true 159
local_body 'let g = f let h = g let r = h(x,y) f(r,2)' false
local_body 'let g = f let h = g let r = h(x,y) r+r' false
local_body 'let g = f let r = g(x,y) let unused = r+1 r' false
local_body 'let z = x+y if z > 0 { f(1,2) } else { z }' false
local_body 'let z = y+1 if x > 0 { f(z,2) } else { f(1,2) }' false
[[ $passed == 7 && $rejected == 19 ]]
echo "CALLBACK_LOCALS_OK executed=$passed rejected=$rejected"

lean4 -o "$tmp/CallbackTuples.olean" formal/CallbackTuples.lean | tee "$tmp/tuple-audit"
require_nonempty_file "$tmp/tuple-audit" "empty Lean report for CallbackTuples"
reports=$(count_matches "^'CallbackTuples\." "$tmp/tuple-audit")
[[ $reports -eq 5 ]] || gate_fail "expected 5 CallbackTuples axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/tuple-audit";then exit 1;fi
printf 'import CallbackTuples\n#eval CallbackTuples.rows\n' >"$tmp/tuples.lean"
lean4 "$tmp/tuples.lean" >"$tmp/tuples"
[[ $(wc -l <"$tmp/tuples") == 27 ]]
passed=0
rejected=0
names=(p q r)
while read -r a b c valid value;do
    for shape in flat nested;do
        if [[ $shape == flat ]];then split='let (p,q,r) = (x,y,z)'
        else split='let ((p,q),r) = ((x,y),z)';fi
        cat >"$client" <<SIO
linear struct Evidence { serial:i64 }
fn consume(e:Evidence) -> i64 { e.serial }
fn apply(f:fn(i64,i64,i64) -> i64, x:i64, y:i64, z:i64) -> i64 {
    $split
    f(${names[a]},${names[b]},${names[c]})
}
fn main() -> i64 with IO, Mut {
    let e = Evidence { serial:42 }
    let cb = |x:i64,y:i64,z:i64| -> i64 { consume(e) + x*100 + y*10 + z }
    print_int(apply(cb,1,2,3))
    0
}
SIO
        if [[ $valid == true ]];then test_client true "$value";else test_client false;fi
    done
done <"$tmp/tuples"
src=tests/compiler/linear_refill/forwardtuple.sio
tuple_body() {
    sed "s/let (z,w) = (y+1,x\*2) f(z,w)/$1/" "$src" >"$client"
    test_client "${@:2}"
}
tuple_body 'let pair = (y+1,x*2) let (a,b) = pair f(a,b)' true 128
tuple_body 'let g = f let (a,b) = (y,x) g(b,a)' true 79
tuple_body 'let (a,b) = (x,y) let (c,d) = (b,a) f(c,d)' true 115
tuple_body 'let (a,_) = (x,y) f(a,1)' false
tuple_body 'let (_,b) = (x,y) f(1,b)' false
tuple_body 'let ((a,_),b) = ((x,1),y) f(a,b)' false
tuple_body 'let (a,b) = (x,x) f(a,b)' false
tuple_body 'let (a,b) = (x,y) f(a,b)+f(a,b)' false
[[ $passed == 15 && $rejected == 47 ]]
echo "CALLBACK_TUPLES_OK executed=$passed rejected=$rejected"

lean4 -o "$tmp/CallbackRecords.olean" formal/CallbackRecords.lean | tee "$tmp/record-audit"
require_nonempty_file "$tmp/record-audit" "empty Lean report for CallbackRecords"
reports=$(count_matches "^'CallbackRecords\." "$tmp/record-audit")
[[ $reports -eq 4 ]] || gate_fail "expected 4 CallbackRecords axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/record-audit";then exit 1;fi
printf 'import CallbackRecords\n#eval CallbackRecords.rows\n' >"$tmp/records.lean"
lean4 "$tmp/records.lean" >"$tmp/records"
[[ $(wc -l <"$tmp/records") == 27 ]]
passed=0
rejected=0
selectors=(first second third)
while read -r a b c valid value;do
    cat >"$client" <<SIO
struct Triple { first:i64, second:i64, third:i64 }
linear struct Evidence { serial:i64 }
fn consume(e:Evidence) -> i64 { e.serial }
fn apply(f:fn(i64,i64,i64) -> i64, x:i64, y:i64, z:i64) -> i64 {
    let Triple { ${selectors[a]}:p, ${selectors[b]}:q, ${selectors[c]}:r } = Triple { first:x, second:y, third:z }
    f(p,q,r)
}
fn main() -> i64 with IO, Mut {
    let e = Evidence { serial:42 }
    let cb = |x:i64,y:i64,z:i64| -> i64 { consume(e) + x*100 + y*10 + z }
    print_int(apply(cb,1,2,3))
    0
}
SIO
    if [[ $valid == true ]];then test_client true "$value";else test_client false;fi
done <"$tmp/records"
src=tests/compiler/linear_refill/forwardrecord.sio
record_body() {
    { echo 'struct Packet { left:Pair, right:i64 }';sed "s/let Pair .* f(z,w)/$1/" "$src"; } >"$client"
    shift
    test_client "$@"
}
record_body 'let pair = Pair { left:y+1, right:x*2 } let Pair { left:a,right:b } = pair f(a,b)' true 128
record_body 'let Packet {left:Pair {right:b,left:a},right:c} = Packet {left:Pair {left:y,right:x},right:1} f(a+c,b)' true 125
record_body 'let Packet {left:Pair {left:a},right:c} = Packet {left:Pair {left:y,right:x},right:1} f(a,c)' false
record_body 'let Pair {right:b,left:a} = Pair {left:y,right:x} f(a,a)' false
record_body 'let Pair {right:b,left:a} = Pair {left:y,right:x} f(a,b)+f(b,a)' false
record_body 'let pair = Pair {left:y,right:x} f(pair.left,1)' false
sed '1h;1d;$G' "$src" >"$client"
test_client true 128
[[ $passed == 9 && $rejected == 25 ]]
echo "CALLBACK_RECORDS_OK executed=$passed rejected=$rejected"

lean4 -o "$tmp/CallbackMatch.olean" formal/CallbackMatch.lean | tee "$tmp/match-audit"
require_nonempty_file "$tmp/match-audit" "empty Lean report for CallbackMatch"
reports=$(count_matches "^'CallbackMatch\." "$tmp/match-audit")
[[ $reports -eq 7 ]] || gate_fail "expected 7 CallbackMatch axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/match-audit";then exit 1;fi
printf 'import CallbackMatch\n#eval CallbackMatch.rows\n' >"$tmp/match.lean"
lean4 "$tmp/match.lean" >"$tmp/matches"
[[ $(wc -l <"$tmp/matches") == 18 ]]
src=tests/compiler/linear_refill/forwardtransform.sio
passed=0
rejected=0
match_body() {
    sed -e "s/f(y+1,x\\*2)/$1/" -e "s/invoke(f, 3,/invoke(f, $2,/" "$src" >"$client"
    shift 2
    test_client "$@"
}
left=('y+1' 'f(y+1,6)' 'f(y+1,6)+f(0,1)')
right=('y+n' 'f(y,n)' 'f(y,n)+f(0,1)')
while read -r a b x valid value;do
    body="match x { 3 => ${left[a]}, n => ${right[b]} }"
    if [[ $valid == true ]];then match_body "$body" "$x" true "$value";else match_body "$body" "$x" false;fi
done <"$tmp/matches"
match_body 'match (x,y) { (n,m) => f(m+1,n*2) }' 3 true 128
match_body 'match x { n if n > 0 => f(y,6), m => f(m,y) }' 3 true 118
match_body 'match x { n if n > 0 => f(y,6), m => f(m,y) }' 0 true 49
match_body 'match x > 0 { true => f(y,1), false => f(1,y) }' 0 true 59
match_body 'match f(x,y) { 79 => 2, m => m+1 }' 3 true 2
match_body 'match x { 3 => f(y+1,6) }' 3 false
match_body 'match x { n if n > 0 => f(y,6) }' 3 false
match_body 'match x { n if f(n,1) > 0 => y, m => f(m,y) }' 3 false
match_body 'match x { n if y > 0 => f(n,1), m => f(m,y) }' 3 false
match_body 'match x { n => f(y,1) }' 3 false
match_body 'match x { n => f(y,n+n) }' 3 false
match_body 'match x { y => f(y,1) }' 3 false
match_body 'match x { 3 => f(y,1), n => f(n,1) }' 3 false
match_body 'match x { true => f(y,1), false => f(1,y) }' 3 false E478
match_body 'match x > 0 { 1 => f(y,1), _ => f(1,y) }' 3 false E478
match_body 'match x { (a,b) => f(y,1) }' 3 false E478
match_body 'match x { "a" => f(y,1), _ => f(1,y) }' 3 false E478
match_body 'match (x,y) { (n,n) => f(n,1) }' 3 false
[[ $passed == 7 && $rejected == 29 ]]
echo "CALLBACK_MATCH_OK executed=$passed rejected=$rejected"

lean4 -o "$tmp/CallbackSums.olean" formal/CallbackSums.lean | tee "$tmp/sum-audit"
require_nonempty_file "$tmp/sum-audit" "empty Lean report for CallbackSums"
reports=$(count_matches "^'CallbackSums\." "$tmp/sum-audit")
[[ $reports -eq 6 ]] || gate_fail "expected 6 CallbackSums axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/sum-audit";then exit 1;fi
printf 'import CallbackSums\n#eval CallbackSums.rows\n' >"$tmp/sums.lean"
lean4 "$tmp/sums.lean" >"$tmp/sums"
[[ $(wc -l <"$tmp/sums") == 9 ]]
src=tests/compiler/linear_refill/forwardsum.sio
passed=0
rejected=0
sum_body() {
    { echo "$1";sed -e '1d' -e "s/x:Packet/x:$2/" -e "s/match x .* } }/match x { $3 } }/" -e "/print_int/s/Packet::Sample(3)/$4/" "$src"; } >"$client"
    shift 4
    test_client "$@"
}
oks=('Ok(n) => f(y,n)' 'Ok(n) if n > 0 => f(y,3)' 'Ok(3) => f(y,3)')
errs=('Err(m) => f(m,y)' 'Err(m) if m > 0 => f(3,y)' 'Err(3) => f(3,y)')
while read -r a b valid;do
    for tag in Ok Err;do
        value=115
        if [[ $tag == Err ]];then value=79;fi
        if [[ $valid == true ]];then
            sum_body '' 'Result<i64,i64>' "${oks[a]}, ${errs[b]}" "$tag(3)" true "$value"
        else
            sum_body '' 'Result<i64,i64>' "${oks[a]}, ${errs[b]}" "$tag(3)" false
        fi
    done
done <"$tmp/sums"
opt='Some(n) => f(y,n), None => f(y,0)'
sum_body '' 'Option<i64>' "$opt" 'Some(3)' true 115
sum_body '' 'Option<i64>' "$opt" None true 112
sum_body '' 'Option<i64>' 'Some(n) => f(y,n)' 'Some(3)' false
sum_body '' 'Option<i64>' 'Some(n) if n > 0 => f(y,1), None => f(y,0)' None false
sum_body '' 'Option<i64>' 'Some(n) => f(y,n), None => y' 'Some(3)' false
sum_body '' i64 "$opt" 3 false
packet='enum Packet { Sample(i64), Empty }'
sum_body "$packet" Packet 'Packet::Sample(3) => f(y,3), Packet::Sample(n) => f(n,y), Packet::Empty => f(y,0)' 'Packet::Sample(4)' true 89
sum_body "$packet" Packet 'Packet::Sample(n) if n > 0 => f(y,1), _ => f(y,0)' 'Packet::Sample(0)' true 112
sum_body "$packet" Packet 'Packet::Sample(n) => f(y,n), Packet::Empty => f(y,0)+f(1,1)' 'Packet::Empty' false
sum_body 'enum Packet { Sample { value:i64 }, Empty }' Packet 'Packet::Sample {value:n} => f(y,n), Packet::Empty => f(y,0)' 'Packet::Empty' true 112
sed '1h;1d;$G' "$src" >"$client"
test_client true 115
cp tests/compiler/linear_refill/forwardsumowner.sio "$client"
test_client false
sum_body 'enum Packet { Sample { value:i64 }, Empty }' Packet 'Packet::Sample {value:n} => f(y,n), Packet::Empty => f(y,0)' 'Packet::Sample { value:3 }' true 115
sum_body 'enum Packet { Sample(i64,i64), Empty }' Packet 'Packet::Sample(a,b) => f(y+a,b), Packet::Empty => f(y,0)' 'Packet::Sample(3,5)' true 147
sum_body 'enum Packet { Sample(i64), Empty, Other(i64) }' Packet 'Packet::Sample(n) => f(y,n), Packet::Empty => f(y,0), Packet::Other(m) => f(m,y)' 'Packet::Other(2)' true 69
sum_body 'enum Packet { Sample(i64), Empty, Other(i64) }' Packet 'Packet::Sample(n) => f(y,n), Packet::Empty => f(y,0)' 'Packet::Empty' false
sum_body 'enum Packet { Sample(i64), Empty }' Packet 'Packet::Sample => f(y,1), Packet::Empty => f(y,0)' 'Packet::Empty' false
sum_body 'enum Packet { Sample { value:i64, other:i64 }, Empty }' Packet 'Packet::Sample {value:n} => f(y,n), Packet::Empty => f(y,0)' 'Packet::Empty' false
[[ $passed == 11 && $rejected == 25 ]]
echo "CALLBACK_SUMS_OK executed=$passed rejected=$rejected"
