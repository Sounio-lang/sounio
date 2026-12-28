#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/gate_assert.sh
gate_name const_history
source scripts/lib/resolve_souc.sh
sounio_require_souc
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export LEAN_PATH="$tmp" SOUNIO_STDLIB_PATH="$PWD/stdlib"
case ${1:---native} in
    --native) target=(); runner=() ;;
    --arm64) target=(--target aarch64-linux); runner=(qemu-aarch64)
        if [[ $(uname -m) == aarch64 ]]; then runner=(); fi ;;
    *) exit 2 ;;
esac
lean4() { "${LEAN_BIN:-lean}" -DwarningAsError=true "$@"; }
lean4 -o "$tmp/ConstHistory.olean" formal/ConstHistory.lean | tee "$tmp/axioms"
require_nonempty_file "$tmp/axioms" "empty Lean report for ConstHistory"
reports=$(count_matches "^'ConstHistory\." "$tmp/axioms")
[[ $reports -eq 12 ]] || gate_fail "expected 12 ConstHistory axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/axioms";then exit 1;fi
printf 'import ConstHistory\n#eval ConstHistory.rows\n' >"$tmp/rows.lean"
lean4 "$tmp/rows.lean" >"$tmp/rows"
[[ $(wc -l <"$tmp/rows") == 22 ]]
src=$tmp/history.sio
prelude() {
    echo 'fn positive(x:{ n:i64 | n > 0 }) -> i64 { x }
fn main() -> i64 with IO, Mut {'
}
check() {
    local expected=$1 status=0
    rm -f "$tmp/out"
    timeout 30 "$SOUC_BIN" build "$src" "${target[@]}" -o "$tmp/out" >"$tmp/log" 2>&1 || status=$?
    if [[ $expected == E* ]];then
        if ((status>0 && status<124)) && [[ ! -e $tmp/out ]] &&
           [[ $(grep -oE 'error\[E[0-9]+\]' "$tmp/log") == "error[$expected]" ]];then return;fi
    elif ((status==0));then
        timeout 10 "${runner[@]}" "$tmp/out" >"$tmp/actual"
        printf '%s' "$expected" | cmp - "$tmp/actual"
        return
    fi
    tail -20 "$tmp/log" >&2
    exit 1
}
while read -r n value expected;do
    echo "bindings=$n inner=$value expected=$expected"
    {
        prelude
        echo 'let limit:i64 = 5'
        for ((i=0;i<n;i++));do echo "let q$i = 1";done
        echo "let v = { let limit:i64 = $value let more = 3 positive(limit) }"
        echo 'print_int(v + positive(limit)) 0 }'
    } >"$src"
    check "$expected"
done <"$tmp/rows"
common=$(printf 'q%0130d' 1)
for value in 0 7;do
    {
        prelude
        echo "let ${common}a:i64 = $value let ${common}b:i64 = 5"
        echo "print_int(positive(${common}a)) 0 }"
    } >"$src"
    if ((value==0));then check E042;else check 7;fi
done
assignment() {
    echo "body=$1 expected=$2"
    {
        prelude
        echo "var limit:i64 = 5 let z = { $1 1 } print_int(positive(limit)) 0 }"
    } >"$src"
    check "$2"
}
assignment 'limit = 0' E042
assignment 'limit = 0 limit = 7' 7
assignment 'limit = 7 limit = 0' E042
assignment 'var limit:i64 = 3 limit = 0' 5
assignment 'limit = 0 var limit:i64 = 3 limit = 7' E042
assignment 'let inner = { limit = 0 1 }' E042
assignment 'let inner = { var limit:i64 = 3 limit = 0 1 }' 5
denominator() {
    echo "control=$1 expected=$2"
    cat >"$src" <<SIO
fn divide(flag:bool) -> i64 with Mut, Div, Panic {
    var d:i64 = ${3:-0}
    $1
    12 / d
}
fn main() -> i64 with IO, Mut, Div, Panic {
    print_int(divide(${4:-true}))
    0
}
SIO
    check "$2"
}
denominator 'if flag { d = 3 }' 4
denominator 'if flag { d = 0 }' E056
denominator 'while d == 0 { if flag { d = 4 } }' 3
denominator 'if flag { var d:i64 = 1 d = 3 }' E056
denominator 'for i in 0..2 { d = 6 }' 2
denominator 'let k = match flag { true => { d = 2 1 }, false => 0 }' 6
denominator 'if flag { d = 3 } else { d = 0 }' 4 3
denominator 'if flag { d = 7 d = 0 } else { d = 0 }' E056 3
denominator 'if flag { d = 3 } else { d = 6 }' 4
denominator 'if flag { d = 0 } else { return 7 }' E056 3
denominator 'if flag { return 7 } else { d = 0 }' E056 3
denominator 'if flag { d = 3 } else { d = d - 3 }' 4 6
denominator 'if flag { d = 0 } else { d = d - 3 }' E056 3
printf 'import ConstHistory\n#eval ConstHistory.matrix\n' >"$tmp/matrix.lean"
lean4 "$tmp/matrix.lean" >"$tmp/matrix"
[[ $(wc -l <"$tmp/matrix") == 32 ]]
while read -r initial a b flag expected;do
    left=''
    right=''
    if [[ $a != keep ]];then left="d = $a";fi
    if [[ $b != keep ]];then right="d = $b";fi
    echo "initial=$initial then=$a else=$b flag=$flag"
    denominator "if flag { $left } else { $right }" "$expected" "$initial" "$flag"
done <"$tmp/matrix"
# Exercise the checker implementation itself with a controlled global
# lookup. Unknown and absent must remain distinguishable.
{
    sed -n '/^pub struct Name {/,/^}/p; /^pub fn name_eq(/,/^}/p' self-hosted/parser/ast.sio
    sed -n '/^pub enum AssignOp {/,/^}/p; /^pub enum BinaryOp {/,/^}/p' self-hosted/parser/ast.sio
    sed -n '/^pub struct ScopeMark {/,/^}/p' self-hosted/check/borrow.sio
    sed -n '/^pub struct ConstTarget {/,/^}/p; /^pub struct ConstIntBinding {/,/^}/p; /^pub struct ConstIntTable {/,/^}/p; /^pub fn const_int_table_alloc(/,/^}/p' self-hosted/check/defs.sio
    for fn in checker_{push_const_mark,pop_const_mark,const_publish,const_link,const_origin,const_at,const_fact,const_add,const_union,const_live,const_join_targets,const_edges,const_escapes,const_target,const_write,const_int_op_fits,const_result,const_agreement,const_weak,const_step,const_forget_chain,const_update,const_append,const_record,const_assign,const_finish_block,const_resolve,const_snapshot,const_rewind,const_merge_changes,const_merge_if};do
        sed -n -E "/^(pub )?fn $fn\\(/,/^}/p" self-hosted/check/check.sio
    done
    cat <<'SIO'
fn checker_global_const_int(name: Name) -> (bool, i64) with Div { (true, 91) }
fn main() -> i64 with IO, Alloc, Mut, Panic, Div {
    let t = const_int_table_alloc()
    var name = Name { buf: [0; 384], len: 1 }
    name.buf[0] = 97 as i8
    if checker_const_resolve(t,name).1 != 91 { return 1 }
    checker_push_const_mark(t)
    checker_const_record(t,name,0,0)
    if checker_const_resolve(t,name).0 { return 2 }
    let sibling = checker_const_snapshot(t)
    checker_const_assign(sibling,name,1,8)
    if checker_const_resolve(t,name).0 { return 3 }
    checker_push_const_mark(t)
    checker_const_assign(t,name,1,6)
    checker_const_record(t,name,1,7)
    checker_const_assign(t,name,1,9)
    checker_const_finish_block(t,true)
    if checker_const_resolve(t,name).1 != 6 { return 4 }
    checker_pop_const_mark(t)
    if checker_const_resolve(t,name).1 != 91 { return 5 }
    if checker_const_resolve(sibling,name).1 != 8 { return 6 }
    checker_push_const_mark(sibling)
    checker_const_assign(sibling,name,1,8)
    checker_const_finish_block(sibling,false)
    if !checker_const_resolve(sibling,name).0 { return 7 }
    checker_push_const_mark(sibling)
    checker_const_assign(sibling,name,1,0)
    checker_const_finish_block(sibling,false)
    if checker_const_resolve(sibling,name).0 { return 8 }
    let base = checker_const_snapshot(t)
    checker_const_record(t,name,1,3)
    let incoming = checker_const_snapshot(t)
    checker_const_assign(t,name,1,6)
    let left = checker_const_snapshot(t)
    checker_const_rewind(t,incoming)
    checker_const_assign(t,name,1,0)
    checker_const_merge_if(t,incoming,left,true,true)
    if checker_const_resolve(t,name).0 { return 9 }
    checker_const_rewind(t,incoming)
    checker_const_assign(t,name,1,6)
    checker_const_merge_if(t,incoming,left,true,true)
    if checker_const_resolve(t,name).1 != 6 { return 10 }
    checker_const_rewind(t,base)
    if checker_const_resolve(t,name).1 != 91 { return 11 }
    let top:i64 = 9223372036854775807
    let bottom:i64 = (0 - top) - 1
    checker_const_record(t,name,1,top)
    let dest = checker_const_origin(t,name)
    checker_const_update(t,dest,AssignOp::AssignAdd,true,1,1)
    if checker_const_fact(t,dest).0 { return 12 }
    checker_const_write(t,dest,1,bottom)
    checker_const_update(t,dest,AssignOp::AssignDiv,true,1,0-1)
    if checker_const_fact(t,dest).0 { return 13 }
    checker_const_write(t,dest,1,3)
    checker_const_update(t,dest,AssignOp::AssignRem,true,1,0)
    if checker_const_fact(t,dest).0 { return 14 }
    checker_const_write(t,dest,1,top)
    checker_const_update(t,dest,AssignOp::AssignMul,true,1,2)
    if checker_const_fact(t,dest).0 { return 15 }
    checker_const_write(t,dest,1,bottom)
    checker_const_update(t,dest,AssignOp::AssignSub,true,1,1)
    if checker_const_fact(t,dest).0 { return 16 }
    checker_const_write(t,dest,1,7)
    checker_const_update(t,dest,AssignOp::AssignAdd,false,1,3)
    if checker_const_fact(t,dest).0 { return 17 }
    checker_push_const_mark(t)
    checker_const_record(t,name,1,8)
    let inner = checker_const_origin(t,name)
    checker_push_const_mark(t)
    if !checker_const_escapes(t,dest,inner) { return 18 }
    if checker_const_escapes(t,inner,dest) { return 19 }
    if checker_const_escapes(t,inner,inner) { return 20 }
    checker_pop_const_mark(t)
    checker_pop_const_mark(t)
    let a = checker_const_add(None, dest)
    checker_const_record(t,name,1,4)
    let b = checker_const_add(None, checker_const_origin(t,name))
    let both = checker_const_join_targets(a,b)
    let partial = checker_const_join_targets(a,None)
    checker_const_write(t,dest,1,4)
    if checker_const_agreement(t,partial,-1).0 != 0 { return 21 }
    if checker_const_agreement(t,checker_const_union(a,a),-1).1 != 4 { return 22 }
    if checker_const_agreement(t,checker_const_live(both,dest+1),-1).0 != 0 { return 23 }
    checker_const_weak(t,dest,77,AssignOp::AssignEq,true,1,0)
    if checker_const_fact(t,dest).0 { return 24 }
    if checker_const_agreement(t,a,77).0 != 1 { return 25 }
    if checker_const_agreement(t,a,78).0 != 0 { return 26 }
    checker_const_write(t,dest,1,5)
    if checker_const_agreement(t,a,77).1 != 5 { return 27 }
    let saved = checker_const_snapshot(t)
    let fresh = (*t).next_witness
    checker_push_const_mark(t)
    checker_const_link(t,name,0,0,(*t).count,both)
    checker_const_weak(t,dest,fresh,AssignOp::AssignEq,true,1,7)
    checker_const_finish_block(t,true)
    let restored = checker_const_agreement(t,a,fresh)
    if restored.0 != 1 || restored.1 != 7 { return 28 }
    if (*t).next_witness <= fresh { return 29 }
    checker_const_rewind(t,saved)
    if (*t).next_witness <= fresh { return 30 }
    checker_const_link(t,name,0,0,(*t).count,both)
    match checker_const_at(t,checker_const_origin(t,name)) {
        Some(bound) => { if (*bound).witness <= fresh { return 31 } }
        None => { return 32 }
    }
    print_int(42)
    0
}
SIO
} >"$src"
check 42
lean4 -o "$tmp/MutableFacts.olean" formal/MutableFacts.lean | tee "$tmp/axioms"
require_nonempty_file "$tmp/axioms" "empty Lean report for MutableFacts"
reports=$(count_matches "^'MutableFacts\." "$tmp/axioms")
[[ $reports -eq 13 ]] || gate_fail "expected 13 MutableFacts axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/axioms";then exit 1;fi
printf 'import MutableFacts\n#eval MutableFacts.rows\n' >"$tmp/update.lean"
lean4 "$tmp/update.lean" >"$tmp/updates"
[[ $(wc -l <"$tmp/updates") == 14 ]]
mutation() {
    echo "initial=$1 body=$2 expected=$3"
    cat >"$src" <<SIO
fn put(dst:&!i64) with Mut { *dst = 3 }
fn positive(x:{ n:i64 | n > 0 }) -> i64 { x }
fn main() -> i64 with IO, Mut, Panic, Div {
    var den:i64 = $1
    $2
    print_int(${4:-12 / den})
    0
}
SIO
    check "$3"
}
while read -r op rhs expected;do
    mutation 3 "den $op $rhs" "$expected"
    mutation 3 "let r = &!den
    *r $op $rhs" "$expected"
done <"$tmp/updates"
mutation 0 'put(&!den)' 4
mutation 0 'let r = &!den put(r)' 4
mutation 5 'let r = &!den
    *r = 0' E042 'positive(den)'
mutation 5 'let r = &!den
    *r = 0 put(r)' 4
mutation 5 'let r = &!den
    *r = 0 put(r)
    *r = 0' E056
mutation 5 'let r = &!den
    *r = 0 let n = *r' E056
mutation 5 'let r = &!den let q = r
    *q = 0' E056
mutation 5 'let r = &!den
    *r = 2
    *r = den - 2' E056
mutation 5 'let r = &!den let z = { let den:i64 = 3
    *r = 0 positive(den) }' E042 'positive(den)'
mutation 5 'let r = &!den let z = { let den:i64 = 0
    *r = 3 positive(den) }' E042 'positive(den)'
mutation 5 'let r = &!den let z = { let den:i64 = 0
    *r = 3 den }' 3 'positive(den)'
mutation 0 'let r = &den let n = *r' E056
mutation 0 'var other:i64 = 1 put(&!other)' E056
mutation 3 'let r = &!den
    *r = *r - 3' E056
mutation 3 'let r = &!den
    *r = 0' E056 '12 / *r'
mutation 3 'let r = &!den
    *r = 6' 2 '12 / *r'
mutation 3 'let r = &!den let q = r
    *q = *r - 3' E056
mutation 3 'let r = &!den let z = { let den:i64 = 8
    *r = *r - 3 den }' E056
mutation 3 'let r = &!den
    if den == 3 { *r = 0 } else { *r = 0 }' E056
mutation 3 'let r = &!den
    if den == 3 { *r = 6 } else { *r = 0 }' 2
mutation 3 'let r = &!den
    *r = 0 put(r)' 4 '12 / *r'
mutation 5 'var r = &!den let rr = &!r
    **rr = 0' E056
mutation 5 'var r = &!den let rr = &!r
    **rr -= 5' E056 '12 / **rr'
mutation 5 'var r = &!den var rr = &!r let rrr = &!rr
    ***rrr = 3' 4 '12 / ***rrr'
mutation 5 'var other:i64 = 6 var r = &!den
    r = &!other
    *r = 0' E056 '12 / other'
mutation 5 'var other:i64 = 6 var r = &!den
    r = &!other
    *r = 0' 2
mutation 5 'var other:i64 = 6 var r = &!den
    let z = { r = &!other 1 }
    *r = 0' E056 '12 / other'
mutation 5 'var other:i64 = 6 var r = &!den let rr = &!r
    *rr = &!other' E091 'other'
mutation 5 'var other:i64 = 6 var r = &!den
    let q = &!other
    if den == 5 { r = q } else { r = q }
    *r = 0' E056 '12 / other'
mutation 5 'var other:i64 = 6 var r = &!den
    if den == 5 { r = &!other }
    *r = 0' 2
mutation 5 'var other:i64 = 6 var r = &!den
    if den == 5 { r = &!other }
    *r = 3' 4 '12 / other'
mutation 5 'var r = &!den let z = { var other:i64 = 0 r = &!other 1 }' E091 'z'
mutation 5 'var r = &!den let z = { var other:i64 = 0 let q = &!other r = q 1 }' E091 'z'
mutation 5 'var r = &!den let z = { var other:i64 = 0 let inner = { r = &!other 1 } inner }' E091 'z'
mutation 5 'var other:i64 = 6 var r = &!den let z = { let q = &!other r = q 1 }
    *r = 3' 4 '12 / other'
mutation 5 'var other:i64 = 6 var r = &!den
    if den == 5 { r = &!other } else { r = &!other }' E038 'other'
echo MUTABLE_CHAINS_OK
echo MUTABLE_FACTS_OK
lean4 -o "$tmp/PossibleTargets.olean" formal/PossibleTargets.lean | tee "$tmp/axioms"
require_nonempty_file "$tmp/axioms" "empty Lean report for PossibleTargets"
reports=$(count_matches "^'PossibleTargets\." "$tmp/axioms")
[[ $reports -eq 10 ]] || gate_fail "expected 10 PossibleTargets axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/axioms";then exit 1;fi
printf 'import PossibleTargets\n#eval PossibleTargets.rows\n' >"$tmp/alternatives.lean"
lean4 "$tmp/alternatives.lean" >"$tmp/alternatives"
[[ $(wc -l <"$tmp/alternatives") == 16 ]]
alternative() {
    echo "flag=$flag x=$x y=$y value=$v body=$1 result=$2"
    cat >"$src" <<SIO
fn put(dst:&!i64) with Mut { *dst = 3 }
fn choose(flag:bool) -> i64 with IO, Mut, Div, Panic {
    var x:i64 = $x
    var y:i64 = $y
    var r = &!x
    let q = &!y
    ${3:-}
    if flag { r = q }
    $1
}
fn main() -> i64 with IO, Mut, Div, Panic {
    print_int(choose($flag))
    0
}
SIO
    check "$2"
}
while read -r flag x y v a b result;do
    alternative "*r = $v
    x * 10 + y" "$((a*10+b))"
    alternative "*r = $v
    12 / *r" "$result"
    alternative "let a = r
    *r = $v
    12 / *a" "$result"
    alternative "*r = $v
    let a = r
    12 / *a" "$result"
    alternative "let rr = &!r
    **rr = $v
    12 / **rr" "$result"
    alternative "let z = { *r = $v
        1 }
    12 / *r" "$result"
done <"$tmp/alternatives"
flag=true
x=0
y=0
v=3
alternative 'x = 0 y = 0
    *r = 3
    12 / y' 4
alternative 'x = 0 y = 0
    put(r)
    12 / y' 4
alternative 'let alias = r
    *alias = 0
    12 / *alias' E056
alternative '*r = 3
    *r -= 3
    12 / *r' E056
alternative '*r = 0
    y = 3
    12 / *r' 4
alternative '*r = 0
    put(r)
    12 / *r' 4
alternative 'var z:i64 = 0
    *r = 3
    12 / z' E056
flag=true
x=3
y=6
v=0
alternative 'var z:i64 = 9
    if x == 3 { r = &!z }
    *r = 0
    12 / *r' E056
alternative 'var z:i64 = 9
    if x == 3 { r = &!z }
    z = 0
    *r = 3
    12 / z' 4
alternative 'let rr = &!r
    y = 0
    **rr = 3
    12 / y' 4
alternative 'let rr = &!r
    x = 0
    y = 0
    **rr = 0
    12 / **rr' E056
alternative 'x = 0
    y = 0
    12 / *r' E056
alternative 'var z:i64 = 3
    *r = 0
    r = &!z
    12 / *r' 4
alternative 'var z:i64 = 9
    let inner = { var t:i64 = 0 var s = &!t
        if flag { s = &!z }
        r = s
        1 }
    inner' E091
alternative 'let inner = { let x:i64 = 0
        *r = 3
        12 / x }
    inner' E056
alternative 'let inner = { let y:i64 = 0
        *r = 3
        y }
    12 / y' 4
alternative 'let a = r
    *a = 0
    var z:i64 = 3
    r = &!z
    12 / *a' E056
alternative 'let a = r
    *r = 0
    put(a)
    12 / *r' 4
alternative 'let a = r
    *r = 0
    *a = 3
    12 / *r' 4
alternative 'var a = q
    if flag { a = p }
    *r = 0
    12 / *a' 4 "let p = r"
alternative 'let a = r
    let z = { *a = 0
        1 }
    *r += 3
    12 / *a' 4
alternative 'var a = q
    *r = 0
    a = r
    12 / *a' E056
alternative 'let a = r
    *r = 0
    r = q
    12 / *a' E056
alternative 'let a = r
    var rr = &!r
    **rr = 0
    12 / *a' E056
alternative 'var rr = &!r
    *r = 0
    12 / **rr' E056
alternative 'var rr = &!r
    let rrr = &!rr
    ***rrr = 0
    12 / ***rrr' E056
echo POSSIBLE_TARGETS_OK
lean4 -o "$tmp/LoopFacts.olean" formal/LoopFacts.lean | tee "$tmp/axioms"
require_nonempty_file "$tmp/axioms" "empty Lean report for LoopFacts"
reports=$(count_matches "^'LoopFacts\." "$tmp/axioms")
[[ $reports -eq 6 ]] || gate_fail "expected 6 LoopFacts axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/axioms";then exit 1;fi
printf 'import LoopFacts\n#eval LoopFacts.rows\n' >"$tmp/loop.lean"
lean4 "$tmp/loop.lean" >"$tmp/loop"
[[ $(wc -l <"$tmp/loop") == 36 ]]
loop_case() {
    echo "loop initial=$initial body=$1 result=$2"
    cat >"$src" <<SIO
fn put(dst:&!i64) with Mut { *dst = 3 }
fn main() -> i64 with IO, Mut, Div, Panic {
    var d:i64 = $initial
    var i:i64 = 0
    $1
    0
}
SIO
    check "$2"
}
while read -r initial value trips last verdict; do
    for place in d '*r';do
        setup=''
        if [[ $place == '*r' ]];then setup='let r = &!d';fi
        probe=''
        expected=$last
        if [[ $verdict == E056 ]];then
            probe="print_int(12 / $place)"
            expected=E056
        elif ((value>0));then
            probe="if i > 0 { print_int(12 / $place) }"
            for ((i=1;i<trips;i++));do expected="$((12/value))$expected";done
        fi
        loop_case "$setup
    while i < $trips {
        $probe
        $place = $value
        i += 1
    }
    print_int($place)" "$expected"
    done
done <"$tmp/loop"
initial=0
loop_case 'for j in 0..2 {
        if j > 0 { print_int(12 / d) }
        d = 3
    }' 4
loop_case 'loop {
        if i > 0 { print_int(12 / d) break }
        d = 3
        i += 1
    }' 4
loop_case 'while i < 2 {
        if i > 0 { print_int(12 / d) }
        put(&!d)
        i += 1
    }' 4
loop_case 'while i < 2 {
        var d:i64 = 4
        d = 3
        i += 1
    }
    print_int(12 / d)' E056
loop_case 'while i < 2 {
        print_int(12 / d)
        i += 1
    }' E056
loop_case 'while i < 2 {
        d = 0
        print_int(12 / d)
        d = 3
        i += 1
    }' E056
loop_case 'while i < 2 {
        if i > 0 { print_int(12 / d) }
        let r = &!d
        *r = 3
        i += 1
    }' 4
loop_case 'var x:i64 = 6
    var y:i64 = 6
    var a = &!x
    var b = &!y
    let c = &!d
    while i < 4 {
        if i == 3 { print_int(12 / d) }
        *a = 3
        a = b
        b = c
        i += 1
    }' 4
# The stores precede the copies. The final destination reaches the first
# pointer by crossing one back edge per copy.
for links in 1 4 9;do
    chain=''
    shifts=''
    for ((j=0;j<links;j++));do
        chain+="var x$j:i64 = 6
    var a$j = &!x$j
    "
        shifts+="a$j = a$((j+1))
        "
    done
    loop_case "${chain}let a$links = &!d
    while i < $((links+2)) {
        if i == $((links+1)) { print_int(12 / d) }
        *a0 = 3
        ${shifts}i += 1
    }" 4
done
loop_case 'var r = &!d
    let rr = &!r
    while i < 2 {
        if i > 0 { print_int(12 / d) }
        put(*rr)
        i += 1
    }' 4
loop_case 'var r = &!d
    var rr = &!r
    let rrr = &!rr
    while i < 2 {
        if i > 0 { print_int(12 / d) }
        put(**rrr)
        i += 1
    }' 4
loop_case 'let r = &!d
    while i < 2 {
        print_int(*r)
        print_int(12 / *r)
        i += 1
    }' E056
echo LOOP_FACTS_OK
echo CONST_HISTORY_OK
