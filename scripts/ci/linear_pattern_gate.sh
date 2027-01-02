#!/usr/bin/env bash
# ADR-009. Test metadata before transferring a live acquisition.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/gate_assert.sh
source scripts/lib/classify_compile.sh
gate_name linear_pattern
source scripts/lib/resolve_souc.sh
sounio_require_souc
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export LEAN_PATH="$tmp"
lean4() { "${LEAN_BIN:-lean}" -DwarningAsError=true "$@"; }
version=$(sed 's/.*:v//' formal/lean-toolchain)
[[ $(lean4 --version) == "Lean (version $version,"* ]]
lean4 -o "$tmp/LinearEvidencePattern.olean" formal/LinearEvidencePattern.lean | tee "$tmp/audit"
require_nonempty_file "$tmp/audit" "empty Lean report for LinearEvidencePattern"
reports=$(count_matches "^'LinearEvidencePattern\." "$tmp/audit")
[[ $reports -eq 23 ]] || gate_fail "expected 23 LinearEvidencePattern axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/audit";then exit 1;fi
printf 'import LinearEvidencePattern\n#eval LinearEvidencePattern.rows\n' >"$tmp/rows.lean"
lean4 "$tmp/rows.lean" >"$tmp/reference"
target=()
runner=()
case ${1:---native} in
    --native) ;;
    --arm64) target=(--target aarch64-linux)
        if [[ $(uname -m) != aarch64 ]];then runner=(qemu-aarch64);fi ;;
    *) exit 2 ;;
esac
src=examples/epistemic/parallel_evidence/pattern.sio
file=$tmp/client.sio
build() {
    rm -f "$tmp/main"
    "$SOUC_BIN" build "$file" "${target[@]}" -o "$tmp/main" >"$tmp/log" 2>&1
}
reject() {
    local rc=0
    build || rc=$?
    if [[ $rc != 1 ]] || ! sounio_expect_refusal "$rc" "$tmp/log" "$tmp/main" "$1"; then
        cat "$file" "$tmp/log"
        echo "expected $1" >&2
        exit 1
    fi
}
check() {
    build || { cat "$file" "$tmp/log";exit 1; }
    timeout 12 "${runner[@]}" "$tmp/main" >"$tmp/got"
    printf '%s\n' "$1" | cmp - "$tmp/got"
}
cp "$src" "$file"
check '108 308 208 302'
# A primitive owner can move to a binder but has no visible fields.
sed '/^fn route/,$d' "$src" >"$tmp/opaque"
cat >>"$tmp/opaque" <<'SIO'
fn run(i:i64) -> i64 with Epistemic {
    let a = try_evidence(42,rate,16,i)
    match a { v => resolve_evidence(v,good,bad) }
}
fn main() -> i64 with Epistemic, IO {
    print_int(run(2)) print(" ") print_int(run(0)) print("\n")
    0
}
SIO
cp "$tmp/opaque" "$file"
check '8 2'
for pat in '0' 'true' '(x,y)' 'Packet { ready:r, .. }';do
    sed "s/v => resolve_evidence(v,good,bad)/$pat => 42/" "$tmp/opaque" >"$file"
    reject E478
    sed "s/{ failure_code(e) }/{ match e { $pat => 42 } }/" "$tmp/opaque" >"$file"
    reject E478
done
sed 's/v => resolve_evidence/v if false => resolve_evidence/' "$tmp/opaque" >"$file"
reject E477
sed 's/match a { v => resolve_evidence(v,good,bad) }/let (x,y) = a\n    42/' "$tmp/opaque" >"$file"
reject E478
echo 'Opaque acquisitions and failures transferred only through whole-value bindings'
sed '/^fn route/,/^}/c\fn route(p:Packet, allow:bool) -> i64 with Epistemic {\n    let Packet { sample:Sample { attempt:t, seq:i }, ready:r } = p\n    resolve_evidence(t,good,bad) + i\n}' "$src" >"$tmp/let"
cp "$tmp/let" "$file"
check '10 10 10 2'
sed 's/sample:Sample {/sample:Sample::Missing {/' "$tmp/let" >"$file"
reject E478
sed 's/let Packet {/let Packet::Missing {/' "$tmp/let" >"$file"
reject E478
sed 's/sample:Sample {/sample:Sample::Missing {/' "$src" >"$file"
reject E478
# Field binders are local even when a constant has the same name.
sed '1i const LAST: i64 = 11
s/attempt:c, \.\./attempt:c, seq:LAST/' "$src" >"$file"
check '108 308 208 302'
# A copyable selector cannot fabricate a linear result on a miss.
sed '/^fn route/,$d' "$src" >"$tmp/miss"
cat >>"$tmp/miss" <<'SIO'
struct Tag { ok:bool }
fn main() -> i64 with Epistemic {
    let t = Tag { ok:false }
    let a = match t { Tag { ok:true } => try_evidence(42,rate,16,2) }
    resolve_evidence(a,good,bad)
}
SIO
cp "$tmp/miss" "$file"
reject E477
sed 's/match t { Tag { ok:true }/match t.ok { true/' "$tmp/miss" >"$file"
reject E477
# Inline and named references must test the same fields on both paths.
cat >"$tmp/inline" <<'SIO'
struct Packet { n:i64, ready:bool }
fn test(flag:bool) -> i64 {
    let packet = Packet { n:42, ready:flag }
    match &packet { Packet { ready:true, n:i } => i, _ => 7 }
}
fn main() -> i64 with IO {
    print_int(test(true)) print(" ") print_int(test(false)) print("\n")
    0
}
SIO
cp "$tmp/inline" "$file"
check '42 7'
sed 's/match \&packet/let b = \&packet\n    match b/' "$tmp/inline" >"$file"
check '42 7'
sed 's/let packet/var packet/;s/match \&packet/match \&!packet/' "$tmp/inline" >"$file"
check '42 7'
echo 'Linear results, field shadowing, constructor paths and record borrows passed'
# A scalar reference tests its pointee and keeps the same coverage obligation.
sed 's/let a = match t { Tag { ok:true }/let flag = false\n    let b = \&flag\n    let a = match b { true/' "$tmp/miss" >"$file"
reject E477
sed 's/let a = match t { Tag { ok:true }/var flag = false\n    let b = \&!flag\n    let a = match b { true/' "$tmp/miss" >"$file"
reject E477
cat >"$file" <<'SIO'
fn test(b:&bool) -> i64 { match b { true => 3, false => 7 } }
fn main() -> i64 with IO {
    let a = false
    let b = true
    print_int(test(&a)) print(" ") print_int(test(&b)) print("\n")
    0
}
SIO
check '7 3'
sed 's/true => 3, false => 7/true | false => 42, _ => 7/' "$file" >"$tmp/or"
cp "$tmp/or" "$file"
check '42 42'
sed 's/seq:i }/seq:2 }/' "$tmp/let" >"$file"
reject E478
sed 's/sample:Sample {/sample:Packet {/' "$tmp/let" >"$file"
reject E478
sed '/attempt:c/d' "$src" >"$file"
reject E477
sed 's/ready:true } if/ready:1 } if/' "$src" >"$file"
reject E478
sed 's/attempt:a, seq:2/attempt:a, seq:true/' "$src" >"$file"
reject E478
sed 's/attempt:a, seq:2/attempt:a, seq:2, seq:2/' "$src" >"$file"
reject E478
# A guard may not consume an owner, even when the arm body does not use it.
sed 's/if allow => 100 + resolve_evidence(a,good,bad)/if resolve_evidence(a,good,bad) > 0 => 100/' "$src" >"$file"
reject E039
echo 'Nested match, failed guard, recovery and destructuring passed'
sed 's/if allow =>/if 7 =>/' "$src" >"$file"
reject E006
sed 's/attempt:a, seq:2/attempt:a, unknown:2/' "$src" >"$file"
reject E012
sed 's/attempt:a, seq:2/attempt:a, attempt:d, seq:2/' "$src" >"$file"
reject E039
sed 's/attempt:a, seq:2/attempt:_, seq:2/;s/100 + resolve_evidence(a,good,bad)/100/' "$src" >"$file"
reject E040

# A missed arm leaves a different outer state from a consuming arm.
cat >"$file" <<'SIO'
linear struct Resource { n:i64 }
struct Tag { ok:bool }
fn take(r:Resource) -> i64 { r.n }
fn run(t:Tag) -> i64 {
    let r = Resource { n:42 }
    match t { Tag { ok:true } => take(r) }
}
fn main() -> i64 with IO { print_int(run(Tag { ok:false })) 0 }
SIO
reject E040
# Complementary Boolean tests must be unguarded, on the same nested
# field, and free of further constraints.
cat >"$tmp/bools" <<'SIO'
linear struct Resource { n:i64 }
linear struct Inner { flag:bool, r:Resource }
linear struct Outer { flag:bool, inner:Inner }
fn take(r:Resource) -> i64 { r.n }
fn route(o:Outer) -> i64 {
    match o {
        Outer { inner:Inner { r:x, flag:true }, .. } => 10 + take(x),
        Outer { inner:Inner { flag:false, r:y }, .. } => 20 + take(y),
    }
}
fn run(b:bool) -> i64 {
    let r = Resource { n:3 }
    let inner = Inner { flag:b, r:r }
    route(Outer { flag:false, inner:inner })
}
fn main() -> i64 with IO {
    print_int(run(true)) print(" ") print_int(run(false)) print("\n")
    0
}
SIO
cp "$tmp/bools" "$file"
check '13 23'
sed 's/flag:false, r:y }, ../r:y, .. }, flag:false/' "$tmp/bools" >"$file"
reject E477
sed 's/flag:false, r:y }, ../flag:false, r:y }, flag:false/' "$tmp/bools" >"$file"
reject E477
sed 's/=> 20/if true => 20/' "$tmp/bools" >"$file"
reject E477
# A failed field test skips a side-effecting guard. A failed guard
# leaves an outer scalar of the same name visible to the next arm.
sed 's/fn route(p:Packet, allow:bool) -> i64 with Epistemic {/fn seen(b:bool) -> bool with IO { print("g") b }\nfn route(p:Packet, allow:bool) -> i64 with Epistemic, IO {\n    let a = 300/;s/if allow =>/if seen(allow) =>/;s/300 + resolve/a + resolve/;s/allow:bool) -> i64 with Epistemic {/allow:bool) -> i64 with Epistemic, IO {/' "$src" >"$file"
check 'g108 g308 208 302'
sed -n '1p;4,5p' "$src" >"$tmp/base"
cat >>"$tmp/base" <<'SIO'
linear struct Pair { x: EvidenceAttempt<rate,S42>, y: EvidenceAttempt<rate,S42> }
linear struct Batch { p: Pair, z: EvidenceAttempt<rate,S42>, id: i64 }
fn take(t:EvidenceAttempt<rate,S42>) -> i64 with Epistemic { resolve_evidence(t,good,bad) }
fn score(b:Batch) -> i64 with Epistemic {
    match b {
SIO
cat >"$tmp/end" <<'SIO'
        Batch { p:Pair { x:a, y:b }, z:c, .. } => take(c)*100 + take(b)*10 + take(a),
    }
}
fn run(i:i64) -> i64 with Epistemic {
    let x = try_evidence(42,rate,2,1)
    let y = try_evidence(42,rate,4,1)
    let z = try_evidence(42,rate,6,1)
    score(Batch { p:Pair { x:x, y:y }, z:z, id:i })
}
fn main() -> i64 with IO, Epistemic {
    print_int(run(1)) print(" ") print_int(run(0)) print("\n")
    0
}
SIO
names=(a b c)
{
    sed '/^    match b/,$d' "$tmp/base"
    echo '    let Batch { p:Pair { x:a, y:t }, z:c, id:i } = b'
    echo '    take(a)*100 + take(t)*10 + take(c) + i'
    sed -n '/^}/,$p' "$tmp/end"
} >"$tmp/split"
cp "$tmp/split" "$file"
check '247 246'
sed 's/y:t/../;s/take(t)/0/' "$tmp/split" >"$file"
reject E040
yes=0
no=0
while read -r i j k expected;do
    {
        cat "$tmp/base"
        echo "        Batch { p:Pair { x:a, y:b }, z:c, id:1 } => take(${names[i]})*100 + take(${names[j]})*10 + take(${names[k]}),"
        cat "$tmp/end"
    } >"$file"
    if ((expected));then
        check "$expected 642"
        yes=$((yes+1))
    else
        reject E039
        no=$((no+1))
    fi
done <"$tmp/reference"
[[ $yes == 6 && $no == 21 ]]
# Nested patterns respect module visibility at each field.
cat >"$tmp/items.sio" <<'SIO'
pub linear struct Item { pub id:i64 }
pub linear struct Case { pub ticket:Item, pub flag:bool }
pub fn issue(i:i64) -> Case {
    Case { ticket: Item { id:i }, flag:i == 3 }
}
SIO
cat >"$file" <<'SIO'
use items::*
fn run(r:Case) -> i64 {
    match r {
        Case { flag:true, ticket:Item { id:i } } => i+10,
        Case { ticket:Item { id:j }, flag:false } => j+20,
    }
}
fn main() -> i64 with IO {
    print_int(run(issue(3))) print(" ") print_int(run(issue(9))) print("\n")
    0
}
SIO
check '13 29'
sed -i 's/pub id/id/' "$tmp/items.sio"
reject E259
# An intervening guard can mutate the field before its next test.
cat >"$file" <<'SIO'
struct Tag { ok:bool }
linear struct Resource { n:i64 }
fn take(r:Resource) -> i64 { r.n }
fn main() -> i64 with Mut {
    var t = Tag { ok:false }
    let r = Resource { n:3 }
    match t {
        Tag { ok:true } => take(r),
        Tag { ok:false } if { t.ok = true; false } => take(r),
        Tag { ok:false } => take(r),
    }
}
SIO
reject E040
cat >"$file" <<'SIO'
const A:i64 = 1
linear struct Resource { n:i64 }
fn run(A:Resource) -> i64 { match A { A => A.n } }
fn main() -> i64 with IO { print_int(run(Resource { n:7 })) print("\n") 0 }
SIO
check 7
sed 's/match t { Tag { ok:true }/match (false,0) { (true,_)/' "$tmp/miss" >"$file"
reject E477
sed 's/match t { Tag { ok:true }/match (false,0) { (flag,i)/;s/main() -> i64 with Epistemic/main() -> i64 with Epistemic, IO/;s/^    resolve_evidence(a,good,bad)$/    print_int(resolve_evidence(a,good,bad)) print("\\n") 0/' "$tmp/miss" >"$file"
check 8
cat >"$file" <<'SIO'
struct S { n:i64 }
fn main() -> i64 { match 0 { S { n:0 } => 1, _ => 2 } }
SIO
reject E478
sed 's/seq:i }/seq:i, missing:_ }/' "$tmp/let" >"$file"
reject E012
cat >"$file" <<'SIO'
struct Pair<T> { first:T, second:T }
fn sum(p:Pair<i64>) -> i64 {
    let Pair { first:x, second:y } = p
    x+y
}
fn select(p:Pair<i64>) -> i64 {
    match p { Pair { first:x, second:y } => 10*x+y }
}
fn main() -> i64 with IO {
    let p:Pair<i64> = Pair { first:3, second:4 }
    print_int(sum(p)) print(" ") print_int(select(p)) print("\n")
    0
}
SIO
check '7 34'
# Non-integer selectors and standard sums still require a result on every path.
for selector in '1.0' "'a'";do
    sed "s/match t { Tag { ok:true }/match $selector { _ if false/" "$tmp/miss" >"$file"
    reject E477
done
sed 's/match t { Tag { ok:true }/match Some(1) { Some(x)/' "$tmp/miss" >"$file"
reject E477
cat >"$file" <<'SIO'
struct Inner { n:i64 }
struct Wrap<T> { value:T }
fn test(p:Wrap<Inner>) -> i64 {
    match p { Wrap { value:Inner { n:x } } => x }
}
fn main() -> i64 with IO {
    let w:Wrap<Inner> = Wrap { value:Inner { n:17 } }
    print_int(test(w)) print("\n") 0
}
SIO
check 17
# The epistemic builtins must use the same pattern checker as ordinary blocks.
cat >"$tmp/lift" <<'SIO'
struct Other { n:i64 }
struct Inner { n:i64 }
struct Outer { f:Inner }
fn main() -> i64 with Epistemic {
    let c = lift_knowledge({
        let o = Outer { f:Inner { n:2 } }
        let Outer { f:Other { n:x } } = o
        measure(x, uncertainty: 0.0)
    })
    0
}
SIO
sed 's/lift_knowledge/deferral_reason/' "$tmp/lift" >"$file"
reject E478
cp "$tmp/lift" "$file"
reject E478
sed 's/let Outer { f:Other { n:x } } = o/let x = match o { Outer { f:Inner { n:v } } if 7 => v, _ => 2 }/' "$tmp/lift" >"$file"
reject E006
cat >"$file" <<'SIO'
type M1 = Model<i64, i64>
models DefaultModels = [M1]
policy DefaultPolicy for i64 level Stable scope InDistribution {}
SIO
sed 's/let c = lift_knowledge({/let c:Contest<i64,DefaultModels,DefaultPolicy> = contest [M1] on {/;s/measure(x, uncertainty: 0.0)/x/;s/^    })/    }/' "$tmp/lift" >>"$file"
reject E478
# Qualified record names must resolve to the module that declares the type.
cat >"$tmp/items.sio" <<'SIO'
pub struct Item { pub id:i64, secret:i64 }
pub fn issue(n:i64) -> Item { Item { id:n, secret:2 } }
SIO
cat >"$tmp/qualified" <<'SIO'
use items::*
fn main() -> i64 with IO {
    let items::Item { id:i, .. } = issue(3)
    print_int(i) print("\n") 0
}
SIO
cp "$tmp/qualified" "$file"
check 3
sed 's/items::Item/other::Item/' "$tmp/qualified" >"$file"
reject E478
sed 's/items::Item { id:i, ../Item { id:i, secret:_/' "$tmp/qualified" >"$file"
reject E259
echo 'Tuple coverage, guard mutation, generic records, imports and epistemic blocks passed'
# Lower projections from their checked field types, including generic
# instantiations and the slot indirection of a borrowed record.
cat >"$file" <<'SIO'
struct Inner<T> { n:T }
struct Outer { inner:Inner<f64> }
fn test(p:Outer) -> i64 {
    match p { Outer { inner:Inner { n:x } } => (x+x) as i64 }
}
fn main() -> i64 with IO {
    let i:Inner<f64> = Inner { n:3.5 }
    let w = Outer { inner:i }
    print_int(test(w)) print("\n") 0
}
SIO
check 7
cat >"$file" <<'SIO'
struct Inner { n:i64 }
struct Outer { inner:&Inner }
fn test(p:Outer) -> i64 {
    match p { Outer { inner:Inner { n:x } } => x }
}
fn main() -> i64 with IO {
    let i = Inner { n:7 }
    let w = Outer { inner:&i }
    print_int(test(w)) print("\n") 0
}
SIO
check 7
cat >"$file" <<'SIO'
enum E { A { n:i64 }, B { n:i64 } }
struct A { n:i64 }
struct Holder { e:E }
fn test(h:Holder) -> i64 {
    match h { Holder { e:E::A { n:x } } => x, _ => 7 }
}
fn main() -> i64 with IO {
    let h = Holder { e:E::B { n:42 } }
    print_int(test(h)) print("\n") 0
}
SIO
reject E478
cat >"$file" <<'SIO'
struct Tag { ok:bool }
linear struct Resource { n:i64 }
fn take(r:Resource) -> i64 { r.n }
fn main() -> i64 with Mut {
    var t = false
    let r = Resource { n:3 }
    match t {
      true => take(r),
      false if { t = true; false } => take(r),
      false => take(r),
    }
}
SIO
reject E040
cat >"$file" <<'SIO'
struct Other { n:i64 }
struct Inner { n:i64 }
struct Outer { f:Inner }
fn main() -> i64 with Epistemic {
    let c = deferral_reason({
        let o = Outer { f:Inner { n:2 } }
        let x = match o { Outer { f:Other { n:v } } => v }
        measure(x, uncertainty: 0.0)
    })
    0
}
SIO
reject E478
cat >"$file" <<'SIO'
use items::*
struct Outer { f:Item }
fn bad(d:Deferred<i64>) -> i64 with Epistemic {
    let c = deferral_reason({
        let o = Outer { f:issue(3) }
        let x = match o { Outer { f:Item { secret:n, .. } } => n }
        d
    })
    0
}
fn main() -> i64 { 0 }
SIO
reject E259
cat >"$file" <<'SIO'
struct P { flag:&bool }
fn pick(p:P) -> i64 {
    match p { P { flag:x } => match x { true => 3, false => 7 } }
}
fn main() -> i64 with IO {
    let a = false
    print_int(pick(P { flag:&a })) print("\n") 0
}
SIO
check 7
cat >"$file" <<'SIO'
const A:i64 = 1
fn rate(x:i64,y:i64) -> i64 { x/y }
enum Tag { A, B }
linear struct Resource { n:i64 }
fn bad(r:EvidenceAttempt<rate,S42>,d:Deferred<i64>) -> i64 with Epistemic {
    let c = deferral_reason({
        let i = match r { A => 42 }
        d
    })
    0
}
fn main() -> i64 { 0 }
SIO
reject E478
cat >"$file" <<'SIO'
enum Tag { A, B }
linear struct Resource { n:i64 }
fn bad(d:Deferred<i64>) -> i64 with Epistemic {
    let c = deferral_reason({
        let r = match Tag::B { Tag::A => Resource { n:42 } }
        let i = r.n
        d
    })
    0
}
fn main() -> i64 { 0 }
SIO
reject E280
cat >"$file" <<'SIO'
enum Tag { A, B }
linear struct Resource { n:i64 }
fn bad(d:Deferred<i64>) -> i64 with Epistemic {
    let c = deferral_reason({
        let r = Resource { n:42 }
        let i = match r { (x,) => 42 }
        d
    })
    0
}
fn main() -> i64 { 0 }
SIO
reject E478
# Competing field offsets must not determine the layout of a match result.
cat >"$tmp/layout" <<'SIO'
struct Value { pad:i64, n:i64 }
struct One { n:i64 }
struct Two { n:i64 }
struct Holder { value:Value }
fn test(p:Holder) -> i64 {
    let v = match p { Holder { value:x } => x }
    v.n
}
fn main() -> i64 with IO {
    let h = Holder { value:Value { pad:13, n:42 } }
    print_int(test(h)) print("\n") 0
}
SIO
for binding in let var; do
    sed "s/let v = match/$binding v = match/" "$tmp/layout" >"$file"
    check 42
done
sed '/let v = match/s/= \(match.*\)/= { \1 }/' "$tmp/layout" >"$file"
check 42
sed '/let v = match/s/let v = \(.*\)/(\1).n/; /^    v.n/d' "$tmp/layout" >"$file"
check 42
cat >"$file" <<'SIO'
struct Value { pad:i64, n:i64 }
struct One { n:i64 }
struct Two { n:i64 }
struct Wrap<T> { payload:T }
struct Holder { wrap:Wrap<Value> }
fn test(p:Holder) -> i64 {
    match p { Holder { wrap:Wrap { payload:x } } => x.n }
}
fn main() -> i64 with IO {
    let h = Holder { wrap:Wrap { payload:Value { pad:13, n:42 } } }
    print_int(test(h)) print("\n") 0
}
SIO
check 42
cat >"$tmp/refresult" <<'SIO'
struct P { flag:&bool }
fn pick(p:P) -> i64 {
    let v = match p { P { flag:x } => x }
    match v { true => 3, false => 7 }
}
fn main() -> i64 with IO {
    let a = false
    print_int(pick(P { flag:&a })) print("\n") 0
}
SIO
cp "$tmp/refresult" "$file"
check 7
sed '/let v = match/s/= \(match.*\)/= { \1 }/' "$tmp/refresult" >"$file"
check 7
# A synthetic Deferred parameter has no recorded certificate. Only the
# unrelated deferral error should remain after the valid destructure.
cat >"$tmp/generic" <<'SIO'
struct Pair<T> { first:T, second:T }
fn bad(d:Deferred<i64>) -> i64 with Epistemic {
    let c = deferral_reason({
        let p:Pair<i64> = Pair { first:3, second:4 }
        let Pair { first:x, second:y } = p
        d
    })
    0
}
fn main() -> i64 { 0 }
SIO
cp "$tmp/generic" "$file"
reject E101
if grep -q 'E478' "$tmp/log"; then cat "$tmp/log"; exit 1; fi
sed 's/let Pair {/let Wrong {/' "$tmp/generic" >"$file"
reject E478
cat >"$file" <<'SIO'
linear struct Resource { n:i64 }
fn bad(r:(Resource,Resource)) -> i64 {
    match r { true => 1, false => 2 }
}
fn main() -> i64 { 0 }
SIO
reject E478
cat >"$file" <<'SIO'
const A:i64 = 1
fn rate(x:i64,y:i64) -> i64 { x/y }
enum Tag { A, B }
linear struct Resource { n:i64 }
fn bad(r:&EvidenceAttempt<rate,S42>,d:Deferred<i64>) -> i64 with Epistemic {
    let c = deferral_reason({
        let i = match r { A => 42 }
        d
    })
    0
}
fn main() -> i64 { 0 }
SIO
reject E478
cat >"$file" <<'SIO'
fn main() -> i64 with IO {
    let flag = false
    let v = match &flag { x => match x { true => 3, false => 7 } }
    print_int(v) print("\n") 0
}
SIO
check 7
cat >"$file" <<'SIO'
linear struct Resource { n:i64 }
fn consume(r:Resource) -> i64 { r.n }
fn main() -> i64 {
    let r = Resource { n:42 }
    let f = || -> i64 { consume(r) }
    match f { true => 1, false => 2 }
}
SIO
reject E478
cat >"$file" <<'SIO'
linear struct Resource { n:i64 }
fn acquire() -> Resource { Resource { n:42 } }
fn main() -> i64 with Mut {
    var t:Option<i64> = None
    let r = match t {
        Some(x) => acquire(),
        None if { t = Some(1); false } => acquire(),
        None => acquire(),
    }
    r.n
}
SIO
reject E477
cat >"$file" <<'SIO'
enum Tag { A, B }
linear struct Resource { n:i64 }
fn acquire() -> Resource { Resource { n:42 } }
fn main() -> i64 with Mut {
    var t:Tag = Tag::B
    let r = match t {
        Tag::A => acquire(),
        Tag::B if { t = Tag::A; false } => acquire(),
        Tag::B => acquire(),
    }
    r.n
}
SIO
reject E280
cat >"$file" <<'SIO'
struct Payload<T> { n:T }
struct Wrap<T> { p:Payload<T> }
fn get<T>(w:Wrap<T>) -> T {
    match w { Wrap { p:Payload { n:x } } => x }
}
fn main() -> i64 with IO {
    let a:Payload<f64> = Payload { n:3.5 }
    let b:Payload<i64> = Payload { n:42 }
    let p:Wrap<f64> = Wrap::<f64> { p:a }
    let q:Wrap<i64> = Wrap::<i64> { p:b }
    let v = get::<f64>(p)
    print_int((v * 10.0) as i64) print(" ") print_int(get::<i64>(q)) print("\n") 0
}
SIO
check '35 42'
# Reverse the specialization order without changing the expected result.
sed -i 's/print_int(get::<i64>(q))/print_int(first)/;s/let v = get::<f64>(p)/let first = get::<i64>(q) let v = get::<f64>(p)/' "$file"
check '35 42'
cat >"$file" <<'SIO'
struct S { n:f64 }
fn f(p:S) -> f64 {
    let y = match p { S { n:x } => x }
    y + 1.0
}
fn main() -> i64 with IO {
    print_int((f(S { n:3.5 }) * 10.0) as i64) print("\n") 0
}
SIO
check '45'
cat >"$file" <<'SIO'
struct P { flag:&bool }
fn pick(p:P) -> i64 {
    match p.flag { true => 3, false => 7 }
}
fn main() -> i64 with IO {
    let a = false
    print_int(pick(P { flag:&a })) print("\n") 0
}
SIO
check '7'
cat >"$tmp/items.sio" <<'SIO'
pub struct P { pub flag:&bool }
pub fn pick<T>(p:P, x:T) -> i64 {
    let v = match p { P { flag:y } => y }
    match v { true => 3, false => 7 }
}
SIO
cat >"$file" <<'SIO'
use items::{P, pick}
fn main() -> i64 with IO {
    let a = false
    let p = P { flag:&a }
    print_int(pick::<i64>(p,1)) print("\n") 0
}
SIO
check '7'
cat >"$file" <<'SIO'
struct Inner { pad:i64, flag:&bool }
struct Outer { inner:&Inner }
fn pick(p:Outer) -> i64 {
    let Outer { inner:Inner { flag:x, .. } } = p
    match x { true => 3, false => 7 }
}
fn main() -> i64 with IO {
    let a = false
    let i = Inner { pad:13, flag:&a }
    print_int(pick(Outer { inner:&i })) print("\n") 0
}
SIO
check 7
cat >"$file" <<'SIO'
struct P { flag:&bool }
fn pick(p:P) -> i64 {
    let P { flag:x } = p
    match x { true => 3, false => 7 }
}
fn main() -> i64 with IO {
    let a = false
    print_int(pick(P { flag:&a })) print("\n") 0
}
SIO
check 7
cat >"$file" <<'SIO'
struct Wrap<T> { payload:T }
fn pick<T>(p:Wrap<T>) -> i64 {
    match p { Wrap { payload:x } => match x { true => 3, false => 7 } }
}
fn main() -> i64 with IO {
    let a = false
    let p:Wrap<&bool> = Wrap { payload:&a }
    print_int(pick::<&bool>(p)) print("\n") 0
}
SIO
check 7
cat >"$file" <<'SIO'
struct Value { pad:i64, n:i64 }
struct One { n:i64 }
struct Two { n:i64 }
struct Holder { value:&Value }
fn test(p:Holder) -> i64 {
    (match p { Holder { value:x } => x }).n
}
fn main() -> i64 with IO {
    let a = Value { pad:13, n:42 }
    let h = Holder { value:&a }
    print_int(test(h)) print("\n") 0
}
SIO
check 42
cat >"$file" <<'SIO'
struct S { values:[f64;2] }
fn f(s:S) -> f64 {
    let a = match s { S { values:x } => x }
    a[0] * 2.0
}
fn main() -> i64 with IO {
    print_int(f(S { values:[3.5,2.0] }) as i64) print("\n") 0
}
SIO
check 7
cat >"$file" <<'SIO'
struct Inner { pad:i64, flag:&f64 }
struct Outer { inner:&Inner }
fn pick(p:Outer) -> i64 {
    let Outer { inner:Inner { flag:x, .. } } = p
    ((*x + 1.0) * 10.0) as i64
}
fn main() -> i64 with IO {
    let a = 3.5
    let i = Inner { pad:13, flag:&a }
    print_int(pick(Outer { inner:&i })) print("\n") 0
}
SIO
check 45
cat >"$file" <<'SIO'
struct Inner { pad:i64, flag:&f64 }
struct Outer { inner:&Inner }
fn pick(p:Outer) -> i64 {
    match p { Outer { inner:Inner { flag:x, .. } } => ((*x + 1.0) * 10.0) as i64 }
}
fn main() -> i64 with IO {
    let a = 3.5
    let i = Inner { pad:13, flag:&a }
    print_int(pick(Outer { inner:&i })) print("\n") 0
}
SIO
check 45
cat >"$file" <<'SIO'
struct Value { pad:i64, n:i64 }
struct One { n:i64 }
struct Two { n:i64 }
struct Holder { value:&Value }
fn test(p:Holder) -> i64 {
    ({ match p { Holder { value:x } => x } }).n
}
fn main() -> i64 with IO {
    let a = Value { pad:13, n:42 }
    let h = Holder { value:&a }
    print_int(test(h)) print("\n") 0
}
SIO
check '42'
cat >"$file" <<'SIO'
struct Inner { pad:i64, flag:&f64 }
struct Outer { inner:&Inner }
fn pick(p:Outer) -> i64 {
    let r = match p { Outer { inner:Inner { flag:x, .. } } => x }
    ((*r + 1.0) * 10.0) as i64
}
fn main() -> i64 with IO {
    let a = 3.5
    let i = Inner { pad:13, flag:&a }
    print_int(pick(Outer { inner:&i })) print("\n") 0
}
SIO
check '45'
cat >"$file" <<'SIO'
struct S { values:[f64;2] }
fn f(s:S) -> f64 {
    let t = match s { S { values:x } => (x,0) }
    t.0[0] * 2.0
}
fn main() -> i64 with IO {
    print_int(f(S { values:[3.5,2.0] }) as i64) print("\n") 0
}
SIO
check '7'
cat >"$file" <<'SIO'
enum Tag { A, B }
fn f(t:&Tag) -> i64 { match t { Tag::A => 10, Tag::B => 20 } }
fn main() -> i64 with IO {
    let t = Tag::B
    print_int(f(&t)) print(" ")
    print_int(match &t { Tag::A => 10, Tag::B => 20 }) print("\n") 0
}
SIO
check '20 20'
cat >"$file" <<'SIO'
enum Flag { A(i64), B }
fn f(t:&Flag) -> i64 { match t { Flag::A(x) => x, Flag::B => 20 } }
fn main() -> i64 with IO {
    let t = Flag::A(42)
    print_int(f(&t)) print(" ")
    print_int(match &t { Flag::A(x) => x, Flag::B => 20 }) print("\n") 0
}
SIO
check '42 42'
# A checked zero mask is authoritative even when an outer float array
# has the same name as the expired integer-array pattern binding.
cat >"$file" <<'SIO'
struct S { values:[i64;1] }
fn f(s:S) -> f64 {
    let x:[f64;1] = [3.5]
    let a = match s { S { values:x } => x }
    a[0] as f64 + 1.0
}
fn main() -> i64 with IO {
    print_int(f(S { values:[42] }) as i64) print("\n") 0
}
SIO
check 43
cat >"$file" <<'SIO'
struct S { values:[i64;1] }
fn f(s:S) -> f64 {
    let x:[f64;1] = [3.5]
    let t = match s { S { values:x } => (x,0) }
    t.0[0] as f64 + 1.0
}
fn main() -> i64 with IO {
    print_int(f(S { values:[42] }) as i64) print("\n") 0
}
SIO
check 43
cat >"$file" <<'SIO'
struct P { values:&[i64;2] }
fn pick(p:P) -> i64 {
    let P { values:x } = p
    x[0]
}
fn main() -> i64 with IO {
    let a:[i64;2] = [42,17]
    print_int(pick(P { values:&a })) print("\n") 0
}
SIO
check 42
cat >"$file" <<'SIO'
struct P { values:&[i64;2] }
fn pick(p:P) -> i64 {
    match p { P { values:x } => x[0] }
}
fn main() -> i64 with IO {
    let a:[i64;2] = [42,17]
    print_int(pick(P { values:&a })) print("\n") 0
}
SIO
check 42
cat >"$file" <<'SIO'
struct P { values:&[f64;2] }
fn pick(p:P) -> i64 {
    let P { values:x } = p
    (x[0] * 2.0) as i64
}
fn main() -> i64 with IO {
    let a:[f64;2] = [3.5,2.0]
    print_int(pick(P { values:&a })) print("\n") 0
}
SIO
check 7
cat >"$file" <<'SIO'
struct Inner { n:i64, flag:bool }
struct Outer { inner:Inner }
fn main() -> i64 with IO {
    let p = Outer { inner:Inner { n:42, flag:false } }
    println(match p { Outer { inner:Inner { flag:x, .. } } => x })
    let v = match p { Outer { inner:Inner { n:x, .. } } => x }
    var w = { match p { Outer { inner:Inner { n:x, .. } } => x } }
    println(v) println(w) 0
}
SIO
check $'0\n42\n42'
cat >"$file" <<'SIO'
struct S { n:i64 }
fn bad(d:Deferred<i64>) -> i64 with Epistemic {
    let c = deferral_reason({
        let p = S { n:1 }
        let i = match p { S { n:1, n:1 } => 3, _ => 4 }
        d
    })
    0
}
fn main() -> i64 { 0 }
SIO
reject E478
cat >"$file" <<'SIO'
struct Wrap<T> { payload:T }
struct Outer { wrap:Wrap<&[i64;2]> }
fn pick(p:Outer) -> i64 {
    let Outer { wrap:Wrap { payload:x } } = p
    x[0]
}
fn main() -> i64 with IO {
    let a:[i64;2] = [42,17]
    let w:Wrap<&[i64;2]> = Wrap { payload:&a }
    print_int(pick(Outer { wrap:w })) print("\n") 0
}
SIO
check 42
cat >"$file" <<'SIO'
struct Value { pad:i64, n:i64 }
struct One { n:i64 }
struct Two { n:i64 }
struct Holder { value:&Value }
fn test(p:&Value) -> i64 {
    match p { v => v.n }
}
fn main() -> i64 with IO {
    let a = Value { pad:13, n:42 }
    let h = Holder { value:&a }
    print_int(test(&a)) print("\n") 0
}
SIO
check 42
cat >"$file" <<'SIO'
struct Inner { n:u64 }
struct Outer { inner:Inner }
fn main() -> i64 with IO {
    let p = Outer { inner:Inner { n:0x8000000000000000 as u64 } }
    let Outer { inner:Inner { n:x } } = p
    print_int((x >> 40) as i64) print(" ")
    let v = match p { Outer { inner:Inner { n:y } } => y }
    print_int((v >> 40) as i64) print(" ")
    let z = match p { Outer { inner:Inner { n:y } } => y >> 40 }
    print_int(z as i64) print("\n") 0
}
SIO
check '8388608 8388608 8388608'
cat >"$file" <<'SIO'
struct Inner { values:[[f64;2];2] }
struct Outer { inner:Inner }
fn main() -> i64 with IO {
    let p = Outer { inner:Inner { values:[[3.5,2.0],[1.0,1.0]] } }
    let v = match p { Outer { inner:Inner { values:x } } => (x[0][0] * 2.0) as i64 }
    print_int(v) print(" ")
    let y = match p { Outer { inner:Inner { values:x } } => x }
    print_int((y[0][0] * 2.0) as i64) print("\n") 0
}
SIO
check '7 7'
cat >"$file" <<'SIO'
const A:i64 = 1
fn rate(x:i64,y:i64) -> i64 { x/y }
enum Tag { A, B }
linear struct Resource { n:i64 }
fn bad(r:EvidenceAttempt<rate,S42>,d:Deferred<i64>) -> i64 with Epistemic {
    let c = deferral_reason({
        let i = match r {}
        d
    })
    0
}
fn main() -> i64 { 0 }
SIO
reject E477
cat >"$file" <<'SIO'
struct P { values:&[i64;2] }
fn pick(p:P) -> i64 {
    (match p { P { values:x } => x })[0]
}
fn main() -> i64 with IO {
    let a:[i64;2] = [42,17]
    print_int(pick(P { values:&a })) print("\n") 0
}
SIO
check 42
cat >"$file" <<'SIO'
fn pick(p:&Result<i64,i64>) -> i64 { match p { Ok(x) => x, Err(e) => e } }
fn main() -> i64 with IO {
    let r:Result<i64,i64> = Ok(42)
    let b:Result<i64,i64> = Err(17)
    print_int(pick(&r)) print(" ")
    print_int(match &b { Ok(x) => x, Err(e) => e }) print("\n") 0
}
SIO
check '42 17'
cat >"$file" <<'SIO'
struct Inner { n:Option<f64> }
struct Outer { inner:Inner }
fn main() -> i64 with IO {
    let u:Option<f64> = Some(3.5)
    let p = Outer { inner:Inner { n:u } }
    let v = match p { Outer { inner:Inner { n:x } } => x }
    let Outer { inner:Inner { n:w } } = p
    print_int(match v { Some(x) => (x * 2.0) as i64, None => 0 }) print(" ")
    print_int(match w { Some(x) => (x * 2.0) as i64, None => 0 }) print("\n") 0
}
SIO
check '7 7'
cat >"$file" <<'SIO'
struct Inner { n:Result<f64,i64> }
struct Outer { inner:Inner }
fn main() -> i64 with IO {
    let u:Result<f64,i64> = Ok(3.5)
    let p = Outer { inner:Inner { n:u } }
    let v = match p { Outer { inner:Inner { n:x } } => x }
    let Outer { inner:Inner { n:w } } = p
    print_int(match v { Ok(x) => (x * 2.0) as i64, Err(e) => 0 }) print(" ")
    print_int(match w { Ok(x) => (x * 2.0) as i64, Err(e) => 0 }) print("\n") 0
}
SIO
check '7 7'
cat >"$file" <<'SIO'
struct Inner { pad:i64, flag:&f64 }
struct Outer { inner:&Inner }
fn pick(p:Outer) -> i64 {

    ((*(match p { Outer { inner:Inner { flag:x, .. } } => x }) + 1.0) * 10.0) as i64
}
fn main() -> i64 with IO {
    let a = 3.5
    let i = Inner { pad:13, flag:&a }
    print_int(pick(Outer { inner:&i })) print("\n") 0
}
SIO
check '45'
cat >"$file" <<'SIO'
struct Inner { pad:i64, flag:&f64 }
struct Outer { inner:&Inner }
fn pick(p:Outer) -> i64 {

    ((*({ match p { Outer { inner:Inner { flag:x, .. } } => x } }) + 1.0) * 10.0) as i64
}
fn main() -> i64 with IO {
    let a = 3.5
    let i = Inner { pad:13, flag:&a }
    print_int(pick(Outer { inner:&i })) print("\n") 0
}
SIO
check 45
cat >"$file" <<'SIO'
struct Inner { n:u32 }
struct Outer { inner:Inner }
fn main() -> i64 with IO, Panic {
    let p = Outer { inner:Inner { n:4294967295 as u32 } }
    let z = (match p { Outer { inner:Inner { n:x } } => x }) + 1
    print_int(z as i64) print("\n") 0
}
SIO
# Compare against the backend's ordinary checked cast. Linux AArch64
# exits with status 1 silently on overflow. x86-64 also prints the cause.
expect_runtime_refusal() {
    local rc=0
    build || { cat "$tmp/log"; exit 1; }
    timeout 12 "${runner[@]}" "$tmp/main" >"$tmp/got" 2>"$1" || rc=$?
    [[ $rc == 1 && ! -s "$tmp/got" ]]
}
expect_runtime_refusal "$tmp/panic"
sed -i 's/4294967295/4294967294/' "$file"
check 4294967295
sed -i 's/4294967294/4294967295/;s/let z = .* + 1$/let z = (p.inner.n as u32) + 1/' "$file"
grep -Fq 'let z = (p.inner.n as u32) + 1' "$file"
expect_runtime_refusal "$tmp/control"
cmp "$tmp/control" "$tmp/panic"
if [[ ${1:---native} == --native && $(uname -m) == x86_64 ]]; then
    grep -Fx 'sounio: integer overflow (u32 +)' "$tmp/panic"
fi
cat >"$file" <<'SIO'
linear struct R { pad:i64, n:i64 }
linear struct Outer { r:R }
linear struct Wrap { o:Outer }
fn pick(p:&Wrap) -> i64 {
    match p { Wrap { o:Outer { r:x } } => (*x).n }
}
fn project(p:&Wrap) -> i64 {
    let Wrap { o:Outer { r:x } } = p
    (*x).n
}
fn auto_read(p:&Wrap) -> i64 {
    let Wrap { o:Outer { r:x } } = p
    x.n
}
fn take(p:Wrap) -> i64 {
    match p { Wrap { o:Outer { r:x } } => x.n }
}
fn main() -> i64 with IO {
    let w = Wrap { o:Outer { r:R { pad:13, n:42 } } }
    print_int(pick(&w)) print(" ") print_int(project(&w)) print(" ")
    print_int(auto_read(&w)) print(" ") print_int(take(w)) print("\n") 0
}
SIO
check '42 42 42 42'
cat >"$file" <<'SIO'
struct Inner { k:Knowledge<i64> }
struct Outer { inner:Inner }
fn main() -> i64 with IO, Epistemic {
    let k:Knowledge<i64> = measure(42, uncertainty:1.0)
    let p = Outer { inner:Inner { k:k } }
    let v = match p { Outer { inner:Inner { k:x } } => x }
    let Outer { inner:Inner { k:w } } = p
    print_int(match p { Outer { inner:Inner { k:x } } => x.value }) print(" ")
    print_int(v.value + 1) print(" ") print_int(w.value + 1) print(" ")
    print_int((match p { Outer { inner:Inner { k:x } } => x }).value + 1) print("\n") 0
}
SIO
check '42 43 43 43'
cat >"$file" <<'SIO'
struct Inner { k:Knowledge<f64> }
struct Outer { inner:Inner }
fn main() -> i64 with IO, Epistemic {
    let k:Knowledge<f64> = measure(3.5, uncertainty:1.0)
    let p = Outer { inner:Inner { k:k } }
    let v = match p { Outer { inner:Inner { k:x } } => x }
    let Outer { inner:Inner { k:w } } = p
    println(match p { Outer { inner:Inner { k:x } } => x.value * 2.0 })
    println(v.value * 2.0)
    println(w.value * 2.0)
    println((match p { Outer { inner:Inner { k:x } } => x }).value * 2.0)
    0
}
SIO
check $'7.000000\n7.000000\n7.000000\n7.000000'
# Truncation must check the selected measurement, including match
# results used directly as a field base. Exact controls can proceed.
for operand in 'match p { Outer { inner:Inner { k:x } } => x.value }' \
               '(match p { Outer { inner:Inner { k:x } } => x }).value' 'v.value' 'w.value'; do
    sed -i '/^    println/,$d' "$file"
    printf '    println(((%s) * 2.0) as i64)\n    0\n}\n' "$operand" >>"$file"
    expect_runtime_refusal "$tmp/uncertain"
    sed -i 's/uncertainty:1.0/uncertainty:0.0/' "$file"
    check 7
    sed -i 's/uncertainty:0.0/uncertainty:1.0/' "$file"
done
# A failed truncation stops the selected arm. The subject runs once.
cat >"$file" <<'SIO'
struct Record { value1:Knowledge<f64>, value2:Knowledge<f64>, exact:bool }
fn once(p:Record) -> Record with IO {
    print("once ")
    p
}
fn choose(p:Record) -> i64 with IO, Epistemic, Panic {
    (match once(p) {
        Record { value1:x, exact:true, .. } => x.value,
        Record { value2:y, exact:false, .. } => y.value,
        _ => 99.0,
    }) as i64
}
fn main() -> i64 with IO, Epistemic, Panic {
    let a:Knowledge<f64> = measure(3.5, uncertainty:0.0)
    let b:Knowledge<f64> = measure(6.5, uncertainty:1.0)
    print_int(choose(Record { value1:a, value2:b, exact:true })) print("\n") 0
}
SIO
check 'once 3'
sed -i 's/value2:b, exact:true/value2:b, exact:false/' "$file"
build || { cat "$tmp/log"; exit 1; }
rc=0
timeout 12 "${runner[@]}" "$tmp/main" >"$tmp/got" 2>"$tmp/panic" || rc=$?
[[ $rc == 1 ]]
printf 'once ' | cmp - "$tmp/got"
cat >"$tmp/borrowed_measurement" <<'SIO'
struct Holder { k:&Knowledge<f64> }
fn read(h:Holder) -> i64 with Epistemic, Panic {
    (match h { Holder { k:x } => x }).value as i64
}
fn main() -> i64 with IO, Epistemic, Panic {
    let k:Knowledge<f64> = measure(3.5, uncertainty:1.0)
    print_int(read(Holder { k:&k })) print("\n") 0
}
SIO
for read in '(match h { Holder { k:x } => x }).value as i64' \
            'match h { Holder { k:x } => x.value as i64 }'; do
    sed "s/^    (match h .*/    $read/" "$tmp/borrowed_measurement" >"$file"
    expect_runtime_refusal "$tmp/uncertain"
    sed -i 's/uncertainty:1.0/uncertainty:0.0/' "$file"
    check 3
done
# Borrowing an opaque attempt again must not expose its representation.
for body in 'match &r { 0 => 42, _ => 0 }' 'match &r { (x,y) => 42 }' \
            'match &r { true => 1, false => 0 }' 'let (x,y) = r 42' 'let (x,y) = &r 42'; do
    cat >"$file" <<SIO
fn rate(x:i64,y:i64) -> i64 { x/y }
fn bad(r:&EvidenceAttempt<rate,S42>) -> i64 with Epistemic { $body }
fn main() -> i64 { 0 }
SIO
    reject E478
done
cat >"$file" <<'SIO'
linear struct R { pad:i64, n:i64 }
linear struct Outer { r:R }
linear struct Wrap { o:Outer }
fn pick(p:&Wrap) -> &R {
    match p { Wrap { o: Outer { r:x } } => x }
}
fn take(p:Wrap) -> i64 {
    match p { Wrap { o: Outer { r:x } } => x.n }
}
fn disturb(a:i64) -> i64 { a+2 }
fn main() -> i64 with IO {
    let w = Wrap { o:Outer { r:R { pad:13, n:42 } } }
    let v = pick(&w)
    print_int(disturb(1)) print(" ") print_int((*v).n) print(" ") print_int(take(w)) print("\n") 0
}
SIO
check "3 42 42"
cat >"$file" <<'SIO'
linear struct R { pad:i64, n:i64 }
linear struct Outer { r:R }
linear struct Wrap { o:Outer }
fn pick(p:&Wrap) -> &R {
    let Wrap { o: Outer { r:x } } = p
    x
}
fn take(p:Wrap) -> i64 {
    match p { Wrap { o: Outer { r:x } } => x.n }
}
fn disturb(a:i64) -> i64 { a+2 }
fn main() -> i64 with IO {
    let w = Wrap { o:Outer { r:R { pad:13, n:42 } } }
    let v = pick(&w)
    print_int(disturb(1)) print(" ") print_int((*v).n) print(" ") print_int(take(w)) print("\n") 0
}
SIO
check "3 42 42"
cat >"$file" <<'SIO'
fn stale(b:&!bool) -> i64 with Mut {
    match b { true => 1, false if { *b = true false } => 2, true => 3, _ => 4 }
}
fn main() -> i64 with IO, Mut {
    var b = false
    print_int(stale(&!b)) print("\n") 0
}
SIO
check 3
cat >"$file" <<'SIO'
struct Inner { k:Knowledge<f64> }
struct Outer { inner:Inner }
fn main() -> i64 with IO, Epistemic {
    let k:Knowledge<f64> = measure(3.5, uncertainty:1.0)
    let p = Outer { inner:Inner { k:k } }
    let v = match p { Outer { inner:Inner { k:x } } => x }
    let Outer { inner:Inner { k:w } } = p
    print_int(((match p { Outer { inner:Inner { k:x } } => { let t = x.value let v2 = t v2 } }) * 2.0) as i64) print("\n") 0
}
SIO
expect_runtime_refusal "$tmp/uncertain"
sed -i 's/let v2 = t/let v2 = 3.5/' "$file"
check 7
sed -i 's/let v2 = 3.5/let v2 = t/;s/uncertainty:1.0/uncertainty:0.0/' "$file"
check 7
# A reaching write carries its own runtime source bit. Test both paths
# through the branch and ensure that unrelated reads never force a stop.
cat >"$tmp/flow" <<'SIO'
fn pick(k:Knowledge<f64>, b:bool) -> i64 with Epistemic, Mut, Panic {
    (match b { true => { var t = 0.0 t = k.value t }, false => 3.5 }) as i64
}
fn main() -> i64 with IO, Epistemic, Mut, Panic {
    let k:Knowledge<f64> = measure(3.5, uncertainty:1.0)
    print_int(pick(k,true)) print("\n") 0
}
SIO
for operand in 'match b { true => { var t = 0.0 t = k.value t }, false => 3.5 }' \
               '{ let t = k.value match b { true => t, false => t } }' \
               '{ let t = k.value { t } }' \
               '{ var t = 3.5 if b { t = k.value } t }'; do
    sed "s/    (match b .* as i64/    ($operand) as i64/" "$tmp/flow" >"$file"
    expect_runtime_refusal "$tmp/uncertain"
    if [[ $operand == *'if b'* ]];then
        sed -i 's/pick(k,true)/pick(k,false)/' "$file"
        check 3
        sed -i 's/pick(k,false)/pick(k,true)/' "$file"
    fi
    sed -i 's/uncertainty:1.0/uncertainty:0.0/' "$file"
    check 3
done
for operand in '{ var t = k.value t = 3.5 t }' '{ let t = k.value { let t = 3.5 t } }' \
               '{ let t = k.value match 3.5 { t => t } }'; do
    sed "s/    (match b .* as i64/    ($operand) as i64/" "$tmp/flow" >"$file"
    check 3
done
cat >"$file" <<'SIO'
const X:i64 = 1
linear struct Resource { n:i64 }
fn pick(p:(bool,i64)) -> Resource {
    match p { (b,X) => Resource { n:X } }
}
fn main() -> i64 with IO {
    let r = pick((true,42))
    print_int(r.n) print("\n") 0
}
SIO
check 42
cat >"$file" <<'SIO'
fn pick(k:Knowledge<f64>, b:bool) -> i64 with Epistemic, Mut, Panic {
    ({ var t = 0.0 var i = 0 while i < 2 { t = match i { 0 => k.value } i = i + 1 } t }) as i64
}
fn main() -> i64 with IO, Epistemic, Mut, Panic {
    let k:Knowledge<f64> = measure(3.5, uncertainty:1.0)
    print_int(pick(k,true)) print("\n") 0
}
SIO
check 0
sed -i 's/i < 2/i < 1/' "$file"
expect_runtime_refusal "$tmp/uncertain"
sed -i 's/uncertainty:1.0/uncertainty:0.0/' "$file"
check 3
cat >"$file" <<'SIO'
struct Wrong { n:i64, pad:i64 }
struct Value { pad:i64, n:i64 }
struct Holder { value:Value }
fn main() -> i64 with IO {
    let h = Holder { value:Value { pad:13, n:42 } }
    let x = Wrong { n:19, pad:7 }
    let t = match h { Holder { value:x } => (x,0) }
    print_int(t.0.n) print(" ") print_int(x.n) print("\n") 0
}
SIO
check '42 19'
sed -i 's/(x,0)/(x,x,x)/;s/print_int(t.0.n)/let a = t print_int(a.2.n)/' "$file"
check '42 19'
# A specialized item list is published through a forwarded global
# Option out-parameter. A copy of the BSS slot loses the checked AST.
cat >"$file" <<'SIO'
struct P { n:i64 }
var GLOBAL:Option<Box<P>> = None
fn fill(out:&! Option<Box<P>>) with Mut, Alloc {
    *out = None
    let made = Some(Box::new(P { n:42 }))
    *out = made
}
fn outer(out:&! Option<Box<P>>) with Mut, Alloc,IO {
    fill(out)
    match *out { Some(_) => print("yes ") None => print("no ") }
}
fn main() -> i64 with Mut, Alloc, IO {
    outer(&! GLOBAL)
    var items:Option<Box<P>> = None
    items = GLOBAL
    match items { Some(p) => print_int((*p).n) None => print("missing") }
    print("\n")
    0
}
SIO
check 'yes 42'
cat >"$file" <<'SIO'
var SIGNAL:Result<i64,i64>
fn fill(out:&! Result<i64,i64>) with Mut, Alloc { *out = Ok(42) }
fn main() -> i64 with Mut, Alloc, IO {
    SIGNAL = Err(7)
    fill(&! SIGNAL)
    match SIGNAL { Ok(x) => print_int(x) Err(y) => print_int(y) }
    print("\n") 0
}
SIO
check 42
# Compile the actual tuple metadata readers with a minimal schema. Gen2
# traverses the chain through an integer slot in the lowerer's locals.
cat >"$file" <<'SIO'
struct CheckedTupleSlot { index: i64, layout:i64, borrowed:bool, next: Option<Box<CheckedTupleSlot>> }
struct CheckedBinding { tuple_slots: Option<Box<CheckedTupleSlot>> }
SIO
sed -n '/^fn lower_checked_slots(/,/^}/p; /^fn lower_checked_slot(/,/^}/p' self-hosted/ir/lower.sio >>"$file"
cat >>"$file" <<'SIO'
fn main() -> i64 with IO, Mut, Alloc, Div, Panic {
    let t = Box::new(CheckedTupleSlot { index: 1, layout: 42, borrowed: false, next: None })
    let h = Box::new(CheckedTupleSlot { index: 0, layout: 19, borrowed: false, next: Some(t) })
    let b = Box::new(CheckedBinding { tuple_slots: Some(h) })
    let slots = lower_checked_slots(b as *mut CheckedBinding)
    let slot = lower_checked_slot(slots,1)
    print_int((*slot).layout) print("\n")
    0
}
SIO
check 42
# The self-hosted compiler selects an optional CheckedBinding pointer
# with this shape. Conflicting field offsets prohibit a name-only guess.
cat >"$tmp/raw" <<'SIO'
struct Other { n:i64, pad:i64 }
struct Slot { pad:i64, n:i64 }
fn ptr(p:*mut Slot) -> *mut Slot { p }
fn read(p:*mut Slot, b:bool) -> i64 {
    let slot = match b { true => ptr(p), false => 0 as *mut Slot }
    if slot as i64 == 0 { return 7 }
    (*slot).n
}
fn main() -> i64 with IO, Alloc, Mut {
    let p = heap_alloc(16) as *mut Slot
    (*p).pad = 13
    (*p).n = 42
    print_int(read(p,true)) print(" ") print_int(read(p,false)) print("\n") 0
}
SIO
cp "$tmp/raw" "$file"
check '42 7'
sed 's/let slot =/let slot:*mut Slot =/' "$tmp/raw" >"$file"
check '42 7'
sed 's/(\*slot).n/(*(match b { true => ptr(p), false => 0 as *mut Slot })).n/' "$tmp/raw" >"$file"
check '42 7'
echo "LINEAR_PATTERN_OK accepted=$yes rejected=$no module_visibility=passed"
