#!/usr/bin/env bash
# ADR-009. Test metadata before transferring a live acquisition.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/gate_assert.sh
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
[[ $reports -eq 17 ]] || gate_fail "expected 17 LinearEvidencePattern axiom reports, got $reports"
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
    if build || [[ -e "$tmp/main" ]] || ! grep -Fq "error[$1]" "$tmp/log"; then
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
echo "LINEAR_PATTERN_OK accepted=$yes rejected=$no module_visibility=passed"

# The same constructor names belong to two distinct enums. A wildcard
# ensures simple non-exhaustiveness cannot explain any rejection.
lean4 -o "$tmp/VariantOwners.olean" formal/VariantOwners.lean | tee "$tmp/owners-audit"
require_nonempty_file "$tmp/owners-audit" "empty Lean report for VariantOwners"
reports=$(count_matches "^'VariantOwners\." "$tmp/owners-audit")
[[ $reports -eq 8 ]] || gate_fail "expected 8 VariantOwners axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/owners-audit";then exit 1;fi
printf 'import VariantOwners\n#eval VariantOwners.rows\n' >"$tmp/owners.lean"
lean4 "$tmp/owners.lean" >"$tmp/owners"
[[ $(wc -l <"$tmp/owners") == 12 ]]
owners=(Packet Other)
patterns=('Sample(n)' Empty Absent)
values=('Sample(3)' Empty)
decl='enum Packet { Sample(i64), Empty }
enum Other { Sample(i64), Empty }'
executed=0
rejected=0
while read -r subject owner tag valid;do
    cat >"$file" <<SIO
$decl
fn inspect(x:${owners[subject]}) -> i64 {
    match x { ${owners[owner]}::${patterns[tag]} => 7, _ => 0 }
}
fn main() -> i64 with IO {
    print_int(inspect(${owners[subject]}::${values[tag]:-Empty})) print("\n")
    0
}
SIO
    if [[ $valid == true ]];then
        check 7
        executed=$((executed+1))
    else
        reject E478
        rejected=$((rejected+1))
    fi
done <"$tmp/owners"
bad_owner() {
    cat >"$file" <<SIO
$1
fn inspect(x:$2) -> i64 { match x { $3 => 7, _ => 0 } }
fn main() -> i64 { 0 }
SIO
    reject E478
    rejected=$((rejected+1))
}
bad_owner "$decl" '&Packet' 'Other::Sample(n)'
bad_owner 'enum Packet { Sample { n:i64 }, Empty }
enum Other { Sample { n:i64 }, Empty }' Packet 'Other::Sample { n }'
bad_owner '' 'Option<i64>' 'Result::Some(n)'
bad_owner '' 'Result<i64,i64>' 'Option::Ok(n)'
bad_owner '' i64 'Some(n)'
bad_owner "$decl" i64 'Packet::Sample(n)'
bad_owner "$decl" i64 'Packet::Absent'
bad_owner 'enum Packet<T> { Sample(T), Empty }
enum Other<T> { Sample(T), Empty }' 'Packet<i64>' 'Other::Sample(n)'
[[ $executed == 4 && $rejected == 16 ]]
echo "VARIANT_OWNERS_OK executed=$executed rejected=$rejected"

lean4 formal/ModuleEnumOwners.lean | tee "$tmp/modules-audit"
require_nonempty_file "$tmp/modules-audit" "empty Lean report for ModuleEnumOwners"
reports=$(count_matches "^'ModuleEnumOwners\." "$tmp/modules-audit")
[[ $reports -eq 4 ]] || gate_fail "expected 4 ModuleEnumOwners axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/modules-audit";then exit 1;fi

# Identical source names, opposite discriminants, same payload shape.
cat >"$tmp/alpha.sio" <<'SIO'
pub enum Packet { Sample(i64), Empty }
pub fn first() -> Packet { Packet::Sample(3) }
SIO
cat >"$tmp/beta.sio" <<'SIO'
pub enum Packet { Empty, Sample(i64) }
pub fn second() -> Packet { Packet::Sample(9) }
SIO
cat >"$tmp/both" <<'SIO'
fn read_a(x:alpha::Packet) -> i64 {
    match x { alpha::Packet::Sample(n) => n, _ => 0 }
}
fn read_b(x:beta::Packet) -> i64 {
    match x { beta::Packet::Sample(n) => n, _ => 0 }
}
fn main() -> i64 with IO {
    print_int(read_a(first()) * 10 + read_b(second()))
    print("\n")
    0
}
SIO
for order in 'alpha beta' 'beta alpha';do
    for module in $order;do echo "use $module::*";done >"$file"
    cat "$tmp/both" >>"$file"
    check 39
    sed -i 's/alpha::Packet::Sample/beta::Packet::Sample/' "$file"
    reject E478
done
cat >"$file" <<'SIO'
use alpha::*
use beta::second
fn inspect(x:Packet) -> i64 {
    match x { Packet::Sample(n) => n, _ => 0 }
}
fn main() -> i64 with IO {
    print_int(inspect(first()))
    print("\n")
    0
}
SIO
check 3
sed -i 's/use alpha::\*/use alpha::{Packet, first}/' "$file"
check 3
sed -i 's/use alpha::{Packet, first}/use alpha::Packet\nuse alpha::first/' "$file"
check 3
sed -i '/use beta/d;s/Packet::Sample/beta::Packet::Sample/' "$file"
reject module_enum_identity
sed -i '1,2cuse alpha::*\nuse beta::*' "$file"
sed -i 's/beta::Packet::Sample/Packet::Sample/' "$file"
reject module_enum_identity
echo 'MODULE_ENUM_OK executed=5 rejected=4'

lean4 formal/EnumTemplateOrder.lean | tee "$tmp/templates-audit"
require_nonempty_file "$tmp/templates-audit" "empty Lean report for EnumTemplateOrder"
reports=$(count_matches "^'EnumTemplateOrder\." "$tmp/templates-audit")
[[ $reports -eq 2 ]] || gate_fail "expected 2 EnumTemplateOrder axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/templates-audit";then exit 1;fi
# Reuse both module layouts with one payload parameter each. The client is
# collected before either provider in the ordinary multi-module driver.
for module in alpha beta;do
    sed -i 's/enum Packet/enum Packet<T>/;s/Sample(i64)/Sample(T)/;s/ -> Packet/ -> Packet<i64>/' "$tmp/$module.sio"
done
for order in 'alpha beta' 'beta alpha';do
    for module in $order;do echo "use $module::*";done >"$file"
    sed 's/::Packet)/::Packet<i64>)/g' "$tmp/both" >>"$file"
    check 39
    sed -i 's/read_a(first())/read_a(second())/' "$file"
    reject E009
    sed -i 's/read_a(second())/read_a(first())/;s/alpha::Packet::Sample/beta::Packet::Sample/' "$file"
    reject E478
done
cat >"$file" <<'SIO'
use alpha::*
fn inspect(x:Packet<i64>) -> i64 {
    match x { Packet::Sample(n) => n, _ => 0 }
}
fn main() -> i64 with IO {
    print_int(inspect(first()))
    print("\n")
    0
}
SIO
check 3
# Force specialization of a function as well, exercising merged collection.
sed -i '1a fn keep<T>(x:T) -> T { x }' "$file"
sed -i 's/inspect(first())/keep::<i64>(inspect(first()))/' "$file"
check 3
sed -i 's/Packet<i64>/Packet<bool>/;s/=> n,/=> 7,/' "$file"
reject E009
cat >"$file" <<'SIO'
fn inspect(x:Later<i64>) -> i64 {
    match x { Later::Sample(n) => n, _ => 0 }
}
enum Later<T> { Sample(T), Empty }
fn produce() -> Later<i64> { Later::Sample(7) }
fn main() -> i64 with IO {
    print_int(inspect(produce()))
    print("\n")
    0
}
SIO
check 7
echo 'ENUM_TEMPLATE_ORDER_OK executed=5 rejected=5'

lean4 formal/EnumModuleKey.lean | tee "$tmp/key-audit"
require_nonempty_file "$tmp/key-audit" "empty Lean report for EnumModuleKey"
reports=$(count_matches "^'EnumModuleKey\." "$tmp/key-audit")
[[ $reports -eq 4 ]] || gate_fail "expected 4 EnumModuleKey axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/key-audit";then exit 1;fi
# Exercise both the independent checker and the shared build preflight.
# Use diagnostics to observe the concrete owner keys on an invalid call.
for order in 'alpha beta' 'beta alpha';do
    for module in $order;do echo "use $module::*";done >"$file"
    sed 's/::Packet)/::Packet<i64>)/g;s/read_a(first())/read_a(second())/' "$tmp/both" >>"$file"
    for mode in check build;do
        if [[ $mode == build ]];then
            reject E009
        else
            if "$SOUC_BIN" check "$file" >"$tmp/log" 2>&1 || ! grep -Fq 'error[E009]' "$tmp/log";then
                cat "$tmp/log";exit 1
            fi
        fi
        grep -Fq 'Packet$ealpha_2Esio' "$tmp/log"
        grep -Fq 'Packet$ebeta_2Esio' "$tmp/log"
        grep -E ' = (expected|found) ' "$tmp/log" >"$tmp/keys"
        if [[ -f $tmp/original ]];then cmp "$tmp/original" "$tmp/keys";else cp "$tmp/keys" "$tmp/original";fi
    done
done
echo 'ENUM_MODULE_KEYS_OK compared=4'
# Literal "_2F" in a filename is distinct from an encoded separator.
mkdir "$tmp/sensor"
cp "$tmp/alpha.sio" "$tmp/sensor/raw.sio"
cp "$tmp/beta.sio" "$tmp/sensor_2Fraw.sio"
cp "$file" "$tmp/order"
sed 's/alpha/sensor::raw/g;s/beta/sensor_2Fraw/g' "$tmp/order" >"$file"
reject E009
grep -Fq 'Packet$esensor_2Fraw_2Esio' "$tmp/log"
grep -Fq 'Packet$esensor_5F2Fraw_2Esio' "$tmp/log"
sed -i 's/read_a(second())/read_a(first())/' "$file"
check 39
# An escaped path too long for Name must never be silently truncated.
longpath="s$(printf '%0130d' 0 | tr 0 _)"
cp "$tmp/alpha.sio" "$tmp/$longpath.sio"
sed "s/alpha/$longpath/g;s/read_a(second())/read_a(first())/" "$tmp/order" >"$file"
reject module_enum_identity
echo 'ENUM_KEY_BOUNDARIES_OK executed=1 rejected=2'
