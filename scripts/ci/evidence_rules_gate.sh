#!/usr/bin/env bash
# ADR-009. Both native paths share EvidenceRule. Use Lean integers and
# independent relations to detect a common overflow or wrong input count.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/resolve_souc.sh
sounio_require_souc
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export LEAN_PATH="$tmp"
lean4() { "${LEAN_BIN:-lean}" -DwarningAsError=true "$@"; }
version=$(sed "s@.*:v@@" formal/lean-toolchain)
[[ $(lean4 --version) == "Lean (version $version,"* ]]
for mod in EvidenceTransport OperationalPayload EvidenceArithmetic EvidenceReach;do
    lean4 -o "$tmp/$mod.olean" "formal/$mod.lean" >"$tmp/$mod.log" || { cat "$tmp/$mod.log"; exit 1; }
    if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/$mod.log";then exit 1;fi
done
[[ $(grep -c "^'EvidenceTransport\." "$tmp/EvidenceTransport.log") == 13 ]]
[[ $(grep -c "^'OperationalPayload\." "$tmp/OperationalPayload.log") == 10 ]]
[[ $(grep -c "^'EvidenceReach\..*does not depend on any axioms" "$tmp/EvidenceReach.log") == 3 ]]
grep -q "^'EvidenceReach\.diamond_iff'" "$tmp/EvidenceReach.log"
cat "$tmp/EvidenceArithmetic.log"
[[ $(grep -c "^'EvidenceArithmetic\." "$tmp/EvidenceArithmetic.log") == 7 ]]
cat >"$tmp/Replay.lean" <<'LEAN'
import OperationalPayload
import EvidenceArithmetic
open OperationalPayload
def naturalRows : IO Unit := do
  let rows := (← IO.FS.readFile "tests/compiler/finite_evidence.txt").trimAscii.toString.splitOn "\n"
  for row in rows do
    unless validRow row do throw (IO.userError row)
    let [k,_,a,b,c,d,r] := row.splitOn " " | throw (IO.userError row)
    let some id := k.toNat? | throw (IO.userError row)
    let args := [a,b,c,d].take (modelArity id)
    IO.println s!"{id} {String.intercalate "," args} {r}"
#eval naturalRows
#eval EvidenceArithmetic.rows
LEAN
lean4 "$tmp/Replay.lean" >"$tmp/rows"
[[ $(wc -l <"$tmp/rows") == 71 ]]
limit=9223372036854775807
target=()
runner=()
if [[ ${SOUNIO_ARITHMETIC_ARM64:-0} == 1 ]];then
    target=(--target aarch64-linux)
    runner=(qemu-aarch64)
fi
build() {
    rm -f "$tmp/exe"
    "$SOUC_BIN" build "$tmp/main.sio" "${target[@]}" -o "$tmp/exe" >"$tmp/log" 2>&1
}
reject() {
    echo "fn main() -> i64 with Epistemic, Panic { let t = $1 0 }" >"$tmp/main.sio"
    if build || [[ -e "$tmp/exe" ]] || ! grep -Fq "error[$2]" "$tmp/log";then
        echo "expected $2 for $1";head -14 "$tmp/log";exit 1
    fi
}
declare -A seen
echo 'fn main() -> i64 with IO, Epistemic, Panic {' >"$tmp/body"
row=0
while read -r k args expected; do
    row=$((row+1))
    family=$(sed -n "${k}s/^[0-9]* //p" tests/compiler/evidence_families.txt)
    if [[ -z ${seen[$k]:-} ]];then
        seen[$k]=1
        IFS=, read -ra fields <<<"$args"
        names= params=
        for i in "${!fields[@]}";do
            names="${names:+$names,}v$i"
            params="${params:+$params,}v$i:i64"
        done
        extract='payload_i64(p)'
        case "$k" in 68|75|82|87|89|93) extract='if payload_bool(p) { 1 } else { 0 }';; esac
        cat >>"$tmp/funcs" <<SIO
fn ok$k(w: FiniteEvidence<$family,S$k>) -> i64 with Epistemic {
    let p = freeze_payload(w)
    $extract
}
fn bad$k(e: EvidenceFailure<$family,S$k>) -> i64 with Epistemic, IO {
    print("failure ")
    failure_code(e)
}
fn live$k($params) -> i64 with Epistemic, IO {
    let t = try_evidence($k,"$family",$names,ceiling: $limit)
    resolve_evidence(t,ok$k,bad$k)
}
fn checked$k($params) -> i64 with Epistemic, Panic {
    ok$k(checked_evidence($k,"$family",$names,ceiling: $limit))
}
SIO
    fi
    echo "    print_int(live$k($args)) print(\"\\n\")" >>"$tmp/body"
    literal="finite_evidence($k,\"$family\",$args,ceiling: $limit)"
    case "$expected" in
        domain|premise)
            reject "$literal" E464
            if [[ $expected == domain ]];then echo 'failure 1';else echo 'failure 2';fi >>"$tmp/expected"
            ;;
        *)
            echo "    print_int(ok$k($literal)) print(\"\\n\")" >>"$tmp/body"
            echo "    print_int(checked$k($args)) print(\"\\n\")" >>"$tmp/body"
            printf '%s\n' "$expected" "$expected" "$expected" >>"$tmp/expected"
            ;;
    esac
done <"$tmp/rows"
[[ ${#seen[@]} == 49 ]]
echo '    0 }' >>"$tmp/body"
cat "$tmp/funcs" "$tmp/body" >"$tmp/main.sio"
build || { head -20 "$tmp/log";exit 1; }
timeout 15 "${runner[@]}" "$tmp/exe" >"$tmp/actual"
diff -u "$tmp/expected" "$tmp/actual"
echo 'Lean verified all 49 natural arities and 22 wide arithmetic histories'
for args in '1' '1,2,0' '1,true' '1,2,ceiling: 1,0' '1,2,limit: 3' '1,2,ceiling: 9223372036854775808' '1,2,ceiling: 3,ceiling: 4';do
    reject "checked_evidence(1,\"FMonitoringPolicy\",$args)" E468
done
reject 'finite_evidence(1,"FMonitoringPolicy",1,2,ceiling: 1)' E464
reject 'finite_evidence(1,"FMonitoringPolicy",1,2,1,0)' E464
echo 'Nine malformed, out-of-domain or padded calls rejected without ELF'
cp examples/epistemic/runtime_evidence/wide.sio "$tmp/main.sio"
build || { cat "$tmp/log";exit 1; }
[[ $(timeout 8 "${runner[@]}" "$tmp/exe") == '6000000000 -2 -1' ]]
# Keep the legacy position of the ceiling unambiguous. The extra inputs
# have visible effects, including on a rejected padding word.
cat >"$tmp/main.sio" <<'SIO'
fn mark(i:i64) -> i64 with IO { print_int(i) i }
fn cost(w: FiniteEvidence<FMonitoringPolicy,S52>) -> i64 with Epistemic {
    payload_i64(freeze_payload(w))
}
fn reject_code(e: EvidenceFailure<FMonitoringPolicy,S52>) -> i64 with Epistemic { 0-failure_code(e) }
fn main() -> i64 with Epistemic, IO {
    let a = try_evidence(52,"FMonitoringPolicy",mark(1),mark(2),mark(3),mark(4),3)
    print_int(resolve_evidence(a,cost,reject_code)) print(" ")
    let b = try_evidence(52,"FMonitoringPolicy",mark(1),mark(2),mark(3),mark(4),4)
    print_int(resolve_evidence(b,cost,reject_code)) print(" ")
    let c = try_evidence(52,"FMonitoringPolicy",mark(1),mark(2),ceiling: 2)
    print_int(resolve_evidence(c,cost,reject_code)) print("\n")
    0
}
SIO
build || { cat "$tmp/log";exit 1; }
[[ $(timeout 8 "${runner[@]}" "$tmp/exe") == '1234-1 1234-2 123' ]]
echo 'Single evaluation, left-to-right effects and domain precedence passed'
# First ceiling beyond the former 31-bit contract, in the original syntax.
cat >"$tmp/main.sio" <<'SIO'
fn main() -> i64 with IO, Epistemic, Panic {
    let a = finite_evidence(52,"FMonitoringPolicy",2147483648,1,0,0,2147483648)
    let b = checked_evidence(52,"FMonitoringPolicy",2147483648,1,0,0,2147483648)
    print_int(payload_i64(freeze_payload(a))) print(" ")
    print_int(payload_i64(freeze_payload(b))) print("\n")
    0
}
SIO
build || { cat "$tmp/log";exit 1; }
[[ $(timeout 8 "${runner[@]}" "$tmp/exe") == '2147483649 2147483649' ]]
# checked_evidence must trap before any successful publication.
mv "$tmp/main.sio" "$tmp/original"
sed '/let b =/s/2147483648/9223372036854775807/g' "$tmp/original" >"$tmp/main.sio"
build || { cat "$tmp/log";exit 1; }
rc=0
timeout 8 "${runner[@]}" "$tmp/exe" >"$tmp/out" || rc=$?
[[ $rc == 1 && ! -s "$tmp/out" ]]
echo 'Wide positional ceiling accepted and checked overflow stopped before publication'

# Cartesian product over 0..3 for every actual input. Enumerate candidate
# words independently in Lean. With these inputs, only the four normalized
# mass families and stationary mass need candidates larger than 12.
cat >"$tmp/Grid.lean" <<'LEAN'
import OperationalPayload
open OperationalPayload
def grid : IO Unit := do
  for k in [43:94] do
    if k == 57 || k == 58 then continue
    let arity := modelArity k
    let hi := if [77,79,84,85,88].contains k then 1000 else 12
    for n in [0:4^arity] do
      let a : Int := ↑(n%4)
      let b : Int := ↑(n/4%4)
      let c : Int := ↑(n/16%4)
      let d : Int := ↑(n/64%4)
      let mut found := none
      for index in [0:hi+7] do
        let v : Int := (index : Int) - 6
        if relation k a b c d v then
          if found.isSome then throw (IO.userError s!"ambiguous answer for {k}/{n}")
          found := some v
      match found with
      | none => IO.println s!"{k} {n} failure 2"
      | some v => IO.println s!"{k} {n} {v}"
#eval grid
LEAN
lean4 "$tmp/Grid.lean" >"$tmp/grid" || { head -12 "$tmp/grid";exit 1; }
[[ $(wc -l <"$tmp/grid") == 4420 ]]
cat "$tmp/funcs" >"$tmp/main.sio"
echo 'fn main() -> i64 with Epistemic, IO, Mut, Div {' >>"$tmp/main.sio"
while read -r k args _;do
    IFS=, read -ra fields <<<"$args"
    words=
    name="sample$k"
    for i in "${!fields[@]}";do
        words="${words:+$words,}$name / $((4**i)) % 4"
    done
    cat >>"$tmp/main.sio" <<SIO
    var $name: i64 = 0
    while $name < $((4**${#fields[@]})) {
        print("$k ") print_int($name) print(" ")
        print_int(live$k($words)) print("\n")
        $name = $name + 1
    }
SIO
done < <(head -49 "$tmp/rows")
echo '    0 }' >>"$tmp/main.sio"
build || { head -20 "$tmp/log"; exit 1; }
timeout 15 "${runner[@]}" "$tmp/exe" >"$tmp/native-grid"
diff -u "$tmp/grid" "$tmp/native-grid"
echo 'Lean matched 4420 native input combinations across 49 model relations'

# Never manufacture, relabel or reveal the packet representation.
deny() {
    local code=$1 body=$2
    printf 'fn main() -> i64 with Epistemic, IO, Mut, Panic { %s 0 }\n' "$body" >"$tmp/main.sio"
    if build || [[ -e "$tmp/exe" ]] || ! grep -Fq "error[$code]" "$tmp/log";then
        echo "expected $code for $body";tail -18 "$tmp/log";exit 1
    fi
}
deny E466 'let a = 42 as FiniteEvidence<FAcquisitionPlan,S301>'
deny E466 'let a = 42 as EvidenceAttempt<FAcquisitionPlan,S301>'
deny E466 'let a = 42 as EvidenceFailure<FAcquisitionPlan,S301>'
deny E466 'let a = 42 as EvidencePayload<FAcquisitionPlan,AcquisitionCost,i64,S301>'
deny E466 'let a = 42 as &FiniteEvidence<FAcquisitionPlan,S301>'
deny E466 'let a = 42 as (i64,FiniteEvidence<FAcquisitionPlan,S301>)'
witness='let a = finite_evidence(301,"FAcquisitionPlan",10,2,1,0)'
deny E466 "$witness let b = a as i64"
deny E466 "$witness let b = a as FiniteEvidence<FAcquisitionPlan,S302>"
deny E466 "$witness let b = payload_bool(freeze_payload(a))"
deny E466 "$witness let freeze_payload = 1 let b = freeze_payload(a)"
deny E001 "$witness let b: EvidencePayload<FAcquisitionPlan,AcquisitionCost,i64,S302> = freeze_payload(a)"
echo 'Eleven checks rejected casts, wrong projections, shadowing and relabeling'

# Exercise forward declarations, recursive declarations, specialization and
# both sides of the cast. Every negative must stop before emission.
nominal() {
    local label=$1 verdict=$2 body=$3
    cat >"$tmp/main.sio" <<SIO
struct Outer { item: Leaf }
type Alias = Leaf
struct Bundle { entries: [Leaf; 2] }
struct Bag { entries: Option<Leaf> }
struct View { entry: &Leaf }
enum Branch { Left(*mut Branch), Right(Leaf) }
enum Ticket { Empty, Paid(Outer) }
struct Leaf { proof: FiniteEvidence<FAcquisitionPlan,S301> }
struct Parcel<T> { inner: T }
struct Link { next: *mut Link, proof: Leaf }
struct Cycle { next: *mut Cycle, n: i64 }
struct Plain { count: i64 }
fn main() -> i64 with Epistemic, IO, Panic {
    $body
    0
}
SIO
    if build;then
        [[ $verdict == allow ]] && return 0
    elif [[ $verdict == deny && ! -e "$tmp/exe" ]] && grep -Fq 'error[E466]' "$tmp/log";then
        return 0
    fi
    echo "unexpected nominal cast result for $label";tail -12 "$tmp/log";return 1
}
for name in Leaf Outer Ticket Link Alias Bundle Bag View Branch 'Box<Leaf>' 'Result<Leaf,i64>' 'Parcel<Leaf>' '&Outer';do
    nominal "$name" deny "let x = 42 as $name" || exit 1
done
nominal expose deny 'let a = Leaf { proof: finite_evidence(301,"FAcquisitionPlan",10,2,1) } let x = a as i64' || exit 1
nominal ordinary allow 'let x = 42 as Plain' || exit 1
nominal recursive allow 'let x = 42 as Cycle' || exit 1
nominal generic allow 'let x = 42 as Parcel<Plain>' || exit 1
echo 'Transitive evidence casts and evidence-free recursive controls passed'

# Compare the checker with the proved diamond formula. The optional links
# use plain i64 fields when absent. Every branch has a back edge to Base.
printf 'import EvidenceReach\n#eval EvidenceReach.matrix\n' >"$tmp/Diamond.lean"
lean4 "$tmp/Diamond.lean" >"$tmp/graphs"
[[ $(wc -l <"$tmp/graphs") == 16 && $(grep -c ' deny$' "$tmp/graphs") == 7 ]]
while read -r mask verdict;do
    a=i64 b=i64 c=i64 d=i64
    if ((mask & 1));then a='*mut West';fi
    if ((mask & 2));then b='*mut East';fi
    if ((mask & 4));then c='*mut Tip';fi
    if ((mask & 8));then d='*mut Tip';fi
    cat >"$tmp/main.sio" <<SIO
struct Base { west: $a, east: $b }
struct West { back: *mut Base, next: $c }
struct East { back: *mut Base, next: $d }
struct Tip { back: *mut Base, proof: FiniteEvidence<FAcquisitionPlan,S301> }
fn main() -> i64 with Epistemic { let sample = 42 as Base 0 }
SIO
    if build;then
        [[ $verdict == allow ]] && continue
    elif [[ $verdict == deny && ! -e "$tmp/exe" ]] && grep -Fq 'error[E466]' "$tmp/log";then
        continue
    fi
    echo "graph $mask expected $verdict";tail -12 "$tmp/log";exit 1
done <"$tmp/graphs"
echo 'Lean and compiler agree on 16 recursive graphs (7 rejected, 9 accepted)'

# A private field in another module still participates in reachability.
cat >"$tmp/packet.sio" <<'SIO'
pub struct Receipt { proof: FiniteEvidence<FAcquisitionPlan,S301> }
pub fn price(r: Receipt) -> i64 with Epistemic {
    payload_i64(freeze_payload(r.proof))
}
pub fn receipt() -> Receipt with Epistemic {
    Receipt { proof: finite_evidence(301,"FAcquisitionPlan",10,2,3) }
}
SIO
cat >"$tmp/main.sio" <<'SIO'
use packet::*
fn main() -> i64 with Epistemic,IO {
    let r = receipt()
    print_int(price(r))
    0
}
SIO
build || { tail -12 "$tmp/log";exit 1; }
[[ $(timeout 8 "${runner[@]}" "$tmp/exe") == 6 ]]
sed -i 's/let r = receipt()/let r = 42 as Receipt/' "$tmp/main.sio"
if build || [[ -e "$tmp/exe" ]] || ! grep -Fq 'error[E466]' "$tmp/log";then
    echo 'expected E466 for an imported private receipt';tail -12 "$tmp/log";exit 1
fi
echo 'Imported private receipt allowed construction and rejected representation cast'

# The imported function checks a martingale premise using input bytes.
"$SOUC_BIN" build examples/epistemic/runtime_evidence/main.sio "${target[@]}" -o "$tmp/fair" >"$tmp/log" 2>&1 ||
    { tail -18 "$tmp/log";exit 1; }
(
    cd "$tmp"
    printf 537 >step.dat
    [[ $(timeout 8 "${runner[@]}" ./fair) == '107 5' ]]
    printf 536 >step.dat
    rc=0
    timeout 8 "${runner[@]}" ./fair >out || rc=$?
    [[ $rc == 1 && ! -s out ]]
)
echo 'Imported payload kept its study and refused a false premise'
