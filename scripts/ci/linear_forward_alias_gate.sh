#!/usr/bin/env bash
# Differential check of ordered renamings with a linear captured resource.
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
[[ $reports -eq 6 ]] || gate_fail "expected 6 LinearForwardAlias axiom reports, got $reports"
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
          IO.println s!"{src} {f} {x} {y} {valid}"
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
while read -r from fn left right expected;do
    sed -e "s/let h = g/let h = ${names[from]}/" \
        -e "s/h(x,y)/${names[fn]}(${names[left]},${names[right]})/" "$src" >"$client"
    test_client "$expected"
done <"$tmp/rows"
[[ $passed == 3 && $rejected == 57 ]]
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
