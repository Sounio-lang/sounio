#!/usr/bin/env bash
# Differential check of ordered renamings with a linear captured resource.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/gate_assert.sh
source scripts/lib/classify_compile.sh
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
[[ $reports -eq 9 ]] || gate_fail "expected 9 LinearForwardAlias axiom reports, got $reports"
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
        local rc=$?
        [[ $1 == false && $rc == 1 && ! -e "$tmp/run" ]] || fail
        sounio_expect_refusal "$rc" "$tmp/log" "$tmp/run" "${2:-E009}" || fail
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
