#!/usr/bin/env bash
# Check the compiled program, the block traversal count and the refusal path.
set -euo pipefail
cd "$(dirname "$0")/../.."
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
lean4 -o "$tmp/LexicalScopes.olean" formal/LexicalScopes.lean | tee "$tmp/axioms"
[[ $(grep -c "^'LexicalScopes\." "$tmp/axioms") == 6 ]]
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/axioms";then exit 1;fi
printf 'import LexicalScopes\n#eval LexicalScopes.rows\n' >"$tmp/rows.lean"
lean4 "$tmp/rows.lean" >"$tmp/rows"
[[ $(wc -l <"$tmp/rows") == 10 ]]
src=$tmp/scopes.sio
generate() {
    local depth=$1 body=$2 tail=$3 i
    {
        echo 'linear struct Evidence { serial:i64 }
fn consume(e:Evidence) -> i64 { e.serial }
fn main() -> i64 with IO, Mut {
    let e = Evidence { serial:42 }'
        for ((i=0;i<depth;i++));do echo "let slot$i = {";done
        echo "$body"
        for ((i=depth-1;i>=0;i--));do
            echo '}'
            if ((i>0));then echo "slot$i";fi
        done
        echo "$tail 0 }"
    } >"$src"
}
check() {
    local expected=$1 visits=${2:-} status=0
    rm -f "$tmp/out"
    SOUNIO_LOWER_LIVE_TRACE=1 timeout 30 "$SOUC_BIN" build "$src" "${target[@]}" -o "$tmp/out" >"$tmp/log" 2>&1 || status=$?
    if [[ $expected == E* ]];then
        if ((status>0 && status<124)) && [[ ! -e $tmp/out ]] &&
           grep -Fq "error[$expected]" "$tmp/log" &&
           ! grep -E 'error\[E[0-9]+\]' "$tmp/log" | grep -Fv "error[$expected]" >/dev/null; then
            echo "PASS $expected"
            return
        fi
    elif ((status==0));then
        if [[ -n $visits ]];then
            local count
            count=$(grep -c '^lower_live: block_begin$' "$tmp/log" || true)
            echo "blocks=$count expected=$visits"
            [[ $count == "$visits" ]]
        fi
        timeout 10 "${runner[@]}" "$tmp/out" >"$tmp/actual"
        printf '%s' "$expected" | cmp - "$tmp/actual"
        return
    fi
    tail -30 "$tmp/log" >&2
    exit 1
}
while read -r n visits;do
    if ((n==0));then generate 0 'let slot0 = 1' 'print_int(consume(e)+slot0)'
    else generate "$n" 1 'print_int(consume(e)+slot0)';fi
    check 43 "$visits"
done <"$tmp/rows"
generate 80 'let e = Evidence { serial:1 } consume(e)' 'print_int(consume(e)+slot0)'
check 43
generate 80 'print_int(9) 1' 'print_int(consume(e)+slot0)'
check 943 82
generate 80 'consume(e)' 'print_int(consume(e)+slot0)'
check E039
generate 80 'let leak = Evidence { serial:1 } 1' 'print_int(consume(e)+slot0)'
check E040
generate 80 'let limit:i64 = 5 positive(limit)' 'print_int(consume(e)+slot0+positive(limit))'
sed -i -e '1i fn positive(x:{ n:i64 | n > 0 }) -> i64 { x }' -e '/^    let e/i\    let limit:i64 = 0' "$src"
check E042
sed -i 's/limit:i64 = 0/limit:i64 = 1/' "$src"
check 48
cp tests/run-pass/lexical_block_curvature.sio "$src"
check $'6.000000 2.000000 0.000000\n'
cp tests/run-pass/lexical_block_variance.sio "$src"
check $'16.000000 9.000000 13.000000 13.000000 0.000000 4.000000 0.000000\n'
fixture=tests/run-pass/lexical_block_variance.sio
sed 's/let x = y x/let x = x * 2.0 x/' "$fixture" >"$src"
check $'16.000000 16.000000 13.000000 13.000000 0.000000 4.000000 0.000000\n'
sed 's/let x = y x/let x = y let t = { let x = one.value x } x + t/' "$fixture" >"$src"
check $'16.000000 13.000000 13.000000 13.000000 0.000000 4.000000 0.000000\n'
sed '/let d =/c\    var saved = x\n    let d = { let x = y saved = x x }\n    print_f64(variance_of(saved)) print(" ")' "$fixture" >"$src"
check $'9.000000 16.000000 9.000000 13.000000 13.000000 0.000000 4.000000 0.000000\n'
echo LEXICAL_SCOPES_OK
