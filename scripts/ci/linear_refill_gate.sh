#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
dir=tests/compiler/linear_refill
export SOUNIO_STDLIB_PATH="$PWD/stdlib" LEAN_PATH="$tmp"
source scripts/lib/resolve_souc.sh
sounio_require_souc
case ${1:-} in
--kernel)
    (cd formal
     "${LEAN_BIN:-lean}" -DwarningAsError=true -o "$tmp/LinearRefill.olean" LinearRefill.lean | tee "$tmp/audit"
     [[ $(grep -c "^'LinearRefill\." "$tmp/audit") == 3 ]]
     if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/audit"; then exit 1; fi
     echo 'import LinearRefill' >"$tmp/table.lean"
     echo '#eval (List.range 256).forM fun i => IO.println (LinearRefill.row i)' >>"$tmp/table.lean"
     "${LEAN_BIN:-lean}" "$tmp/table.lean" >"$tmp/table")
    [[ $(wc -l <"$tmp/table") == 256 ]]
    # Use the actual borrow module, providing its two AST dependencies.
    {
        sed -n '/^pub struct Name {/,/^}/p; /^pub fn name_eq(/,/^}/p' self-hosted/parser/ast.sio
        sed '/^use parser::ast/d' self-hosted/check/borrow.sio
        cat "$dir/kernel.sio"
    } >"$tmp/check.sio"
    "$SOUC_BIN" build "$tmp/check.sio" -o "$tmp/check"
    timeout 10 "$tmp/check" >"$tmp/native"
    diff -u "$tmp/table" "$tmp/native"
    if [[ ${ROBUST_ARM64:-0} == 1 ]]; then
        "$SOUC_BIN" build "$tmp/check.sio" --target aarch64-linux -o "$tmp/arm"
        timeout 10 qemu-aarch64 "$tmp/arm" >"$tmp/qemu"
        diff -u "$tmp/table" "$tmp/qemu"
    fi
    echo LINEAR_REFILL_KERNEL_OK
    ;;
--language)
    "$SOUC_BIN" build "$dir/nested.sio" -o "$tmp/nested"
    [[ $(timeout 10 "$tmp/nested") == '10 11 12 13' ]]
    reject() {
        local src=$1 code=$2
        if "$SOUC_BIN" build "$src" -o "$tmp/rejected" >"$tmp/log" 2>&1; then
            echo "unexpected acceptance of $src" >&2
            exit 1
        fi
        [[ ! -e "$tmp/rejected" ]]
        grep -F "error[$code]" "$tmp/log" || { cat "$tmp/log"; exit 1; }
    }
    "$SOUC_BIN" build "$dir/payload.sio" -o "$tmp/payload"
    [[ $(timeout 10 "$tmp/payload") == 42 ]]
    "$SOUC_BIN" build "$dir/pair.sio" -o "$tmp/pair"
    [[ $(timeout 10 "$tmp/pair") == "13 26" ]]
    reject "$dir/guard.sio" E039
    sed "s/while i < 3 {/loop {/" "$dir/continue.sio" >"$tmp/loop.sio"
    reject "$tmp/loop.sio" E039
    for kind in break continue; do
        reject "$dir/$kind.sio" E039
        sed 's/while i < 3 {/for j in 0..3 {/' "$dir/$kind.sio" >"$tmp/for.sio"
        reject "$tmp/for.sio" E039
        sed "s/{ continue }/{ $kind }/" "$dir/local.sio" >"$tmp/local.sio"
        reject "$tmp/local.sio" E040
    done
    echo LINEAR_REFILL_LANGUAGE_OK
    ;;
*) exit 2 ;;
esac
