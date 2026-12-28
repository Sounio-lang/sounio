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
     [[ $(grep -c "^'LinearRefill\." "$tmp/audit") == 8 ]]
     if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/audit"; then exit 1; fi
     echo 'import LinearRefill' >"$tmp/table.lean"
     echo '#eval (List.range 256).forM fun i => IO.println (LinearRefill.row i)' >>"$tmp/table.lean"
     echo '#eval (List.range 512).forM fun i => IO.println (LinearRefill.exitRow i)' >>"$tmp/table.lean"
     echo '#eval (List.range 1024).forM fun i => IO.println (LinearRefill.matchRow i)' >>"$tmp/table.lean"
     "${LEAN_BIN:-lean}" "$tmp/table.lean" >"$tmp/table")
    [[ $(wc -l <"$tmp/table") == 1792 ]]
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
    failures=0
    cases=0
    accept() {
        local src=$1 expected=$2 actual
        cases=$((cases+1))
        if "$SOUC_BIN" build "$src" -o "$tmp/out$cases" >"$tmp/log" 2>&1 &&
           actual=$(timeout 10 "$tmp/out$cases") && [[ $actual == "$expected" ]]; then
            echo "PASS $src"
        else
            echo "FAIL $src expected '$expected', got '${actual:-no output}'" >&2
            cat "$tmp/log" >&2
            failures=$((failures+1))
        fi
    }
    reject() {
        local src=$1 code=$2 allowed=${3:-$2} rc=0
        cases=$((cases+1))
        "$SOUC_BIN" build "$src" -o "$tmp/out$cases" >"$tmp/log" 2>&1 || rc=$?
        if (( rc > 0 && rc < 126 )) && [[ ! -e "$tmp/out$cases" ]] &&
           grep -Fq "error[$code]" "$tmp/log" &&
           ! grep -E 'error\[E[0-9]+\]' "$tmp/log" | grep -Ev "error\[($allowed)\]" >/dev/null; then
            echo "PASS $src $code"
        else
            echo "FAIL $src expected $code and no executable, compiler status $rc" >&2
            cat "$tmp/log" >&2
            failures=$((failures+1))
        fi
    }
    accept "$dir/nested.sio" '10 11 12 13'
    accept "$dir/payload.sio" 42
    accept "$dir/pair.sio" '13 26'
    accept "$dir/exits.sio" '42 43'
    {
        head -2 "$dir/exits.sio"
        echo 'fn choose(first: bool) -> i64 with Mut {'
        echo '    let evidence = Evidence { serial: 42 }'
        for ((i=0;i<19;i++));do echo 'if first {';done
        echo 'consume(evidence)'
        for ((i=0;i<19;i++));do echo '} else { consume(evidence) + 1 }';done
        echo '}'
        sed -n '/^fn main/,$p' "$dir/exits.sio"
    } >"$tmp/deep.sio"
    accept "$tmp/deep.sio" '42 43'
    reject "$dir/divergent.sio" E040
    reject "$dir/lost.sio" E040
    reject "$dir/guard.sio" E039
    sed "s/while i < 3 {/loop {/" "$dir/continue.sio" >"$tmp/loop.sio"
    reject "$tmp/loop.sio" E039
    for kind in break continue; do
        reject "$dir/$kind.sio" E039
        sed 's/while i < 3 {/for j in 0..3 {/' "$dir/$kind.sio" >"$tmp/for-$kind.sio"
        reject "$tmp/for-$kind.sio" E039
        sed "s/{ continue }/{ $kind }/" "$dir/local.sio" >"$tmp/local-$kind.sio"
        reject "$tmp/local-$kind.sio" E040
    done
    accept "$dir/match.sio" '42 43 44'
    accept "$dir/match_bool.sio" "42 43 43"
    accept "$dir/match_read.sio" '42 43 44'
    accept "$dir/match_break.sio" '42 43 44'
    accept "$dir/match_affine.sio" 7
    reject "$dir/match_drop.sio" E040
    reject "$dir/match_wild.sio" E040
    reject "$dir/match_miss.sio" E040
    # The guard must be rejected even if its failed path also reports
    # a surviving strict binding at function exit.
    reject "$dir/match_guard.sio" E039 'E039|E040'
    echo "linear refill cases=$cases failures=$failures"
    [[ $cases == 24 && $failures == 0 ]]
    echo LINEAR_REFILL_LANGUAGE_OK
    ;;
*) exit 2 ;;
esac
