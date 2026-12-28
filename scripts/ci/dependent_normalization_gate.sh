#!/usr/bin/env bash
# Run the private dependent-checker suite and compare evaluation with Lean.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/gate_assert.sh
gate_name dependent_normalization
source scripts/lib/resolve_souc.sh
sounio_require_souc
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export SOUNIO_STDLIB_PATH="$PWD/stdlib" LEAN_PATH="$tmp"
lean4() { "${LEAN_BIN:-lean}" -DwarningAsError=true "$@"; }
version=$(sed 's/.*:v//' formal/lean-toolchain)
[[ $(lean4 --version) == "Lean (version $version,"* ]]
lean4 -o "$tmp/DependentNormalization.olean" formal/DependentNormalization.lean >"$tmp/proofs" || { cat "$tmp/proofs";exit 1; }
require_nonempty_file "$tmp/proofs" "empty Lean report for DependentNormalization"
reports=$(count_matches "^'DependentNormalization\." "$tmp/proofs")
[[ $reports -eq 4 ]] || gate_fail "expected 4 DependentNormalization axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/proofs";then exit 1;fi
printf 'import DependentNormalization\n#eval DependentNormalization.rows\n' >"$tmp/Rows.lean"
echo 70 >"$tmp/expected"
lean4 "$tmp/Rows.lean" >>"$tmp/expected"
[[ $(wc -l <"$tmp/expected") == 290 ]]
cp self-hosted/check/dependent.sio "$tmp/probe.sio"
cat >>"$tmp/probe.sio" <<'SIO'

fn edges(c:&! DepContext) -> i64 with Mut, Div, Panic {
    let a = dep_term_int(c,2)
    let b = dep_term_int(c,3)
    let s = dep_term_add(c,a,b)
    let square = dep_term_mul(c,s,s)
    if dep_normalize_with_fuel(c,square,0) != square { return 1 }
    let first = dep_normalize_step(c,square)
    if first == square || first < 0 { return 2 }
    if c.terms[square as usize].left != s || c.terms[square as usize].right != s { return 3 }
    if c.terms[first as usize].right != s { return 4 }
    if dep_get_val(c,c.terms[first as usize].left) != 5 { return 5 }
    let partial = dep_normalize_with_fuel(c,square,2)
    if dep_term_kind_is_int_lit(dep_get_kind(c,partial)) { return 6 }
    let full = dep_normalize_with_fuel(c,square,3)
    if dep_term_to_i64(c,full) != 25 { return 7 }
    let minimum = dep_term_int(c,(0 - 9223372036854775807) - 1)
    let minus = dep_term_int(c,0-1)
    let neg = dep_term_neg(c,minimum)
    let quotient = dep_term_div(c,minimum,minus)
    let rem = dep_term_mod(c,minimum,minus)
    if dep_normalize(c,neg) != neg || dep_normalize(c,quotient) != quotient || dep_normalize(c,rem) != rem { return 8 }
    let flag = dep_term_lt(c,a,b)
    let branch = dep_term_if(c,flag,s,quotient)
    let before = c.term_count
    let result = dep_normalize_with_fuel(c,branch,3)
    if dep_term_to_i64(c,result) != 5 || c.term_count != before+3 { return 9 }
    let pair = dep_term_sigma(c,1,b,a)
    let wrap = dep_term_if(c,flag,pair,a)
    let fst = dep_term_fst(c,wrap)
    if dep_normalize(c,fst) != b { return 10 }
    let free = dep_term_var(c,123)
    let blocked = dep_term_add(c,free,s)
    if dep_normalize(c,blocked) != blocked { return 11 }
    var deep = a
    var i:i64 = 0
    while i < 512 {
        deep = dep_term_neg(c,deep)
        i = i+1
    }
    let reduced = dep_normalize_with_fuel(c,deep,512)
    if dep_term_to_i64(c,reduced) != 2 { return 12 }
    0
}

fn row(c:&! DepContext,x:i64,y:i64) -> i64 with Mut, Div, Panic {
    let a = dep_term_int(c,x)
    let b = dep_term_int(c,y)
    let s = dep_term_add(c,a,b)
    let d = dep_term_sub(c,a,b)
    let prod = dep_term_mul(c,s,d)
    let result = dep_normalize(c,prod)
    dep_term_to_i64(c,result)
}

fn main() -> i64 with Mut, Div, Panic, IO {
    let count = dep_run_tests()
    print_int(count) print("\n")
    if count != 70 { return 80 }
    var c = dep_context_new()
    let failure = edges(&!c)
    if failure != 0 { return failure }
    var x:i64 = 0-8
    while x <= 8 {
        var y:i64 = 0-8
        while y <= 8 {
            c.term_count = 0
            print_int(row(&!c,x,y)) print("\n")
            y = y+1
        }
        x = x+1
    }
    0
}
SIO
for arch in host arm;do
    opts=() run=()
    if [[ $arch == arm ]];then opts=(--target aarch64-linux);run=(qemu-aarch64);fi
    "$SOUC_BIN" build "$tmp/probe.sio" "${opts[@]}" -o "$tmp/$arch" >"$tmp/build.log" 2>&1 || { tail -16 "$tmp/build.log";exit 1; }
    timeout 30 "${run[@]}" "$tmp/$arch" >"$tmp/$arch.out"
    diff -u "$tmp/expected" "$tmp/$arch.out"
    echo "$arch matched 70 unit tests, 12 boundary checks and 289 Lean rows"
done
