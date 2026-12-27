#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/gate_assert.sh
gate_name temporal_precision
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
src=tests/compiler/robust_many
table=$src/temporal.expected
if [[ ${1:-} == --oracle ]]; then
    dir=${2:?directory containing Lean cases}
    require_nonempty_file "$dir/cases"
    while read -r i shared cap rho budget args; do
        printf '%s %s %s %s %s %s\n' "$i" "$shared" "$cap" "$rho" "$budget" "$args"
        cat "$dir/case$i.expected"
    done <"$dir/cases" >"$tmp/table"
    diff -u "$table" "$tmp/table"
    exit 0
fi
[[ $# == 0 ]]
source scripts/lib/resolve_souc.sh
sounio_require_souc
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
require_nonempty_file "$table"
cp "$src/temporal_lineage_ops.sio" "$tmp/"
original=$src/temporal_robust_many.sio
run_paths() (
    cd "$tmp"
    for bits in 00 01 10 11; do
        printf '0123456%s' "$bits" >bits.dat
        timeout 10 "$@" </dev/null
    done >observed
    diff -u want observed
)
count=0
while read -r i shared cap rho budget args; do
    [[ $i == "$count" ]]
    for row in 1 2 3 4; do
        read -r line
        printf '%s\n' "$line"
    done >"$tmp/want"
    program=$tmp/case$i.sio
    sed -e "s/,10)\$/,$cap)/" -e "s/,1300)\$/,$budget)/" \
        -e "s/RhoP250,RhoP750/$rho/g" -e "s/1000,500000,300000,200000/$args/g" "$original" >"$program"
    if [[ $shared == true ]]; then
        sed -i '/let policy/i\    let sum_bound = available_by(h2,x+y,5)\n    let total = require_available(h2,sum_bound)
s/lineage_policy(x,y)+lineage_square(z)/lineage_product(total,z)/' "$program"
    fi
    if [[ $i == 0 ]]; then
        cmp "$original" "$program"
        program=$original
    fi
    "$SOUC_BIN" build "$program" -o "$tmp/native$i" >"$tmp/log" 2>&1 || { tail -30 "$tmp/log"; exit 1; }
    run_paths "./native$i"
    if [[ ${ROBUST_ARM64:-0} == 1 ]]; then
        "$SOUC_BIN" build "$program" --target aarch64-linux -o "$tmp/arm$i" >"$tmp/log" 2>&1 || { tail -30 "$tmp/log"; exit 1; }
        run_paths qemu-aarch64 "./arm$i"
    fi
    count=$((count+1))
done <"$table"
[[ $count == 36 ]]
reject() {
    local label=$1 edit=$2 code=$3 rc=0
    sed "$edit" "$original" >"$tmp/$label.sio"
    if cmp -s "$original" "$tmp/$label.sio"; then exit 1; fi
    "$SOUC_BIN" build "$tmp/$label.sio" -o "$tmp/$label" >"$tmp/log" 2>&1 || rc=$?
    [[ $rc == 1 && ! -e "$tmp/$label" ]]
    grep -Fq "error[E$code]" "$tmp/log" || { tail -30 "$tmp/log"; exit 1; }
}
reject indefinite 's/RhoP250/RhoN501/g' 450
reject repeated 's/policy,left,right,extra/policy,left,right,right/g' 450
reject future 's/available_by(h1,100+bit/available_by(h1,100+other/' 476
reject premature 's/require_available(h2,right/require_available(h1,right/' 476
reject wrong_field 's/200000,8)/200000,9)/' 450
reject overflow 's/100+bit/9223372036854775807+bit/' 476
reject cubic 's/lineage_square(z)/lineage_square(z)*x/' 476
reject mixed_right '/let policy/i\    let lost = available_by(h2,other*x,10)' 476
reject mixed_left '/let policy/i\    let lost = available_by(h2,x*other,10)' 476
reject shadow '/^fn main/i fn twice(v:i64) -> i64 { 2*v*v }
 /let policy/i\    let lineage_square = twice' 476
sed 's/lineage_square(z)/lineage_square(z)+0/' "$original" >"$tmp/zero.sio"
sed -n '2,5p' "$table" >"$tmp/want"
"$SOUC_BIN" build "$tmp/zero.sio" -o "$tmp/zero"
run_paths ./zero
echo TEMPORAL_PRECISION_OK plans=36 histories=144 controls=11
