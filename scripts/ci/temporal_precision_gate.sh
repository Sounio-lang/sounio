#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/gate_assert.sh
gate_name temporal_precision
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
src=tests/compiler/robust_many
table=$src/temporal.expected
original=$src/temporal_robust_many.sio
base=RhoP250,RhoP750
pairwise=false
if [[ ${1:-} == --box ]]; then
    shift
    pairwise=true
    table=$src/box.expected
    original=$src/temporal_robust_box.sio
    base=RhoN400,RhoP200,RhoP100,RhoP500,RhoN100,RhoP300
fi
if [[ ${1:-} == --oracle ]]; then
    dir=${2:?directory containing Lean cases}
    require_nonempty_file "$dir/cases"
    while read -r i shared cap rho budget args; do
        printf '%s %s %s %s %s %s\n' "$i" "$shared" "$cap" "$rho" "$budget" "$args"
        cat "$dir/case$i.expected"
    done <"$dir/cases" >"$tmp/table"
    if $pairwise; then diff -u "$src/box.filters" "$dir/filters"; fi
    diff -u "$table" "$tmp/table"
    exit 0
fi
[[ $# == 0 ]]
source scripts/lib/resolve_souc.sh
sounio_require_souc
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
require_nonempty_file "$table"
cp "$src/temporal_lineage_ops.sio" "$tmp/"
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
    cp "$tmp/want" "$tmp/case$i.expected"
    program=$tmp/case$i.sio
    if $pairwise; then args="$args,500000,300000,200000"; fi
    sed -e "s/,10)\$/,$cap)/" -e "s/,1300)\$/,$budget)/" \
        -e "s/$base/$rho/g" -e "s/1000,500000,300000,200000/$args/g" "$original" >"$program"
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
if $pairwise; then
    # For a diagonal polynomial with positive gradients and rho >= 0
    # the all-caps plan minimizes every cost.
    for n in 4 9 12;do
        # Dense fixed correlations force Bareiss updates. At dimension 9
        # det = 300^8 * 6600 already exceeds a signed machine word.
        pairs=''
        for ((i=0;i<n*(n-1)/2;i++));do
            pairs="${pairs:+$pairs,}RhoP700,RhoP700"
        done
        {
            sed '/    let left/,$d' "$original"
            slots=''
            prices=''
            expr=''
            for ((i=0;i<n;i++));do
                echo "    let token$i = available_by(h2,100+other,10)"
                echo "    let val$i = require_available(h2,token$i)"
                slots="$slots,token$i"
                prices="$prices,1000000"
                expr="${expr:+$expr+}val$i*val$i"
            done
            echo "    let policy = available_by(h2,$expr,100000000)"
            args="policy$slots,80000000$prices"
            for field in "$n" "$((n-1))" "$((n+3))";do
                echo "    let out$field = robust_precision_milli::<$pairs>($args,$field)"
            done
            echo '    let receipt = close_filtration(h2)'
            echo "    print_int(out$n) print(\" \") print_int(out$((n-1))) print(\" \") print_int(out$((n+3)))"
            echo '    print("\n")'
            echo '    0'
            echo '}'
        } >"$tmp/many$n.sio"
        for _ in {1..4};do echo "$((90910*n)) 10 $((2020*2020*n*(10+7*(n-1))/10))";done >"$tmp/many$n.expected"
    done
    # Reorder roots, prices and intervals together. Covariance reports
    # use the policy axes, while the first three fields track the new order.
    sed "s/$base/RhoP100,RhoP500,RhoN400,RhoP200,RhoN100,RhoP300/g;s/left,right,extra/left,extra,right/g;s/300000,200000/200000,300000/g" "$original" >"$tmp/reorder.sio"
    awk '{t=$4;$4=$5;$5=t;print}' "$tmp/case0.expected" >"$tmp/reorder.expected"
    # 0.6 common + a diagonally dominant residual. Each of the six
    # upper endpoints has its own value. Positive slopes select all six.
    mixed=RhoP600,RhoP610,RhoP600,RhoP620,RhoP600,RhoP630,RhoP600,RhoP640,RhoP600,RhoP650,RhoP600,RhoP660
    sed "s/::<.*>(policy/::<$mixed>(policy/g" "$tmp/many4.sio" >"$tmp/mixed.sio"
    for _ in {1..4};do echo "363640 10 $((2020*2020*(4000+2*3810)/1000))";done >"$tmp/mixed.expected"
    for name in mixed reorder many4 many9 many12; do
        cp "$tmp/$name.expected" "$tmp/want"
        "$SOUC_BIN" build "$tmp/$name.sio" -o "$tmp/$name" >"$tmp/log" 2>&1 || { tail -30 "$tmp/log"; exit 1; }
        run_paths "./$name"
        if [[ ${ROBUST_ARM64:-0} == 1 ]]; then
            "$SOUC_BIN" build "$tmp/$name.sio" --target aarch64-linux -o "$tmp/arm$name" >"$tmp/log" 2>&1 || { tail -30 "$tmp/log"; exit 1; }
            run_paths qemu-aarch64 "./arm$name"
        fi
    done
    box_reject() {
        local rc=0 code=${3:-450}
        local input=${2:-$original}
        sed "$1" "$input" >"$tmp/invalid.sio"
        ! cmp -s "$input" "$tmp/invalid.sio" || exit 1
        timeout 60 "$SOUC_BIN" build "$tmp/invalid.sio" -o "$tmp/bad" >"$tmp/log" 2>&1 || rc=$?
        if [[ $rc != 1 || -e "$tmp/bad" ]] || ! grep -Fq "error[E$code]" "$tmp/log";then
            echo "Expected E$code for $1"
            head -12 "$tmp/log"
            exit 1
        fi
    }
    box_reject 's/RhoN400,RhoP200/RhoP201,RhoP200/g'
    box_reject 's/RhoN100,RhoP300/RhoN100,RhoP1001/g'
    box_reject 's/RhoN100,RhoP300/RhoN100/g'
    box_reject 's/RhoN100,RhoP300/RhoN100,RhoP300,RhoP0,RhoP0/g'
    box_reject 's/RhoP100,RhoP500/RhoP100,RhoN0/g'
    box_reject 's/RhoP700/RhoN126/g' "$tmp/many9.sio"
    box_reject 's/,100000000)$/,9223372036854775807)/' "$tmp/many4.sio" 476
    box_reject "s/$base/RhoP1000,RhoP1000,RhoP500,RhoP500,RhoP499,RhoP499/g"
    # Compare the compiler's sign enumeration with all principal minors
    # of all 8 vertices. Include boxes whose uniform endpoints both pass.
    [[ $(wc -l <"$src/box.filters") == 125 ]]
    ok=0
    bad=0
    while read -r expected bounds;do
        if [[ $expected == true ]];then
            sed "s/$base/$bounds/g" "$original" >"$tmp/valid.sio"
            timeout 60 "$SOUC_BIN" build "$tmp/valid.sio" -o "$tmp/good" >"$tmp/log" 2>&1 ||
                { echo "Unexpected rejection for $bounds";tail -10 "$tmp/log";exit 1; }
            ok=$((ok+1))
        else
            [[ $expected == false ]]
            box_reject "s/$base/$bounds/g"
            bad=$((bad+1))
        fi
    done <"$src/box.filters"
    [[ $ok == 54 && $bad == 71 ]]
    echo TEMPORAL_BOX_OK plans=41 histories=164 boxes=125 invalid=71 controls=8
    exit 0
fi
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
