#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/resolve_souc.sh
sounio_require_souc
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export SOUNIO_STDLIB_PATH="$PWD/stdlib" LEAN_PATH="$tmp"
lean4() { "${LEAN_BIN:-lean}" -DwarningAsError=true "$@"; }
version=$(sed 's/.*:v//' formal/lean-toolchain)
[[ $(lean4 --version) == "Lean (version $version,"* ]]
lean4 -o "$tmp/HistoryPolynomial.olean" formal/HistoryPolynomial.lean | tee "$tmp/axioms"
[[ $(grep -c "^'HistoryPolynomial\." "$tmp/axioms") == 9 ]]
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/axioms";then exit 1;fi
printf 'import HistoryPolynomial\n#eval HistoryPolynomial.rows\n' >"$tmp/Rows.lean"
lean4 "$tmp/Rows.lean" >"$tmp/rows"
[[ $(wc -l <"$tmp/rows") == 24 ]]
cp tests/compiler/history_polynomial/*.sio "$tmp/"
sed -n '2,5p' tests/compiler/robust_many/temporal.expected >"$tmp/base"
target=()
runner=()
case ${1:---native} in
    --native) ;;
    --arm64) target=(--target aarch64-linux);runner=(qemu-aarch64);;
    *) exit 2;;
esac
build() {
    rm -f "$tmp/exe"
    timeout 45 "$SOUC_BIN" build "$tmp/$1.sio" "${target[@]}" -o "$tmp/exe" >"$tmp/log" 2>&1
}
replay() {
    build "$1" || { tail -20 "$tmp/log";exit 1; }
    (
        cd "$tmp"
        for bits in 00 01 10 11;do
            printf '0123456%s' "$bits" >bits.dat
            timeout 10 "${runner[@]}" ./exe
        done >actual
        diff -u "$2" actual
    )
}
replay cancel base
# A fourth power survives through an imported call but disappears from the
# query. The measured value and every precision field must remain unchanged.
sed 's/cubic_delta(x,y,z)/power4(x)-(x*x)*(x*x)/' "$tmp/cancel.sio" >"$tmp/quartic.sio"
replay quartic base
echo 'Cubic and quartic cancellation preserved all nine precision fields'
for degree in 3 4 7 16 31 62;do
    awk -v d="$degree" '$1==d {print $2,$3}' "$tmp/rows" >"$tmp/want"
    [[ $(wc -l <"$tmp/want") == 4 ]]
    sed -e '/let extra/,$d' -e 's/100+/1+/g' "$tmp/cancel.sio" >"$tmp/live.sio"
    cat >>"$tmp/live.sio" <<SIO
    let a = available_by(h2,raised$degree(x)-raised$degree(x)+raised$degree(y),10)
    let b = available_by(h2,raised$degree(x)-raised$degree(y),10)
    let first = require_available(h2,a)
    let second_value = require_available(h2,b)
    let receipt = close_filtration(h2)
    print_int(first) print(" ") print_int(second_value) print("\\n")
    0
}
SIO
    {
        echo "pub fn raised$degree(x:i64) -> i64 {"
        echo '    let p1 = x'
        for ((i=2;i<=degree;i++));do echo "    let p$i = p$((i-1))*x";done
        echo "    p$degree }"
    } >>"$tmp/powers.sio"
    replay live want
done
echo 'Lean matched 24 polynomial histories through degree 62'
reject() {
    local rc=0
    sed "$2" "$tmp/cancel.sio" >"$tmp/bad.sio"
    if cmp -s "$tmp/cancel.sio" "$tmp/bad.sio";then exit 1;fi
    build bad || rc=$?
    if [[ $rc != 1 || -e "$tmp/exe" ]] || ! grep -Fq 'error[E476]' "$tmp/log";then
        echo "expected E476 for $1";tail -16 "$tmp/log";exit 1
    fi
}
reject cubic 's/cubic_delta(x,y,z)/x*y*z/'
reject repeated 's/cubic_delta(x,y,z)/x*x*x/'
reject quartic 's/cubic_delta(x,y,z)/power4(z)/'
reject equal_readings 's/cubic_delta(x,y,z)/x*x*y-x*x*z/'
reject mixed 's/cubic_delta(x,y,z)/other-other/'
reject future 's/100+bit/100+bit+other-other/'
reject overflow 's/cubic_delta(x,y,z)/power4(100000)-power4(100000)/'
echo 'Seven remainder, source identity, provenance and overflow controls passed'
# The pre-polynomial compiler required these ceilings even for terms with
# zero net sensitivity. Compare every field, including covariance axes.
sed -e '/let policy/i\    let sum = available_by(h2,x+y,0)\n    let projected = require_available(h2,sum)' \
    -e 's/cubic_delta(x,y,z)/projected*projected-projected*projected/' "$tmp/cancel.sio" >"$tmp/limit.sio"
sed '/let policy/i\    let middle = available_by(h2,x+projected-projected,10)\n    let axis = require_available(h2,middle)' "$tmp/limit.sio" |
    sed 's/x\*x-x\*y+z\*z+projected\*projected-projected\*projected/axis*axis-x*y+z*z/' >"$tmp/transitive.sio"
sed 's/z\*z+cubic_delta(x,y,z)/z*z-z*z/' "$tmp/cancel.sio" >"$tmp/listed.sio"
cat >"$tmp/limit.expected" <<'ROWS'
2 10000 0 0 4 840000 809 809 652864 0 0
2 10101 0 0 4 840000 809 809 652864 0 0
2 10101 0 0 4 840000 809 809 652864 0 0
2 10201 0 0 4 840000 809 809 652864 0 0
ROWS
cat >"$tmp/listed.expected" <<'ROWS'
2 0 7 5 10 130682 766 1220 584536 0 27
2 -100 7 5 10 130682 766 1220 584536 0 27
2 101 7 5 10 130682 766 1220 584536 0 27
2 0 7 5 10 130682 766 1220 584536 0 27
ROWS
replay limit limit.expected
replay transitive limit.expected
replay listed listed.expected
echo 'Direct and transitive ceilings and canceled source reachability preserved'
sed '/let left/,$d' "$tmp/cancel.sio" >"$tmp/minimum.sio"
cat >>"$tmp/minimum.sio" <<'SIO'
    let delta = available_by(h1,(0-9223372036854775807-1)-(0-9223372036854775807-1),10)
    let value = require_available(h1,delta)
    let receipt = close_filtration(h2)
    print_int(value) print("\n")
    0
}
SIO
printf '0\n0\n0\n0\n' >"$tmp/zero.expected"
replay minimum zero.expected
# A zero domain isolates coefficient overflow from endpoint overflow.
reject absent_minimum 's/100+bit/0/; s/cubic_delta(x,y,z)/0-((0-9223372036854775807-1)*x)/'
echo 'Minimum minus minimum accepted and unrepresentable subtraction rejected'

# Keep runtime values exactly 0 or 1. These failures must come from the
# symbolic arithmetic, independently of the interval endpoints.
{
    echo 'pub fn tower(x:i64) -> i64 {'
    echo '    let t0 = x'
    for ((i=1;i<=63;i++));do echo "    let t$i = t$((i-1))*t$((i-1))";done
    echo '    t63 }'
} >>"$tmp/powers.sio"
reject exponent 's/100+bit/1/; s/cubic_delta(x,y,z)/tower(x)-tower(x)/'
reject add_coeff 's/100+bit/0/; s/cubic_delta(x,y,z)/(9223372036854775807*x+x)*0/'
reject mul_coeff 's/100+bit/0/; s/cubic_delta(x,y,z)/(3037000500*x)*(3037000500*x)*0/'
sed -e 's/100+bit/1/' -e 's/cubic_delta(x,y,z)/tower(x)-tower(x)/' "$tmp/cancel.sio" >"$tmp/near.sio"
sed -i 's/^    t63 }/    t62 }/; /let t63 =/d' "$tmp/powers.sio"
# No precision query on this control. Exercise large
# exponents at the last legal doubling without conflating solver feasibility.
sed -i '/let u = robust_precision_milli/,$d' "$tmp/near.sio"
cat >>"$tmp/near.sio" <<'SIO'
    let receipt = close_filtration(h2)
    print_int(result) print("\n")
    0
}
SIO
printf '9901\n10101\n9901\n10101\n' >"$tmp/near.expected"
replay near near.expected
echo 'Checked coefficient accumulation, multiplication and exponent doubling passed'
# Adjacent representable coefficient values with exactly the same domain.
sed 's/available_by(h1,1,10)/available_by(h1,0,10)/; s/tower(x)-tower(x)/(9223372036854775806*x+x)*0+(3037000499*x)*(3037000499*x)*0/' "$tmp/near.sio" >"$tmp/coeff.sio"
grep -Fq '9223372036854775806*x' "$tmp/coeff.sio"
printf '10000\n10201\n10000\n10201\n' >"$tmp/coeff.expected"
replay coeff coeff.expected
echo 'Adjacent legal coefficients passed at zero input'
