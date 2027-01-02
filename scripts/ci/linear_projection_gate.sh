#!/usr/bin/env bash
# ADR-009. Compare field paths with an independent Lean prefix model.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/gate_assert.sh
source scripts/lib/classify_compile.sh
gate_name linear_projection
source scripts/lib/resolve_souc.sh
sounio_require_souc
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export LEAN_PATH="$tmp"
lean4() { "${LEAN_BIN:-lean}" -DwarningAsError=true "$@"; }
version=$(sed 's/.*:v//' formal/lean-toolchain)
[[ $(lean4 --version) == "Lean (version $version,"* ]]
lean4 -o "$tmp/LinearEvidenceProjection.olean" formal/LinearEvidenceProjection.lean | tee "$tmp/audit"
require_nonempty_file "$tmp/audit" "empty Lean report for LinearEvidenceProjection"
reports=$(count_matches "^'LinearEvidenceProjection\." "$tmp/audit")
[[ $reports -eq 17 ]] || gate_fail "expected 17 LinearEvidenceProjection axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/audit";then exit 1;fi
printf 'import LinearEvidenceProjection\n#eval LinearEvidenceProjection.rows\n' >"$tmp/rows.lean"
lean4 "$tmp/rows.lean" >"$tmp/reference"
target=()
runner=()
case ${1:---native} in
    --native) ;;
    --arm64) target=(--target aarch64-linux)
        if [[ $(uname -m) != aarch64 ]];then runner=(qemu-aarch64);fi ;;
    *) exit 2 ;;
esac
src=examples/epistemic/parallel_evidence/projection.sio
file=$tmp/client.sio
build() {
    rm -f "$tmp/main"
    "$SOUC_BIN" build "$file" "${target[@]}" -o "$tmp/main" >"$tmp/log" 2>&1
}
check() {
    build || { cat "$file" "$tmp/log";exit 1; }
    timeout 12 "${runner[@]}" "$tmp/main" >"$tmp/got"
    printf '%s\n' "$1" | cmp - "$tmp/got"
}
reject() {
    local rc=0
    build || rc=$?
    if [[ $rc != 1 ]] || ! sounio_expect_refusal "$rc" "$tmp/log" "$tmp/main" "$1"; then
        cat "$file" "$tmp/log"
        echo "expected $1" >&2
        exit 1
    fi
}
cp "$(dirname "$src")/instruments.sio" "$tmp/"
cp "$src" "$file"
check '2326 2326'
sed '/^fn read_run/,$d' "$src" >"$tmp/base"
cat >>"$tmp/base" <<'SIO'
fn main() -> i64 with Epistemic, IO, Mut {
    let r = Run { a:acquire(1), b:acquire(2) }
SIO
program() {
    { cat "$tmp/base";printf '    %s\n    0\n}\n' "$1"; } >"$file"
}
ops=('instrument_a(r.a.primary)' 'instrument_b(r.a.backup)' 'instrument_a(r.b.primary)' 'instrument_b(r.b.backup)' 'pair(r.a)' 'pair(r.b)')
yes=0
no=0
while read -r i j valid score suffix; do
    expr="(${ops[i]} * 100 + ${ops[j]})"
    for ((k=0;k<${#suffix};k++)); do
        expr="($expr * 100 + ${ops[${suffix:k:1}]})"
    done
    program "print_int($expr) print(\"\\n\")"
    if ((valid));then
        check "$score"
        yes=$((yes+1))
    else
        reject E039
        no=$((no+1))
    fi
done <"$tmp/reference"
[[ $yes == 22 && $no == 14 ]]
echo "PROJECTION_PREFIX_OK executed=$yes rejected=$no"
program 'let x = instrument_a(r.a.primary)
    print_int(x + pair(r.b))'
reject E040
program 'let x = instrument_a(r.a.primary)
    let moved = r
    print_int(x + pair(moved.a) + pair(moved.b))'
reject E039
program 'let x = if true { instrument_a(r.a.primary) } else { instrument_b(r.a.backup) }
    print_int(x + instrument_b(r.a.backup) + pair(r.b))'
reject E040
program 'let x = if true { instrument_a(r.a.primary) + instrument_b(r.b.backup) } else { instrument_b(r.b.backup) + instrument_a(r.a.primary) }
    print_int(x + instrument_b(r.a.backup) + instrument_a(r.b.primary)) print("\n")'
check 13
program 'let f = || -> i64 with Epistemic { instrument_a(r.a.primary) }
    let x = instrument_b(r.a.backup) + pair(r.b)
    print_int(x + f()) print("\n")'
check 31
sed 's/x + f()/x + f() + f()/' "$file" >"$tmp/twice"
cp "$tmp/twice" "$file"
reject E039
program 'let x = instrument_a(r.a.primary)
    var i:i64 = 0
    while i < 2 { i = i+1 }
    print_int(x + instrument_b(r.a.backup) + pair(r.b)) print("\n")'
check 31
program 'var i:i64 = 0
    while i < 2 { let x = instrument_a(r.a.primary) i = i+1 }
    print_int(pair(r.a) + pair(r.b))'
reject E039
echo 'PROJECTION_FLOW_OK'
# Exact regression from the nested projection report, plus observations
# that must leave the strict field live after a call.
cat >"$tmp/header" <<'SIO'
linear struct Entry { value:i64 }
linear struct Pair { left:Entry, right:Entry }
linear struct Batch { group:Pair, control:Entry }
fn take(x:Entry) -> i64 { x.value }
fn inspect(x:&Entry) -> i64 { x.value }
fn both(x:&Entry,y:Entry) -> i64 { inspect(x)+take(y) }
fn take_pair(p:Pair) -> i64 { take(p.left)+take(p.right) }
fn read_and_take(x:&Entry,p:Pair) -> i64 { inspect(x)+take_pair(p) }
fn sum(b:Batch) -> i64 {
SIO
cat >"$tmp/footer" <<'SIO'
}
fn main() -> i64 with IO {
    let p = Pair { left:Entry { value:11 }, right:Entry { value:22 } }
    print_int(sum(Batch { group:p, control:Entry { value:33 } })) print("\n")
    0
}
SIO
body() {
    { cat "$tmp/header";printf '    %s\n' "$1";cat "$tmp/footer"; } >"$file"
}
body 'let first = take(b.group.left)
    let control = take(b.control)
    first + control + take(b.group.right)'
check 66
body 'inspect(&b.group.left) + take(b.group.left) + take(b.control) + take(b.group.right)'
check 77
body 'take(b.group.left) + inspect(&b.control) + take(b.control) + take(b.group.right)'
check 99
body 'both(&b.group.left,b.control) + take_pair(b.group)'
check 77
body 'inspect(&b.group.left) + take(b.control) + take(b.group.right)'
reject E040
body 'take(b.group.left) + inspect(&b.group.left) + take(b.control) + take(b.group.right)'
reject E039
body 'both(&b.group.left,b.group.left) + take(b.control) + take(b.group.right)'
reject E038
body 'read_and_take(&b.group.left,b.group) + take(b.control)'
reject E038
body 'let t = (b.group,b.control)
    take(t.0.right) + take(t.1) + take(t.0.left)'
check 66
echo 'PROJECTION_LOANS_OK'
body 'let f = || -> i64 { inspect(&b.group.left) }
    let x = take(b.control)
    let initial = f()
    initial + x + take_pair(b.group)'
check 77
body 'let x = take(b.control)
    let f = || -> i64 { inspect(&b.group.left) }
    let y = take(b.group.right)
    f() + x + y + take(b.group.left)'
check 77
body 'let f = || -> i64 { inspect(&b.group.left) }
    let x = take(b.group.left)
    x + f() + take(b.group.right) + take(b.control)'
reject E039
body 'let f = || -> i64 { inspect(&b.group.left) }
    let x = take_pair(b.group)
    x + f() + take(b.control)'
reject E039
body 'let f = || -> i64 { inspect(&b.group.left) + inspect(&b.group.right) }
    let x = take(b.group.left)
    x + f() + take(b.group.right) + take(b.control)'
reject E039
body 'let f = || -> i64 { inspect(&b.group.left) }
    let g = || -> i64 { f() }
    let x = take(b.group.left)
    x + g() + take(b.group.right) + take(b.control)'
reject E039
echo 'PROJECTION_READS_OK'
