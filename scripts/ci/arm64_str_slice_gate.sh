#!/usr/bin/env bash
# Exercise the modular Linux backend with both arity tags.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/resolve_souc.sh
sounio_require_souc
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp tests/run-pass/madaros_str_slice_end_arg.sio "$tmp/arity.sio"
cat >"$tmp/ranges.sio" <<'SIO'
fn show(s:string, first:i64, last:i64) -> i64 with IO, Mut, Div, Panic, Alloc {
    let part = str_slice(s,first,last)
    print("[") print(part) print("]\n")
    0
}
fn main() -> i64 with IO, Mut, Div, Panic, Alloc {
    let a = str_concat("01234","56789")
    show(a,0,20)
    show(a,8,14)
    show(a,8,5)
    show(a,10,10)
    show("",0,1)
    print(str_concat(str_slice(a,0,1),str_slice(a,9))) print("\n")
    0
}
SIO
printf '[0123456789]\n[89]\n[]\n[]\n[]\n09\n' >"$tmp/expected"
for arch in host arm;do
    opts=() run=()
    if [[ $arch == arm ]];then opts=(--target aarch64-linux);run=(qemu-aarch64);fi
    for p in arity ranges;do
        "$SOUC_BIN" build "$tmp/$p.sio" "${opts[@]}" -o "$tmp/$p" >"$tmp/build.log" 2>&1 || { tail -16 "$tmp/build.log";exit 1; }
        timeout 10 "${run[@]}" "$tmp/$p" >"$tmp/$arch-$p"
    done
    grep -qx 'bad=0' "$tmp/$arch-arity"
    diff -u "$tmp/expected" "$tmp/$arch-ranges"
done
diff -u "$tmp/host-arity" "$tmp/arm-arity"
echo "Both str_slice forms matched across Linux x86-64 and AArch64"
