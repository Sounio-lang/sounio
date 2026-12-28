#!/usr/bin/env bash
# Export runnable Linux AArch64 relocation regressions from a Linux x86-64 host.
set -euo pipefail
dest=$(mktemp -d)
trap 'rm -rf "$dest"' EXIT
cd "$(dirname "$0")/../.."
source scripts/lib/resolve_souc.sh
sounio_require_souc
export SOUNIO_STDLIB_PATH=$PWD/stdlib

# 65 x 64 blocks give 4,160 function references, 8,320 string
# references or 16,640 calls, plus entry and reporting instructions.
generate() {
awk -v mode="$1" -v blocks=65 -v size=64 'BEGIN {
 print "fn inc(x:i64) -> i64 { x+1 }"
 print "fn dec(x:i64) -> i64 { x-1 }"
 print "fn apply(f: fn(i64) -> i64, x:i64) -> i64 { f(x) }"
 for(i=0;i<blocks;i++){
   print "fn block"i"(base:i64) -> i64 with IO, Mut { var v = base"
   for(j=0;j<size;j++){
     if(mode=="mixed" || mode=="refs") print "v = apply("(j%4==3?"dec":"inc")",v)"
     if(mode=="mixed" || mode=="data") print "print(\"a\") print(\"b\")"
     if(mode=="mixed" || mode=="calls") print "v = inc(v)"
     if(mode=="calls") print "v = inc(v) v = inc(v) v = inc(v)"
   }
   print "v }"
 }
 print "fn main() -> i64 with IO, Mut { var v:i64 = 0"
 for(i=0;i<blocks;i++) print "v = block"i"(v)"
 print "print_int(v) print(\"\\n\") 0 }"
}'
}

for mode in mixed calls data refs;do
    generate "$mode" >"$dest/$mode.sio"
    case "$mode" in
        calls) echo 16640 ;;
        refs) echo 2080 ;;
        mixed|data)
            for ((i=0;i<4160;i++));do printf ab;done
            if [[ $mode == mixed ]];then echo 6240;else echo 0;fi ;;
    esac >"$dest/$mode.expected"
done
cat >"$dest/power.sio" <<'SIO'
fn power(a:f64,b:f64) -> f64 { pow(a,b) }
fn main() -> i64 with IO {
    let x = power(3.0,4.0)
    print_int(x as i64)
    print("\n")
    0
}
SIO
cat >"$dest/declared.sio" <<'SIO'
extern "C" {
    fn pow(x: f64, y: f64) -> f64;
    fn tgamma(x: f64) -> f64;
}
fn values(a:f64,b:f64) -> i64 {
    let p = pow(a,b)
    let g = tgamma(a+b)
    (p + g + 0.5) as i64
}
fn main() -> i64 with IO {
    print_int(values(3.0,4.0)) print("\n")
    0
}
SIO
echo 81 >"$dest/power.expected"
echo 801 >"$dest/declared.expected"
for mode in mixed calls data refs power declared;do
    "$SOUC_BIN" build "$dest/$mode.sio" --target aarch64-linux -o "$dest/$mode"
done

# Confirm the C aliases were resolved to actual libm imports.
readelf -dW "$dest/declared" | grep -F '[libm.so.6]'
for name in pow tgamma;do
    readelf -rW "$dest/declared" | grep -E "R_AARCH64_GLOB_DAT.* $name "
done
runner=()
if [[ $(uname -sm) != 'Linux aarch64' ]];then
    : "${QEMU_LD_PREFIX:?provide an AArch64 Linux sysroot including libm}"
    runner=(qemu-aarch64)
fi
for name in calls refs data mixed power declared;do
    timeout 30 "${runner[@]}" "$dest/$name" | cmp "$dest/$name.expected" -
    echo "$name matched"
done
echo 'ARM64_RELOCATIONS_OK programs=6'
