#!/usr/bin/env bash
# Export runnable Linux AArch64 relocation regressions from a Linux x86-64 host.
set -euo pipefail
dest=$(mktemp -d)
trap 'rm -rf "$dest"' EXIT
cd "$(dirname "$0")/../.."
source scripts/lib/resolve_souc.sh
source scripts/lib/classify_compile.sh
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
cat >"$dest/angles.sio" <<'SIO'
fn scaled(x:f64) -> i64 { (x * 1000.0 + 0.5) as i64 }
pub fn angles(x:f64,y:f64,z:f64) with IO {
    print_int(scaled(tan(x))) print(" ")
    print_int(scaled(atan(x))) print(" ")
    print_int(scaled(asin(x))) print(" ")
    print_int(scaled(acos(x))) print(" ")
    print_int(scaled(tanh(x))) print(" ")
    print_int(scaled(atan2(y,z))) print("\n")
}
SIO
cat >"$dest/angle_main.sio" <<'SIO'
fn main() -> i64 with IO {
    angles(0.5,3.0,4.0)
    0
}
SIO
cat "$dest/angles.sio" "$dest/angle_main.sio" > "$dest/direct.sio"
{ echo 'use angles::angles'; cat "$dest/angle_main.sio"; } > "$dest/imported.sio"
for name in direct imported;do
    echo '546 464 524 1047 462 644' >"$dest/$name.expected"
done
for mode in mixed calls data refs power declared direct imported;do
    "$SOUC_BIN" build "$dest/$mode.sio" --target aarch64-linux -o "$dest/$mode"
done

# This same atan call must be accepted on Linux AArch64. The direct and
# imported programs above also exercise the result under QEMU below.
"$SOUC_BIN" check tests/compile-fail/native_math_without_backend_builtin.sio --target aarch64-linux

# A 4 KiB guest run alone misses overlapping PT_LOAD mappings on
# larger pages. Check the actual emitted offsets and memory extents.
check_loads() {
    local file=$1 page off addr size end count
    LC_ALL=C readelf -lW "$file" >"$dest/headers"
    for page in 4096 16384 65536; do
        end=0
        count=0
        while read -r off addr size; do
            (( size > 0 )) || continue
            if (( (addr-off)%page != 0 || addr/page < end )); then
                echo "incompatible LOAD in $file for page=$page addr=$addr offset=$off" >&2
                return 1
            fi
            end=$(( (addr+size+page-1)/page ))
            count=$((count+1))
        done < <(awk '$1=="LOAD" {print $2,$3,$6}' "$dest/headers")
        (( count > 0 )) || return 1
    done
}
for name in power declared direct imported calls refs data mixed;do
    check_loads "$dest/$name"
done

# Confirm the C aliases were resolved to actual libm imports.
readelf -dW "$dest/declared" | grep -F '[libm.so.6]'
for name in pow tgamma;do
    readelf -rW "$dest/declared" | grep -E "R_AARCH64_GLOB_DAT.* $name "
done
for name in tan atan asin acos tanh atan2;do
    readelf -rW "$dest/imported" | grep -E "R_AARCH64_GLOB_DAT.* $name "
done
runner=()
if [[ $(uname -sm) != 'Linux aarch64' ]];then
    : "${QEMU_LD_PREFIX:?provide an AArch64 Linux sysroot including libm}"
    runner=(qemu-aarch64)
fi
for name in calls refs data mixed power declared direct imported;do
    timeout 30 "${runner[@]}" "$dest/$name" | cmp "$dest/$name.expected" -
    echo "$name matched"
done
# Check a real local BL relocation inside an exported function. Both
# objects and shared libraries must let this independent AAPCS64 caller
# reach answer(39), which calls the private inc function and returns 42.
cat >"$dest/start.s" <<'ASM'
.text
.global _start
_start:
    mov x0, #39
    bl answer
    cmp x0, #42
    cset x0, ne
    mov x8, #93
    svc #0
ASM
clang --target=aarch64-linux-gnu -c "$dest/start.s" -o "$dest/start.o"
for ext in obj so; do
    "$SOUC_BIN" "--emit-$ext" tests/fixtures/hosted/abi.sio --target aarch64-linux -o "$dest/libabi.$ext"
    opts=()
    if [[ $ext == so ]]; then
        opts=(-dynamic-linker /lib/ld-linux-aarch64.so.1 -rpath "$dest")
    fi
    ld.lld -m aarch64elf "${opts[@]}" -o "$dest/test-$ext" "$dest/start.o" "$dest/libabi.$ext"
    timeout 10 "${runner[@]}" "$dest/test-$ext"
    echo "Hosted $ext local call matched"
done

reject() {
    echo "fn main() -> i64 { $1 as i64 }" > "$dest/bad.sio"
    local rc
    rm -f "$dest/bad"
    sounio_capture_rc rc "$dest/bad.log" -- "$SOUC_BIN" build "$dest/bad.sio" --target aarch64-linux -o "$dest/bad"
    sounio_expect_refusal "$rc" "$dest/bad.log" "$dest/bad" "$2" || {
        cat "$dest/bad.log" >&2
        echo "expected $2 for $1, got $SOUNIO_CC_CLASS ($SOUNIO_CC_DETAIL)" >&2
        exit 1
    }
}
reject 'atan2(0.5)' E010
reject 'tan(3)' E009
echo 'ARM64_RELOCATIONS_OK programs=8 rejected=2'
