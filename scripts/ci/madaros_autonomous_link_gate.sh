#!/usr/bin/env bash
# The supplied compiler must link from a clean directory without a seed,
# a wrapper or any compiler/linker on PATH. Inspect the ELF independently.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
raw="${MADAROS_RAW_BIN:?set MADAROS_RAW_BIN to the freshly built Madaros ELF}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
ulimit -s 1048576
ulimit -c 0
readelf -h "$raw" >/dev/null
cp "$raw" "$work/compiler"
cp "$root"/tests/multimodule/madaros_str_slice_end_arg_{leaf,main}.sio "$work/"
cd "$work"

compile() {
    if ! env -i PATH="$work/empty" SOUNIO_MODULE_IR_CACHE_DIR="${3:-}" ./compiler --native-v2-compile "$1" -o "$2" >build.log 2>&1; then
        cat build.log >&2
        exit 1
    fi
    chmod +x "$2"
}
mkdir empty
compile madaros_str_slice_end_arg_main.sio strings
output=$(./strings)
[[ "$output" == $'dir=stdlib/net\ndigit=7\nbad=0' ]] || { echo "$output" >&2; exit 1; }

cat >math_dep.sio <<'SIO'
pub extern "C" from "libm.so.6" {
    fn cbrt(x: f64) -> f64
}
SIO
cat >root.sio <<'SIO'
use math_dep::cbrt
fn main() -> i32 with IO {
    let r = cbrt(27.0)
    if !(r >= 2.999999999999 && r <= 3.000000000001) { return 1 }
    println("LIBM_OK")
    0
}
SIO
compile root.sio cube
dynamic=$(readelf -d cube)
grep -Fq 'Shared library: [libm.so.6]' <<<"$dynamic"
if grep -Fq libkl14b_probe <<<"$dynamic"; then exit 1; fi
output=$(./cube)
[[ "$output" == LIBM_OK ]]

# A second build used to restore a cbrt stub with no provider from SMDC.
mkdir cache
for pass in cold warm; do
    compile root.sio "$pass" "$work/cache"
    output=$("./$pass")
    [[ "$output" == LIBM_OK ]]
done

# Exercise the bootstrap IR linker separately from the native module driver.
ln -s "$root/self-hosted" self-hosted
cat self-hosted/ir/ir.sio self-hosted/linker/{mod,test_linker}.sio >link.sio
echo 'fn main() -> i64 with Mut, Panic, Div, Alloc { test_linker_main() }' >>link.sio
compile link.sio link
./link
echo MADAROS_AUTONOMOUS_LINK_OK
