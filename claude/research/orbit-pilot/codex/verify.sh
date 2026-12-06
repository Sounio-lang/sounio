#!/usr/bin/env bash
# Run at the pinned source root. Tests are small and do not build a compiler.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd); e="$d/evidence"
w=$(mktemp -d); trap 'rm -rf "$w"' EXIT
export SOUNIO_SOUC_ENGINE=madaros SOUNIO_STDLIB_PATH="$PWD/stdlib"
./bin/souc check "$d/orbit_slice.sio" >"$e/slicer-check.stdout" 2>"$e/slicer-check.stderr"
./bin/souc compile "$d/orbit_slice.sio" -o "$w/sio" >"$e/slicer-compile.stdout" 2>"$e/slicer-compile.stderr"
grep -q '^Madaros v' "$e/slicer-compile.stdout"
g++ -std=c++23 -O2 -Wall -Wextra -pedantic "$d/orbit_slice.cpp" -o "$w/cpp"
SOUNIO_NV2_SYMBOL_MAP="$e/small.map" ./bin/souc compile examples/hello.sio -o "$e/small.elf" >"$e/compile.stdout" 2>"$e/compile.stderr"
grep -q '^Madaros v' "$e/compile.stdout"
"$e/small.elf" >"$e/small.stdout" 2>"$e/small.stderr"
grep -Fxq 'Hello, Sounio' "$e/small.stdout"
readelf -hlW "$e/small.elf" >"$e/small.readelf"
for lang in cpp sio; do
    "$w/$lang" "$e/small.elf" "$e/small.map" >"$e/$lang.table"
    "$w/$lang" classify "$e/$lang.table" "$e/$lang.table" >"$e/$lang.classes"
done
cmp "$e/"{cpp,sio}.table
cmp "$e/"{cpp,sio}.classes
# Validate every digest AND the address conversion against GNU binutils/coreutils.
read -r off base len < <(awk '$1=="LOAD" && / R E /{print $2,$3,$5}' "$e/small.readelf")
entry=$(awk '/Entry point address:/{print $4}' "$e/small.readelf")
last=$((base)); n=0
while read -r name start size hash; do
    [[ $start == "$last" && $hash == "$(dd if="$e/small.elf" bs=1 skip=$((off+start-base)) count="$size" status=none | sha256sum | cut -d' ' -f1)" ]]
    last=$((start+size)); ((++n))
done < "$e/sio.table"
[[ $last -eq $((entry)) ]]
printf 'mapped_rows=%d mapped_bytes=%d rx_bytes=%d entry_trampoline_bytes=%d\n' "$n" "$((entry-base))" "$((len))" "$((base+len-entry))"
# Fake map boundaries exercise standard padding cutovers, including zero-width slots.
for size in 0 1 55 56 63 64 65 119 120; do
    printf '%x probe\n%x tail\n' "$((base))" "$((base+size))" >"$w/maps"
    expected=$(dd if="$e/small.elf" bs=1 skip=$((off)) count="$size" status=none | sha256sum | cut -d' ' -f1)
    for lang in cpp sio; do
        "$w/$lang" "$e/small.elf" "$w/maps" >"$w/test"
        [[ $(head -1 "$w/test") == "probe $((base)) $size $expected" ]]
    done
done
# Independent hand labels. The nth copy of a name has a separate identity.
a=$(printf 'a%.0s' {1..64}); b=$(printf 'b%.0s' {1..64}); c=$(printf 'c%.0s' {1..64})
for i in {0..5}; do
    settled=$b; ((i>0)) || settled=$a
    cycle=$a; ((i%2==0)) || cycle=$b
    changing=$a; ((i<5)) || changing=$c
    { echo "dup 0 2 $a"; echo "dup 2 2 $settled"; echo "cycle 4 2 $cycle"; echo "drift 6 2 $changing"
      if ((i!=2)); then echo "partial 8 2 $b"; fi; } >"$w/g$i"
done
printf '%s\n' 'dup fixed' 'dup#2 settled-gen3' 'cycle period-2-from-gen2' 'drift changing' 'partial membership-change' >"$w/expected"
for lang in cpp sio; do
    "$w/$lang" classify "$w"/g{0..5} >"$w/classes"
    cmp "$w/expected" "$w/classes"
    "$w/$lang" classify "$w/g0" - - "$w/g3" >"$w/censored"
    [[ $(awk '$2!="censored"{n++} END{print n+0}' "$w/censored") == 0 && $(wc -l < "$w/censored") == 5 ]]
done
# Keep the exact tested executable for embedding in the batch files.
cp "$w/sio" "$e/orbit_slice.madaros"
cp "$w/cpp" "$e/orbit_slice.cxx23"
echo 'Independent table hashes, SHA padding, fixed, settling, cycle, changing, membership and timeout checks passed.'
