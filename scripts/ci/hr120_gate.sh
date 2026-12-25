#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/../.."
: "${MADAROS_RAW_BIN:?use rebuilt HR12 Madaros}"
export SOUNIO_MADAROS_BIN="$MADAROS_RAW_BIN" SOUNIO_STDLIB_PATH="$PWD/stdlib"
source scripts/lib/resolve_souc.sh
set -u
ulimit -Ss 1048576
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
src=examples/fpga/hr120_recover.sio
"$SOUC_BIN" check "$src"
"$SOUC_BIN" compile "$src" -t fpga-u250 -o "$tmp/top.cpp"
"$MADAROS_RAW_BIN" build "$src" -o "$tmp/native"
chmod +x "$tmp/native"
"$tmp/native"
g++ -O2 -fsanitize=undefined -fno-sanitize-recover=all "$tmp/top.cpp" scripts/ci/hr120/tb.cpp -o "$tmp/test"
"$tmp/test"
# Keep the three-frame Vitis testbench byte-stable. Exercise the valid
# x=0 witness from HR-C.1 separately, without requiring invalid pairings
# to remain accepted by future kernels.
g++ -std=c++17 -O2 -fsanitize=undefined,bounds -fno-sanitize-recover=all \
    "$tmp/top.cpp" tests/hardware/hr120_frame_witness.cpp -o "$tmp/witness"
"$tmp/witness"
python3 -B scripts/ci/hr120_test.py "$tmp"
python3 -B tools/ir/certify_inverse.py "$src" "$tmp/Certificate.lean"
cmp "$tmp/Certificate.lean" tests/fixtures/hr120/Certificate.lean
cd formal
export LEAN_PATH="$tmp"
for m in SCInformation{Contract,Inverse,Affine,Recovery,Pipeline,Packed,Frame}; do
    lean -o "$tmp/$m.olean" "$m.lean"
done
{ echo 'import SCInformationFrame'
  cat "$tmp/Certificate.lean"
  python3 - "$tmp/top.cpp" <<'PYEND'
import pathlib, re, sys
src = pathlib.Path(sys.argv[1]).read_text()
for name in "abck":
    literal, = re.findall(r"const unsigned long long " + name + r" = (0x[0-9a-f]{16})ULL;", src)
    print(f"def coeff_{name} : BitVec 64 := {literal}")
PYEND
  cat <<'LEAN'
open Sounio.SCInformationFrame
theorem hr120_frame (s : Data 16385) (x : BitVec 64) :
    let f := step input0 saved0 output0 none 0 s x
    step input0 saved0 output0 f.1 1 (f.2.getD (fun _ => 0)) x = (none, some s) :=
  (Sounio.SCInformationFrame.roundtrip optimal0 s x).2.2
open Sounio.SCInformationPipeline Sounio.SCInformationAffine
theorem hr120_words (s x : BitVec 64) :
    ((coeff_k * (execute input0 s x - (coeff_b * x + coeff_c))) >>> 9) |||
      ((s >>> 55) <<< 55) = s := by
  have h : execute input0 s x = coeff_a * s + (coeff_b * x + coeff_c) := by
    rw [← collapse_correct, normalized]
    rfl
  rw [h]
  exact Sounio.SCInformationFrame.join 9 (by decide) s coeff_a _ coeff_k (by decide)
#print axioms hr120_words
#print axioms hr120_frame
#print axioms Sounio.SCInformationFrame.reject
LEAN
} >"$tmp/Audit.lean"
lean "$tmp/Audit.lean" | tee "$tmp/axioms"
python3 - "$tmp/axioms" <<'PYEND'
from pathlib import Path
import re, sys
names = ["optimal0", "packed0", "hr120_words", "hr120_frame", "Sounio.SCInformationFrame.reject"]
for name, line in zip(names, Path(sys.argv[1]).read_text().splitlines(), strict=True):
    if line == f"'{name}' does not depend on any axioms":
        continue
    match = re.fullmatch(re.escape(f"'{name}' depends on axioms: ") + r"\[(.+)\]", line)
    if not match or set(match[1].split(", ")) - {"propext", "Classical.choice", "Quot.sound"}:
        raise SystemExit(f"unexpected axiom footprint for {name}: {line}")
PYEND
echo HR120_LEAN_PASS
