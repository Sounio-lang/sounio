#!/usr/bin/env bash
# L11/B1 gate: native NIfTI-1/2 reader/writer with typed header units.
#   1. the station test passes (typed units, scaling, qform/sform, writers)
#   2. a TR in s used as a voxel size in mm does not type-check (E041)
#   3. the generated fixtures are byte-identical to the twin generator
#   4. an independent C++23 twin agrees with the Sounio decode of every
#      fixture (header values <= 1e-12, voxel payloads bit for bit)
#   5. the comparison itself can fail: a flipped voxel byte must be refused
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
source "$ROOT_DIR/scripts/lib/resolve_souc.sh"
sounio_require_souc
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
FX=tests/fixtures/fmri
fail() { echo "[b1-gate] FAIL: $*" >&2; exit 1; }

echo "== L11/B1 NIfTI gate =="
"$SOUC_BIN" check stdlib/fmri/nifti.sio >"$TMP_DIR/check.log" 2>&1 || { cat "$TMP_DIR/check.log" >&2; fail "module check"; }
"$SOUC_BIN" run tests/stdlib/fmri/test_b1_nifti.sio >"$TMP_DIR/test.log" 2>&1 || { tail -30 "$TMP_DIR/test.log" >&2; fail "station test"; }
grep -q B1_NIFTI_OK "$TMP_DIR/test.log" || fail "station test marker"
echo "[b1-gate] station test PASS"

if "$SOUC_BIN" check tests/compile-fail/fmri_nifti_tr_as_voxel_mm.sio >"$TMP_DIR/cf.log" 2>&1; then fail "fmri_nifti_tr_as_voxel_mm was accepted"; fi
grep -qF 'error[E041]: unit mismatch in call argument' "$TMP_DIR/cf.log" || { cat "$TMP_DIR/cf.log" >&2; fail "fmri_nifti_tr_as_voxel_mm refused for another reason"; }
echo "[b1-gate] fmri_nifti_tr_as_voxel_mm refused (E041) PASS"

g++ -std=c++23 -O2 -ffp-contract=off -Wall -Wextra -Werror tests/stdlib/fmri/twins/b1_nifti_twin.cpp -o "$TMP_DIR/twin"
mkdir "$TMP_DIR/fx"; "$TMP_DIR/twin" fixtures "$TMP_DIR/fx"
for f in scaled_int16_nifti1.nii qform_rot_nifti1.nii be_float32_nifti2.nii; do
  cmp "$TMP_DIR/fx/$f" "$FX/$f" || fail "fixture $f differs from the generator"
done
echo "[b1-gate] fixtures are the generator output PASS"

"$SOUC_BIN" compile benchmarks/fmri/nifti_b1_eval.sio -o "$TMP_DIR/eval" >"$TMP_DIR/compile.log" 2>&1 || { tail -30 "$TMP_DIR/compile.log" >&2; fail "driver compile"; }
chmod +x "$TMP_DIR/eval"
for f in tiny_real_slice_nifti1.nii tiny_real_slice_nifti2.nii scaled_int16_nifti1.nii qform_rot_nifti1.nii be_float32_nifti2.nii; do
  "$TMP_DIR/eval" "$FX/$f" "$TMP_DIR/$f.f64" >"$TMP_DIR/$f.log" || { cat "$TMP_DIR/$f.log" >&2; fail "driver run $f"; }
  "$TMP_DIR/twin" verify "$FX/$f" "$TMP_DIR/$f.f64" || fail "twin disagree $f"
done
echo "[b1-gate] twin agrees on all fixtures PASS"

# 5. sabotage: flip one byte inside the voxel block of the scaled dump
# (voxel 5, second mantissa byte) and require refusal.
cp "$TMP_DIR/scaled_int16_nifti1.nii.f64" "$TMP_DIR/s.f64"
offset=$((8 * (25 + 5) + 2))
byte=$(od -An -tu1 -j "$offset" -N1 "$TMP_DIR/s.f64")
printf "%b" "$(printf '\\%03o' "$((byte ^ 64))")" | dd of="$TMP_DIR/s.f64" bs=1 seek="$offset" conv=notrunc status=none
if "$TMP_DIR/twin" verify "$FX/scaled_int16_nifti1.nii" "$TMP_DIR/s.f64" >"$TMP_DIR/sab.log" 2>&1; then fail "sabotaged values accepted"; fi
grep -q "MISMATCH voxel" "$TMP_DIR/sab.log" || { cat "$TMP_DIR/sab.log" >&2; fail "sabotage refused for another reason"; }
echo "[b1-gate] sabotage refused PASS"
echo "FMRI_B1_NIFTI_GATE_PASS"
