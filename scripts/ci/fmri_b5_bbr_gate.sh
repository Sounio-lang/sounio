#!/usr/bin/env bash
# L11/B5 gate: FreeSurfer surface geometry + BBR coregistration.
#   1. the station test passes (fixture parse, exact tetrahedron normals,
#      exact contrast on a linear field, fixture recovery within the
#      measured discretization floor, refusals)
#   2. the committed fixtures are byte-identical to the twin generator
#   3. an independent C++23 twin agrees: vertex normals, estimated rigid
#      parameters and cost bookkeeping, plus recovery against truth and
#      the cost-ordering checks
#   4. the comparison itself can fail: a flipped dump byte must be refused
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
source "$ROOT_DIR/scripts/lib/resolve_souc.sh"
sounio_require_souc
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
FX=tests/fixtures/fmri
fail() { echo "[b5-gate] FAIL: $*" >&2; exit 1; }

echo "== L11/B5 BBR gate =="
"$SOUC_BIN" check stdlib/fmri/surface_geom.sio >"$TMP_DIR/check1.log" 2>&1 || { cat "$TMP_DIR/check1.log" >&2; fail "surface_geom check"; }
"$SOUC_BIN" check stdlib/fmri/bbr.sio >"$TMP_DIR/check2.log" 2>&1 || { cat "$TMP_DIR/check2.log" >&2; fail "bbr check"; }
"$SOUC_BIN" run tests/stdlib/fmri/test_b5_bbr.sio >"$TMP_DIR/test.log" 2>&1 || { tail -30 "$TMP_DIR/test.log" >&2; fail "station test"; }
grep -q B5_BBR_OK "$TMP_DIR/test.log" || fail "station test marker"
echo "[b5-gate] station test PASS"

g++ -std=c++23 -O2 -ffp-contract=off -Wall -Wextra -Werror tests/stdlib/fmri/twins/b5_bbr_twin.cpp -o "$TMP_DIR/twin"
mkdir "$TMP_DIR/fx"; "$TMP_DIR/twin" fixtures "$TMP_DIR/fx"
cmp "$TMP_DIR/fx/lh.ellipsoid" "$FX/bbr_surface.fs" || fail "surface fixture differs from the generator"
cmp "$TMP_DIR/fx/lh.ellipsoid_trail" "$FX/bbr_surface_trail.fs" || fail "trailer fixture differs from the generator"
cmp "$TMP_DIR/fx/lh.ellipsoid_trail_bad" "$FX/bbr_surface_trail_bad.fs" || fail "bad-trailer fixture differs from the generator"
cmp "$TMP_DIR/fx/bbr_series.f64" "$FX/bbr_series.f64" || fail "series fixture differs from the generator"
echo "[b5-gate] fixtures are the generator output PASS"

"$SOUC_BIN" compile benchmarks/fmri/bbr_b5_eval.sio -o "$TMP_DIR/eval" >"$TMP_DIR/compile.log" 2>&1 || { tail -30 "$TMP_DIR/compile.log" >&2; fail "driver compile"; }
chmod +x "$TMP_DIR/eval"
"$TMP_DIR/eval" "$FX/bbr_surface.fs" "$FX/bbr_series.f64" "$TMP_DIR/n.f64" "$TMP_DIR/p.f64" "$TMP_DIR/m.f64" || fail "driver run"
"$TMP_DIR/twin" verify "$FX/bbr_surface.fs" "$FX/bbr_series.f64" "$TMP_DIR/n.f64" "$TMP_DIR/p.f64" "$TMP_DIR/m.f64" || fail "twin disagree"
echo "[b5-gate] twin agrees (normals, params, meta, recovery) PASS"

# 4. sabotage: flip one high byte inside the params dump (a low mantissa
# byte of a ~1 mm value moves it by less than the 1e-6 twin tolerance).
cp "$TMP_DIR/p.f64" "$TMP_DIR/sab.f64"
offset=$((8 * 0 + 6))
byte=$(od -An -tu1 -j "$offset" -N1 "$TMP_DIR/sab.f64")
printf "%b" "$(printf '\\%03o' "$((byte ^ 64))")" | dd of="$TMP_DIR/sab.f64" bs=1 seek="$offset" conv=notrunc status=none
if "$TMP_DIR/twin" verify "$FX/bbr_surface.fs" "$FX/bbr_series.f64" "$TMP_DIR/n.f64" "$TMP_DIR/sab.f64" "$TMP_DIR/m.f64" >"$TMP_DIR/sab.log" 2>&1; then fail "sabotaged values accepted"; fi
grep -q "MISMATCH params" "$TMP_DIR/sab.log" || { cat "$TMP_DIR/sab.log" >&2; fail "sabotage refused for another reason"; }
echo "[b5-gate] sabotage refused PASS"
echo "FMRI_B5_BBR_GATE_PASS"
