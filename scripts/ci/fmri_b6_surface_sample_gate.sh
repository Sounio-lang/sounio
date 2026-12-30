#!/usr/bin/env bash
# L11/B6 gate: ribbon sampling + spherical resampling.
#   1. the station test passes (exact ribbon average on a linear field,
#      exact octahedron resampling at a vertex and a face centroid,
#      fixture chain accounting, refusals)
#   2. the committed fixtures are byte-identical to the twin generator
#   3. an independent C++23 twin agrees: sampled and resampled series,
#      meta counts (used/empty/matched/clamped/unmatched), plus the
#      field-envelope anchors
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
fail() { echo "[b6-gate] FAIL: $*" >&2; exit 1; }

echo "== L11/B6 surface sample gate =="
"$SOUC_BIN" check stdlib/fmri/surface_sample.sio >"$TMP_DIR/check.log" 2>&1 || { cat "$TMP_DIR/check.log" >&2; fail "surface_sample check"; }
"$SOUC_BIN" run tests/stdlib/fmri/test_b6_surface_sample.sio >"$TMP_DIR/test.log" 2>&1 || { tail -30 "$TMP_DIR/test.log" >&2; fail "station test"; }
grep -q B6_SURFACE_SAMPLE_OK "$TMP_DIR/test.log" || fail "station test marker"
echo "[b6-gate] station test PASS"

g++ -std=c++23 -O2 -ffp-contract=off -Wall -Wextra -Werror tests/stdlib/fmri/twins/b6_surface_sample_twin.cpp -o "$TMP_DIR/twin"
mkdir "$TMP_DIR/fx"; "$TMP_DIR/twin" fixtures "$TMP_DIR/fx"
cmp "$TMP_DIR/fx/lh.white" "$FX/b6_white.fs" || fail "white fixture differs from the generator"
cmp "$TMP_DIR/fx/lh.pial" "$FX/b6_pial.fs" || fail "pial fixture differs from the generator"
cmp "$TMP_DIR/fx/lh.sphere" "$FX/b6_sphere_src.fs" || fail "source sphere fixture differs from the generator"
cmp "$TMP_DIR/fx/fsaverage5.sphere" "$FX/b6_sphere_tgt.fs" || fail "target sphere fixture differs from the generator"
cmp "$TMP_DIR/fx/surf_series.f64" "$FX/b6_series.f64" || fail "series fixture differs from the generator"
echo "[b6-gate] fixtures are the generator output PASS"

"$SOUC_BIN" compile benchmarks/fmri/surf_b6_eval.sio -o "$TMP_DIR/eval" >"$TMP_DIR/compile.log" 2>&1 || { tail -30 "$TMP_DIR/compile.log" >&2; fail "driver compile"; }
chmod +x "$TMP_DIR/eval"
"$TMP_DIR/eval" "$FX/b6_white.fs" "$FX/b6_pial.fs" "$FX/b6_series.f64" "$FX/b6_sphere_src.fs" "$FX/b6_sphere_tgt.fs" "$TMP_DIR/s.f64" "$TMP_DIR/r.f64" "$TMP_DIR/m.f64" || fail "driver run"
"$TMP_DIR/twin" verify "$FX/b6_white.fs" "$FX/b6_pial.fs" "$FX/b6_series.f64" "$FX/b6_sphere_src.fs" "$FX/b6_sphere_tgt.fs" "$TMP_DIR/s.f64" "$TMP_DIR/r.f64" "$TMP_DIR/m.f64" || fail "twin disagree"
echo "[b6-gate] twin agrees (sampled, resampled, meta, anchors) PASS"

# 4. sabotage: flip one high byte inside the resampled dump.
cp "$TMP_DIR/r.f64" "$TMP_DIR/sab.f64"
offset=$((8 * 100 + 6))
byte=$(od -An -tu1 -j "$offset" -N1 "$TMP_DIR/sab.f64")
printf "%b" "$(printf '\\%03o' "$((byte ^ 64))")" | dd of="$TMP_DIR/sab.f64" bs=1 seek="$offset" conv=notrunc status=none
if "$TMP_DIR/twin" verify "$FX/b6_white.fs" "$FX/b6_pial.fs" "$FX/b6_series.f64" "$FX/b6_sphere_src.fs" "$FX/b6_sphere_tgt.fs" "$TMP_DIR/s.f64" "$TMP_DIR/sab.f64" "$TMP_DIR/m.f64" >"$TMP_DIR/sab.log" 2>&1; then fail "sabotaged values accepted"; fi
grep -q "MISMATCH resampled" "$TMP_DIR/sab.log" || { cat "$TMP_DIR/sab.log" >&2; fail "sabotage refused for another reason"; }
echo "[b6-gate] sabotage refused PASS"
echo "FMRI_B6_SURFACE_SAMPLE_GATE_PASS"
