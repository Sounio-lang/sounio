#!/usr/bin/env bash
# L11/A2 gate: repetition residual, FC and its error, I_diff, permutations, ceiling, bootstrap.
#   1. the station test passes, refusals included
#   2. an independent C++23 twin agrees to 1e-12 on every printed value, and leaves none uncompared
#   3. the G0 simulator reproduces archived G0 v3 values through the stdlib kernels
#   4. calibration against known truth, reduced size
#   5. the comparison itself can fail: a sabotaged value and a missing value are refused
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
source "$ROOT_DIR/scripts/lib/resolve_souc.sh"
sounio_require_souc
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
fail() { echo "[a2-gate] FAIL: $*" >&2; exit 1; }
build() { "$SOUC_BIN" compile "$1" -o "$2" >"$TMP_DIR/build.log" 2>&1 || { tail -30 "$TMP_DIR/build.log" >&2; fail "compile $1"; }; chmod +x "$2"; }

echo "== L11/A2 fingerprinting gate =="
"$SOUC_BIN" check stdlib/fmri/fingerprint.sio >"$TMP_DIR/check.log" 2>&1 || { cat "$TMP_DIR/check.log" >&2; fail "module check"; }
build tests/stdlib/fmri/test_a2_fingerprint.sio "$TMP_DIR/test"
"$TMP_DIR/test" >"$TMP_DIR/test.log" || { grep A2_FAIL "$TMP_DIR/test.log" >&2; fail "station test"; }
grep -qx A2_FINGERPRINT_OK "$TMP_DIR/test.log" || fail "station test marker"
echo "[a2-gate] station test PASS"

g++ -std=c++23 -O2 -ffp-contract=off -Wall -Wextra -Werror tests/stdlib/fmri/twins/a2_fingerprint_twin.cpp -o "$TMP_DIR/twin"
"$TMP_DIR/twin" "$TMP_DIR/test.log"

# Cell 2, replicate 0 of the archived G0 v3 table: E_D (column 76) and T3 (column 74).
build experiments/tribe_music_g0/g0_sim.sio "$TMP_DIR/g0"
"$TMP_DIR/g0" --a2 --cell 2 --rep-start 0 --rep-end 1 >"$TMP_DIR/g0.out"
[[ -s "$TMP_DIR/g0.out" ]] || fail "G0 simulator produced no row"
[[ "$(cut -f1-4 "$TMP_DIR/g0.out")" == $'2\t0\t1.57083588810439e-01\t1.56043975096480e-01' ]] || { cat "$TMP_DIR/g0.out" >&2; fail "G0 v3 values not reproduced"; }
echo "[a2-gate] G0 v3 values reproduced PASS"

build benchmarks/fmri/a2_fingerprint_calibration.sio "$TMP_DIR/cal"
{ "$TMP_DIR/cal" se 20; "$TMP_DIR/cal" perm 2000; "$TMP_DIR/cal" ceiling 400; } >"$TMP_DIR/cal.log" || fail "calibration run"
awk -F= '
  $1 == "SE_RHO" { rho = $2 }
  $1 == "SE_STATED_OVER_SD" && rho < 0.8 { n++; if ($2 < 0.93 || $2 > 1.07) bad = bad " " $0 }
  $1 == "PERM_SIZE_AT_0.05" { n++; if ($2 > 0.07) bad = bad " " $0 }
  $1 == "CEILING_TRUTH" { truth = $2 }
  $1 == "CEILING_MEDIAN" && truth > 0.6 { n++; r = $2 / truth; if (r < 0.97 || r > 1.03) bad = bad " " $0 }
  END { if (n != 5 || bad != "") { print "calibration checks=" n " bad=" bad; exit 1 } }' "$TMP_DIR/cal.log" || fail "calibration"
echo "[a2-gate] calibration PASS"

sed '0,/^V boot 2 /s/^V boot 2 .*/V boot 2 4607182418800017408/' "$TMP_DIR/test.log" >"$TMP_DIR/s1.log"
if "$TMP_DIR/twin" "$TMP_DIR/s1.log" >"$TMP_DIR/s1.out" 2>&1; then fail "sabotaged value accepted"; fi
grep -q 'MISMATCH boot\[2\]' "$TMP_DIR/s1.out" || fail "sabotage refused for another reason"
grep -v '^V fc_se 7 ' "$TMP_DIR/test.log" >"$TMP_DIR/s2.log"
if "$TMP_DIR/twin" "$TMP_DIR/s2.log" >"$TMP_DIR/s2.out" 2>&1; then fail "missing value accepted"; fi
grep -q 'fc_se has 44 values, expected 45' "$TMP_DIR/s2.out" || fail "missing value refused for another reason"
echo "[a2-gate] sabotage refused PASS"
echo "FMRI_A2_FINGERPRINT_GATE_PASS"
