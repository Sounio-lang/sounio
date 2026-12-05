#!/usr/bin/env bash
# ptx_fma_witness.sh -- run the PTX twin of the Det.Gfx1201 fma witness on two
# NVIDIA GPUs and compare it bit for bit with the RDNA4 run of
# gfx1201_kfd_witness.sh on the same vectors: op-level NVIDIA <-> AMD identity.
#
# Usage (on a Slurm login host, from a checkout of the commit under test):
#   scripts/silicon/ptx_fma_witness.sh <commit> <rdna4-run-dir> [count-per-class] [seed]
# <rdna4-run-dir> holds vectors.txt, out_flush.txt and out_ieee.txt of a
# gfx1201_kfd_witness.sh run with the same count and seed.
#
# PREDICTION (written 2026-12-02, before the first run)
#  P0  The Madaros-compiled ptx_fma_witness.sio prints exactly witness_ftz.ptx
#      and witness_ieee.ptx.
#  P1  On the Quadro RTX 8000 (sm_75) and the RTX A5000 (sm_86), both on the R740,
#      every row is written in both passes (differ 0, sentinel-left 0), both
#      modes. (Amended before the first scored run: the L4 was the planned
#      second card, but job 34031 held all of the R770 memory at 07:11.)
#  P2  The RTX 8000 and A5000 output files are byte-identical, both modes (NaNs too).
#  P3  ieee (fma.rn.f32): equal to x86 IEEE on every non-NaN row, and to the
#      R9700 no-flush run: 0 value and 0 NaN-class mismatches.
#  P4  ftz (fma.rn.ftz.f32): equal to x86 FTZ|DAZ on every non-NaN row (triple:
#      up = down = other = 0) and to the R9700 flush run: 0 value and 0
#      NaN-class mismatches on all 106,992 rows. Model: PTX .ftz reads subnormal
#      operands as signed zero and flushes a result that is tiny after rounding
#      with an unbounded exponent (the IEEE/x86 rule, measured on RDNA4 on
#      2026-12-02); N-10's adversarial test already matched x86 FTZ at the
#      minimum-normal boundary (1112 hits), but not in the window
#      2^-25 < d <= 2^-24 that separates this rule from "rule D".
#  P5  NaN: every NaN result on NVIDIA is 0x7FFFFFFF (its canonical NaN), so
#      NaN payloads differ from the R9700 (which propagates payloads and
#      generates 0xFFC00000) on most NaN rows; the NaN class never differs.
#
# OUTCOME (2026-12-02, commit 9a2d60821, R740 Quadro RTX 8000 sm_75 + RTX A5000
# sm_86, driver 13020; R9700 run 4bb7c6dc6; 106,992 rows, seed 20261202):
#  all of P0-P5 held. RTX 8000 = A5000 byte for byte (ftz a1870ca9..., ieee
#  3a653a58...). ieee = x86 IEEE (0 mismatches) = R9700 no-flush (0 value, 0
#  NaN class). ftz = x86 FTZ|DAZ (up = down = other = 0) = R9700 flush (0 value,
#  0 NaN class); det-binary32-check on the ftz output: afterRounding 0,
#  beforeRounding 904 (the R9700 and x86 counts). Every NVIDIA NaN is 0x7FFFFFFF
#  (19,726 rows); NaN payloads differ from the R9700 on 14,926 flush rows.
#
# REVIEW 1 (prediction before rerun): P5 now checks the ieee-mode NaNs too.
#  The stored outputs of 9a2d60821 and 3fafe8c92 show only 0x7FFFFFFF in
#  cross_ieee.txt, and the model (NVIDIA fma always writes its canonical
#  NaN, independent of FTZ) predicts the rerun keeps P0-P5 and the same
#  output hashes.
# From that run on, the script enforces the measured outcome (exit 1 otherwise).
set -euo pipefail

COMMIT="${1:?commit}"
AMD="${2:?rdna4 run dir}"
N="${3:-2000}"
SEED="${4:-20261202}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
D="$ROOT/tests/oracles/ptx_fma"
G="$ROOT/tests/oracles/gfx1201"
fail() { echo "FAIL: $*" >&2; exit 1; }

[[ "$(git -C "$ROOT" rev-parse HEAD)" == "$COMMIT" ]] || fail "checkout is not $COMMIT"
[[ -z "$(git -C "$ROOT" status --porcelain -- tests/oracles scripts/silicon)" ]] || fail "dirty tree"
for f in vectors.txt out_flush.txt out_ieee.txt; do [[ -s "$AMD/$f" ]] || fail "missing $AMD/$f"; done
OUT="${PTX_WITNESS_OUT:-$ROOT/.ptx-witness-$COMMIT}"
mkdir -p "$OUT"
W="$(mktemp -d)"
trap 'rm -rf "$W"' EXIT

# P0: PTX from the Madaros-compiled emitter.
SOUNIO_SOUC_ENGINE=madaros "$ROOT/bin/souc" compile "$D/ptx_fma_witness.sio" -o "$W/emit.elf" >"$W/souc.log" 2>&1 \
  || { tail -20 "$W/souc.log" >&2; fail "Madaros could not compile the PTX emitter"; }
grep -q '^Madaros v' "$W/souc.log" || fail "PTX emitter not compiled by Madaros"
chmod +x "$W/emit.elf"
for m in ftz ieee; do
  "$W/emit.elf" "$m" > "$W/witness_$m.ptx"
  cmp -s "$W/witness_$m.ptx" "$D/witness_$m.ptx" || fail "P0: emitted $m PTX differs from witness_$m.ptx"
done
if "$W/emit.elf" bogus > /dev/null; then fail "P0: emitter accepted an unknown mode"; fi
echo "P0 held: Madaros emitter = witness_ftz.ptx / witness_ieee.ptx ($(sha256sum "$D/witness_ftz.ptx" | cut -c1-16) / $(sha256sum "$D/witness_ieee.ptx" | cut -c1-16))"

# Host tools.
g++ -std=c++23 -O2 -Wall -Wextra -Werror -static-libstdc++ -static-libgcc -o "$W/cuda_dispatch" "$D/cuda_dispatch.cpp" -ldl
g++ -std=c++23 -O2 -Wall -Wextra -Werror -o "$W/xcmp" "$D/cross_compare.cpp"
g++ -std=c++23 -O2 -mfma -Wall -Werror -o "$W/vectors" "$ROOT/tests/oracles/binary32_det/x86_ftz_daz_vectors.cpp"
g++ -std=c++23 -O2 -mfma -Wall -Wextra -Werror -o "$W/cmp" "$G/x86_ieee_compare.cpp"
"$W/vectors" "$N" "$SEED" > "$OUT/vectors.txt"
cmp -s "$OUT/vectors.txt" "$AMD/vectors.txt" || fail "vectors differ from the RDNA4 run's"
echo "== vectors $(wc -l < "$OUT/vectors.txt") lines sha256 $(sha256sum "$OUT/vectors.txt" | cut -d' ' -f1) (= RDNA4 run)"
echo "== cuda_dispatch sha256 $(sha256sum "$W/cuda_dispatch" | cut -d' ' -f1)"

# GPU steps: one per NVIDIA card.
tar -C "$W" -cz cuda_dispatch witness_ftz.ptx witness_ieee.ptx -C "$OUT" vectors.txt | base64 -w0 > "$W/payload.b64"
REMOTE='set -e; R=$(mktemp -d /tmp/ptxw.XXXXXXXX); cd "$R"; base64 -d | tar -xz;
  echo "node $(hostname)" > run.log;
  for m in ftz ieee; do ./cuda_dispatch witness_$m.ptx vectors.txt out_$m.txt >> run.log 2>&1 || echo "rc_$m=$?" >> run.log; done;
  tar -cz run.log out_*.txt 2>/dev/null | base64 -w0; cd /; rm -rf "$R"'
for gpu in ${PTX_GPUS:-rtx8000:gpuorangefs-multi-r740-proxmox:gpu:quadro_rtx_8000:1 a5000:gpuorangefs-multi-r740-proxmox:gpu:a5000:1}; do
  tag=${gpu%%:*}; rest=${gpu#*:}; node=${rest%%:*}; gres=${rest#*:}
  mkdir -p "$OUT/$tag"
  slurm-live srun -p gpu-orangefs --nodelist="$node" --gres="$gres" -n 1 -c 1 --mem=4G -t 10 bash -c "$REMOTE" \
    < "$W/payload.b64" > "$W/back_$tag.b64"
  base64 -d < "$W/back_$tag.b64" | tar -C "$OUT/$tag" -xz
  cat "$OUT/$tag/run.log"
  grep -q '^rc_' "$OUT/$tag/run.log" && fail "P1: a dispatch failed on $tag"
  [[ $(grep -c "x 2 passes differ 0 sentinel-left 0$" "$OUT/$tag/run.log") -eq 2 ]] || fail "P1: $tag left rows unwritten or nondeterministic"
done
echo "P1 held: both NVIDIA GPUs wrote every row twice, identically"

set +e
for m in ftz ieee; do cmp -s "$OUT/rtx8000/out_$m.txt" "$OUT/a5000/out_$m.txt"; echo "same_$m=$?"; done > "$OUT/p2.txt"
"$W/cmp" "$OUT/rtx8000/out_ieee.txt" > "$OUT/ieee_vs_x86.txt"; rc_ieee=$?
"$W/cmp" --triple "$OUT/vectors.txt" "$OUT/rtx8000/out_ftz.txt" "$OUT/rtx8000/out_ieee.txt" > "$OUT/triple.txt"; rc_triple=$?
"$W/xcmp" "$AMD/out_ieee.txt" "$OUT/rtx8000/out_ieee.txt" > "$OUT/cross_ieee.txt"; rc_xi=$?
"$W/xcmp" "$AMD/out_flush.txt" "$OUT/rtx8000/out_ftz.txt" > "$OUT/cross_ftz.txt"; rc_xf=$?
set -e
cat "$OUT/p2.txt"
grep -v '^diff' "$OUT/ieee_vs_x86.txt"
tail -1 "$OUT/triple.txt"
echo "-- R9700 no-flush (A) vs NVIDIA ieee (B)"; grep -v '^diff' "$OUT/cross_ieee.txt"
echo "-- R9700 flush (A) vs NVIDIA ftz (B)"; grep -v '^diff' "$OUT/cross_ftz.txt"
sha256sum "$OUT"/rtx8000/out_*.txt "$OUT"/a5000/out_*.txt "$AMD"/out_flush.txt "$AMD"/out_ieee.txt
echo "rc: ieee_vs_x86=$rc_ieee triple=$rc_triple cross_ieee=$rc_xi cross_ftz=$rc_xf"
grep -qx 'same_ftz=0' "$OUT/p2.txt" && grep -qx 'same_ieee=0' "$OUT/p2.txt" || fail "P2: the two NVIDIA GPUs disagree"
[[ $rc_ieee -eq 0 ]] || fail "P3: NVIDIA ieee differs from x86 IEEE"
[[ $rc_xi -eq 0 ]] || fail "P3: NVIDIA ieee differs from the R9700 no-flush run"
[[ $rc_triple -eq 0 ]] && grep -q '^triple: n=[0-9]* vs_x86ftz up=0 down=0 other=0 nanclass=0;' "$OUT/triple.txt" \
  || fail "P4: NVIDIA ftz differs from x86 FTZ|DAZ"
[[ $rc_xf -eq 0 ]] || fail "P4: NVIDIA ftz differs from the R9700 flush run"
for x in ieee ftz; do
  [[ "$(grep '^nanB ' "$OUT/cross_$x.txt" | cut -d' ' -f2 | sort -u)" == 7fffffff ]] || fail "P5: an NVIDIA $x-mode NaN other than 0x7FFFFFFF"
done
echo "PASS: NVIDIA (two GPUs) = AMD R9700 = x86 on every non-NaN row in both modes. Run det-binary32-check after/before on $OUT/rtx8000/out_ftz.txt for the Lean model."
