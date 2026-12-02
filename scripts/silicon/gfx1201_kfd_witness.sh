#!/usr/bin/env bash
# gfx1201_kfd_witness.sh -- run the Det.Gfx1201 witness kernel on RDNA4 silicon
# through /dev/kfd alone, under both FP32 denorm modes, and score it.
#
# Usage (on a Slurm login host, from a checkout of the commit under test):
#   scripts/silicon/gfx1201_kfd_witness.sh <commit> <slurm-jobid-holding-the-gpu> [count-per-class] [seed]
# The GPU step runs as an overlapping step of the job that holds the card's
# gres (srun --overlap), under `sg render-host` (the group that owns /dev/kfd).
#
# PREDICTION (written 2026-12-02, before the first run)
#  P0  The Madaros-compiled emitter turns witness.tsv into exactly
#      witness_words.txt (= Det.Gfx1201.witness_words = llvm-mc), and so does
#      the C++ twin.
#  P1  The KFD-only path works: create queue succeeds, every AQL dispatch
#      completes, no output keeps the 0xDEADBEEF sentinel, both modes.
#  P2  ieee mode (FLOAT_DENORM_MODE_32 = 3) equals this x86 core with the
#      default MXCSR bit for bit on every non-NaN result (0 value, 0 NaN-class
#      mismatches): v_fma_f32 is a correctly rounded IEEE-754 binary32 fma with
#      gradual underflow, and the add/sub/mul identities are exact.
#  P3  flush mode (FLOAT_DENORM_MODE_32 = 0) follows "rule D": operands that
#      are subnormal read as signed zero, and the result is the gradual-underflow
#      IEEE result with a subnormal replaced by a signed zero. Model: the fma
#      datapath already supports denormals; the flush is a mask on its rounded
#      output (flush iff the exponent field of the rounded result is 0), not an
#      IEEE tininess test. Consequences, all checked:
#      P3a ruleD mismatches = 0 on lines without subnormal operands.
#      P3b against x86 FTZ|DAZ (IEEE tininess after rounding, unbounded
#          exponent): only "up" differences (GPU +-2^-126, x86 +-0), and > 0 of
#          them -- the window where the exact value is 2^-126 (1 - d) with
#          2^-25 < d <= 2^-24 (class R, j = 0, k > 1448).
#      P3c Det.Binary32 afterRounding therefore FAILS on exactly those lines, and
#          beforeRounding FAILS on every boundary line with d <= 2^-24; neither
#          existing Tininess constructor is the RDNA4 rule.
#      Alternative outcomes and what they mean: 0 "up" and 0 "down" = RDNA4 is
#      afterRounding like x86 (P3 falsified); "down" > 0 = beforeRounding.
#  P4  NaN: 0 NaN-class mismatches in both modes; payloads differ from x86
#      (x86 default NaN 0xFFC00000; GPU predicted to generate 0x7FC00000).
#
# OUTCOME (2026-12-02, commit dbc10b13c5, dl380 gfx1201, 106,992 rows, seed 20261202)
#  P0, P1, P2 held. P3 FALSIFIED: flush differs from x86 FTZ|DAZ on 0 rows
#  (up = down = other = 0) and rule D fails on 378 rows, all of them the window
#  above: RDNA4 detects tininess after rounding with an unbounded exponent, as
#  x86 does, not by masking the gradual-underflow result. det-binary32-check:
#  afterRounding 0 mismatches, beforeRounding 904 (all boundary). P4: NaN class
#  held; the generated NaN is 0xFFC00000, not the predicted 0x7FC00000.
# From that run on, the script enforces the measured outcome (exit 1 otherwise).
set -euo pipefail

COMMIT="${1:?commit}"
JOBID="${2:?slurm job id holding the gfx1201 gres}"
N="${3:-2000}"
SEED="${4:-20261202}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
D="$ROOT/tests/oracles/gfx1201"
fail() { echo "FAIL: $*" >&2; exit 1; }

[[ "$(git -C "$ROOT" rev-parse HEAD)" == "$COMMIT" ]] || fail "checkout is not $COMMIT"
[[ -z "$(git -C "$ROOT" status --porcelain -- tests/oracles scripts/silicon self-hosted/gpu)" ]] || fail "dirty tree"
OUT="${KFD_WITNESS_OUT:-$ROOT/.kfd-witness-$COMMIT}"
mkdir -p "$OUT"
W="$(mktemp -d)"
trap 'rm -rf "$W"' EXIT

# P0: words from the Madaros-compiled emitter and from the twin.
SOUNIO_SOUC_ENGINE=madaros "$ROOT/bin/souc" compile "$ROOT/self-hosted/gpu/amdgpu_gfx1201_encode.sio" -o "$W/enc.elf" >"$W/souc.log" 2>&1 \
  || { tail -20 "$W/souc.log" >&2; fail "Madaros could not compile the emitter"; }
grep -q '^Madaros v' "$W/souc.log" || fail "emitter not compiled by Madaros"
chmod +x "$W/enc.elf"
"$W/enc.elf" "$D/witness.tsv" > "$OUT/words.sio.txt"
g++ -std=c++23 -O2 -Wall -Wextra -Werror -o "$W/twin" "$D/encode_twin.cpp"
"$W/twin" "$D/witness.tsv" > "$OUT/words.twin.txt"
norm() { tr -s ' \n' '\n\n' < "$1" | sed '/^$/d' | tr 'a-f' 'A-F'; }
diff <(norm "$OUT/words.sio.txt") <(norm "$D/witness_words.txt") >/dev/null || fail "P0: emitter words differ from witness_words.txt"
diff <(norm "$OUT/words.twin.txt") <(norm "$D/witness_words.txt") >/dev/null || fail "P0: twin words differ from witness_words.txt"
echo "P0 held: emitter = twin = Det.Gfx1201.witness_words ($(norm "$OUT/words.sio.txt" | sha256sum | cut -c1-16))"

# Host tools.
g++ -std=c++23 -O2 -static -Wall -Wextra -Werror -o "$W/kfd_dispatch" "$D/kfd_dispatch.cpp"
g++ -std=c++23 -O2 -mfma -Wall -Werror -o "$W/vectors" "$ROOT/tests/oracles/binary32_det/x86_ftz_daz_vectors.cpp"
g++ -std=c++23 -O2 -mfma -Wall -Wextra -Werror -o "$W/cmp" "$D/x86_ieee_compare.cpp"
"$W/vectors" "$N" "$SEED" > "$OUT/vectors.txt"
cp "$OUT/words.sio.txt" "$W/words.txt"
echo "== vectors $(wc -l < "$OUT/vectors.txt") lines sha256 $(sha256sum "$OUT/vectors.txt" | cut -d' ' -f1)"
echo "== kfd_dispatch sha256 $(sha256sum "$W/kfd_dispatch" | cut -d' ' -f1)"

# GPU step: ship the three files, run both modes, bring the outputs back.
tar -C "$W" -cz kfd_dispatch words.txt -C "$OUT" vectors.txt | base64 -w0 > "$W/payload.b64"
# A private work directory created atomically: a predictable /tmp path could be
# pre-created by another user of the node and its dispatcher swapped.
REMOTE='set -e; R=$(mktemp -d /tmp/kfdw.XXXXXXXX); cd "$R"; base64 -d | tar -xz;
  echo "node $(hostname) kernel $(uname -r)" > run.log;
  for m in flush ieee; do sg render-host -c "./kfd_dispatch words.txt vectors.txt $m out_$m.txt" >> run.log 2>&1 || echo "rc_$m=$?" >> run.log; done;
  tar -cz run.log out_*.txt 2>/dev/null | base64 -w0; cd /; rm -rf "$R"'
slurm-live srun --jobid="$JOBID" --overlap -n 1 -c 1 --mem=4G -t 10 bash -c "$REMOTE" < "$W/payload.b64" > "$W/back.b64"
base64 -d < "$W/back.b64" | tar -C "$OUT" -xz
cat "$OUT/run.log"
grep -q '^rc_' "$OUT/run.log" && fail "P1: a dispatch run failed"
for m in flush ieee; do
  grep -q "^# mode $m .* differ 0 sentinel-left 0$" "$OUT/run.log" || fail "P1: mode $m left an output unwritten or gave different results in its two passes"
done
echo "P1 held: KFD-only dispatch completed in both modes"

set +e
"$W/cmp" "$OUT/out_ieee.txt" > "$OUT/ieee_vs_x86.txt"; rc_ieee=$?
"$W/cmp" --triple "$OUT/vectors.txt" "$OUT/out_flush.txt" "$OUT/out_ieee.txt" > "$OUT/triple.txt"; rc_triple=$?
set -e
[[ $rc_ieee -le 1 && $rc_triple -eq 0 ]] || fail "a scorer refused its input (malformed, truncated, misaligned or empty)"
grep -v '^diff' "$OUT/ieee_vs_x86.txt"
tail -1 "$OUT/triple.txt"
sha256sum "$OUT"/out_*.txt "$OUT/vectors.txt"
[[ $rc_ieee -eq 0 ]] || fail "no-flush run differs from x86 IEEE"
grep -q '^triple: n=[0-9]* vs_x86ftz up=0 down=0 other=0 nanclass=0;' "$OUT/triple.txt" \
  || fail "flush run differs from x86 FTZ|DAZ (tininess after rounding)"
echo "PASS: gfx1201 no-flush = x86 IEEE; gfx1201 flush = x86 FTZ|DAZ (afterRounding). Run det-binary32-check after/before on $OUT/out_flush.txt for the Lean model."
