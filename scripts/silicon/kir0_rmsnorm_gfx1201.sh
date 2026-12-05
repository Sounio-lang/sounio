#!/usr/bin/env bash
# scripts/silicon/kir0_rmsnorm_gfx1201.sh -- build the silicon job for the kir-lowered
# rmsnorm kernel on RDNA4 (gfx1201), from a clean checkout of the commit under test.
#
# Usage (on the Slurm login host t560): kir0_rmsnorm_gfx1201.sh <commit> [seed] > job.sbatch
# The job is self-contained: its payload (the kernel words, the VGPR count, and two static
# x86-64 binaries built here from this commit) travels base64-encoded after a marker line,
# with the sha256 of every file in the header, so the GPU node needs no toolchain and no
# network. Submit it with the radeon gres; it never uses srun --overlap.
#
# P0 is checked here, before the job exists: the Madaros-compiled lowering + encoder turn
# self-hosted/gpu/kir/rmsnorm.kir into exactly tests/oracles/kir0/rmsnorm_target_r3.words
# (the hand target assembled by llvm-mc), and --meta reports 17 VGPRs.
set -euo pipefail

COMMIT="${1:?commit}"
SEED="${2:-20261202}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fail() { echo "FAIL: $*" >&2; exit 1; }
[[ "$(git -C "$ROOT" rev-parse HEAD)" == "$COMMIT" ]] || fail "checkout is not $COMMIT"
[[ -z "$(git -C "$ROOT" status --porcelain -- self-hosted/gpu tests/oracles scripts/silicon)" ]] || fail "dirty tree"
W="$(mktemp -d)"
trap 'rm -rf "$W"' EXIT
mc() {
  SOUNIO_SOUC_ENGINE=madaros "$ROOT/bin/souc" compile "$1" -o "$2" >"$W/souc.log" 2>&1 || { tail -20 "$W/souc.log" >&2; fail "Madaros: $1"; }
  grep -q '^Madaros v' "$W/souc.log" || fail "$1 not compiled by Madaros"
  chmod +x "$2"
}
mc "$ROOT/self-hosted/gpu/kir/kir0_gfx1201.sio" "$W/kir0"
mc "$ROOT/self-hosted/gpu/amdgpu_gfx1201_encode.sio" "$W/enc"
mkdir "$W/p"
"$W/kir0" "$ROOT/self-hosted/gpu/kir/rmsnorm.kir" >"$W/rms.tsv"
"$W/enc" "$W/rms.tsv" | tr ' ' '\n' >"$W/p/words.txt"
cmp -s "$W/p/words.txt" "$ROOT/tests/oracles/kir0/rmsnorm_target_r3.words" || fail "P0: lowered words differ from the hand target"
VGPRS="$("$W/kir0" --meta "$ROOT/self-hosted/gpu/kir/rmsnorm.kir" | sed -n 's/^vgprs //p')"
[[ "$VGPRS" == 17 ]] || fail "P0: vgprs $VGPRS"
g++ -std=c++23 -O2 -static -Wall -Wextra -Werror -o "$W/p/kfd_rmsnorm" "$ROOT/tests/oracles/kir0/kfd_rmsnorm.cpp"
g++ -std=c++23 -O2 -static -mfma -ffp-contract=off -Wall -Wextra -Werror -o "$W/p/rmsnorm_cases" "$ROOT/tests/oracles/kir0/rmsnorm_cases.cpp"
strip "$W/p/kfd_rmsnorm" "$W/p/rmsnorm_cases"
echo "$VGPRS" >"$W/p/vgprs.txt"
S_W="$(sha256sum "$W/p/words.txt" | cut -c1-64)"
S_K="$(sha256sum "$W/p/kfd_rmsnorm" | cut -c1-64)"
S_C="$(sha256sum "$W/p/rmsnorm_cases" | cut -c1-64)"
TREE="$(git -C "$ROOT" rev-parse "HEAD:tests/oracles/kir0")"

cat <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=kir0-rmsnorm-gfx1201
#SBATCH --no-requeue
#SBATCH --gres=gpu:radeon:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/kir0-rmsnorm-gfx1201-%j.log
#
# kir 0-draft rmsnorm, lowered by Sounio (kir0_gfx1201.sio + amdgpu_gfx1201_encode.sio,
# Madaros), run on the Radeon AI PRO R9700 (gfx1201) through /dev/kfd alone.
# Commit $COMMIT (tests/oracles/kir0 tree $TREE), seed $SEED.
# Payload sha256: words $S_W
#                 kfd_rmsnorm $S_K
#                 rmsnorm_cases $S_C
# P0 (held before this file was written): lowered words == hand target via llvm-mc, 17 VGPRs.
#
# PREDICTION (written before submission, 2026-12-02)
#  P1  All 90 cases dispatch and complete (one wave32 per grid row, rsrc1 VGPR granule 2,
#      FP32 flush, no LDS allocated); each case run twice with different sentinels gives
#      the same bits (differ 0).
#  P2  gpu.txt == ref.txt byte for byte: every output element equal to the x86 FTZ|DAZ
#      reference of the kir semantics (CPU twin rmsnorm_cases ref), NaN canonical
#      0x7FC00000, and "not written" exactly where the semantics writes nothing: the
#      32-element tail of every case, dim = 0 (guard), row >= ng (grid), ng or dim with a
#      nonzero high word (requires), and nowhere else.
#  Model: the lowering is the hand target (P0); v_fma/v_fmac/v_add/v_mul under FP32 flush
#  equal x86 FTZ|DAZ (E-08, 106,992 rows, 0 mismatches); the LLVM div/sqrt sequences agreed
#  with x86 FTZ|DAZ on 212,405 / 140,050 sampled inputs; the butterfly order is the
#  reference's; bf16 widening is a shift; s_cmp_lg_u64 tests the whole 64-bit variant flag;
#  eps is read from the low word only; the grid row is read from ttmp9 (gfx12 architected
#  workgroup ids; jobs 34064 and 34066 read s2, which is not the row, and wrote nothing).
#  Risks named in advance: ds_bpermute_b32 with LDS_SIZE 0 (that it needs no LDS allocation
#  is NOT ESTABLISHED on this card): if it does, every written element differs; a div/sqrt
#  input outside the sampled set: a few elements differ in the last bit; a wrong VGPR
#  granule: garbage or a hang (TIMEOUT, exit 4); the bound 0x40000000 is encoded with the
#  inline constant 244 (2.0), untested on silicon because 34064/34066 exited earlier: if
#  SOPC does not read it as 0x40000000, every row exits again (no writes).
#
# Results as Slurm step names: r-node-*, r-run-rc*, r-run-*, r-p2-*, r-sha-*, r-done.
set -uo pipefail
SELF="\$0"
JOB="\${SLURM_JOB_ID:-manual}"
rec() { srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name="\$1" true < /dev/null > /dev/null 2>&1 || true; }
die() { rec "r-abort-\$(echo "\$*" | tr -c 'A-Za-z0-9_.-' '_' | cut -c1-60)"; exit 2; }
# a private directory created atomically: a predictable /tmp path could be pre-created
# (or be a symlink) by another user of the node, who could then swap the executables
WORK="\$(mktemp -d "/tmp/kir0-rmsnorm-\$JOB.XXXXXXXX")" && cd "\$WORK" || die mktemp
rec "r-node-\$(hostname | cut -c1-30)"
awk 'f { print } /^__PAYLOAD__\$/ { f = 1 }' "\$SELF" | base64 -d | tar -xz || die payload
[[ "\$(sha256sum words.txt | cut -c1-64)" == "$S_W" ]] || die sha-words
[[ "\$(sha256sum kfd_rmsnorm | cut -c1-64)" == "$S_K" ]] || die sha-kfd
[[ "\$(sha256sum rmsnorm_cases | cut -c1-64)" == "$S_C" ]] || die sha-cases
./rmsnorm_cases gen $SEED > cases.txt || die gen
./rmsnorm_cases ref cases.txt > ref.txt || die ref
rec "r-sha-cases-\$(sha256sum cases.txt | cut -c1-16)-ref-\$(sha256sum ref.txt | cut -c1-16)"
rc=0
if id -nG | tr ' ' '\n' | grep -qx render-host; then
  ./kfd_rmsnorm words.txt \$(cat vgprs.txt) cases.txt > gpu.txt 2> run.log || rc=\$?
else
  sg render-host -c "./kfd_rmsnorm words.txt \$(cat vgprs.txt) cases.txt > gpu.txt 2> run.log" || rc=\$?
fi
rec "r-run-rc\$rc"
while read -r l; do rec "r-run-\$(echo "\$l" | tr -c 'A-Za-z0-9_.:=-' '_' | cut -c1-110)"; done < <(tail -n 4 run.log)
rec "r-sha-gpu-\$(sha256sum gpu.txt | cut -c1-16)"
p2=0
if cmp -s gpu.txt ref.txt; then
  p2=1
  rec "r-p2-identical"
else
  tok() { awk '/^case/ { c = \$2; k = 0; next } { for (i = 1; i <= NF; i++) print c, k++, \$i }' "\$1"; }
  paste -d' ' <(tok gpu.txt) <(tok ref.txt) > pairs.txt
  n=\$(awk '\$3 != \$6 || \$1 != \$4 { n++ } END { print n + 0 }' pairs.txt)
  rec "r-p2-mismatch-elements-\$n-of-\$(wc -l < pairs.txt)"
  awk '\$3 != \$6 || \$1 != \$4 { print "case" \$1 "-el" \$2 "-gpu" \$3 "-ref" \$6 }' pairs.txt | head -5 | while read -r l; do rec "r-p2-first-\$l"; done
fi
rec "r-done"
# the job succeeds only if the dispatcher exited 0 and the output equals the reference
if [[ \$rc -eq 0 && \$p2 -eq 1 ]]; then exit 0; fi
exit 1
__PAYLOAD__
EOF
tar -C "$W/p" -cz words.txt vgprs.txt kfd_rmsnorm rmsnorm_cases | base64 -w 120
