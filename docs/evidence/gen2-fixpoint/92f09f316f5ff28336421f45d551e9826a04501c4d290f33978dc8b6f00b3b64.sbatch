#!/usr/bin/env bash
#SBATCH --job-name=gen2-gate-4194
#SBATCH --no-requeue
#SBATCH --partition=cpu-ops
#SBATCH --nodelist=r740b-r740b-proxmox
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/gen2-gate-4194-%j.log
#
# Fixed-point gate for PR #4194 (f256: general IEEE mul/div over F256Bits,
# V0-F.6 / KL-15a) at 1eb0d2346bbcf6ed6437e0618fe7c598ee6bac42 (branch
# codex/f256-v0f6-softfloat-mul-div, zero-diff on main e6cfd2e8e).
# Inputs key 92f09f316f5ff28336421f45d551e9826a04501c4d290f33978dc8b6f00b3b64
# (computed on the Mac clone with scripts/ci/gen2_receipt_gate.sh before
# submission). Self-hosted tree 0a8fe898976a3d939a15eff1bd3ce4b9f2aebdb7 —
# identical to main: the PR touches stdlib only (softfloat_f256.sio add of
# mul/div + helpers, wide_float.sio header comment), no compiler source.
#
# Prediction, registered before submission (2027-01-02, chat workspace):
#   P1 rung fixpoint: gen2 == gen3 byte-identical, gate rc 0.
#   P2 gen1/gen2 IR parity PASS (6 programs).
#   P3 key at node == 92f09f31... (content-addressed; stdlib is in the inputs
#      list, so the key differs from main's even though the compiler tree does not).
#   P4 gen1 sha256 likely equals main's current gen1: the compiler sources do
#      not import math::softfloat_f256, and the wide_float change is a comment.
#      Not asserted — the fixed point is the claim, not gen1 identity.
#   P5 gate MaxRSS <= 1.15 x 32,916,816 K (fff99e46 reference on this same
#      node, Slurm 58659); wall about 7 ks (7082 s observed there).
# Model: additive stdlib functions cannot change compiler codegen unless the
#   compiler imports them; it does not. The fixed point and parity therefore
#   carry over from main. Falsifiers: gen2 != gen3; gate rc != 0; IR parity
#   FAIL; key at node != 92f09f31...; OOM; fetch/checkout/tree mismatch.
# Results: r-head-tree-, r-head-key-, r-head-<c>-gen1-, r-head-gate-rc,
#   r-head-gen2-, r-head-gen3-, r-head-irparity-, r-node-, r-done.
# Submit from t560: cat thisfile /etc/ssl/certs/ca-certificates.crt | slurm-live sbatch -
set -uo pipefail
HEAD_C="1eb0d2346bbcf6ed6437e0618fe7c598ee6bac42"
HEAD_FULL="1eb0d2346bbcf6ed6437e0618fe7c598ee6bac42"
HEAD_TREE="0a8fe898976a3d939a15eff1bd3ce4b9f2aebdb7"
EXPECT_KEY="92f09f316f5ff28336421f45d551e9826a04501c4d290f33978dc8b6f00b3b64"
SELF="$0"
REMOTE="https://github.com/Sounio-lang/sounio.git"
JOB="${SLURM_JOB_ID:-manual}"
WORK="/tmp/gen2-gate-4194-$JOB"
CA="$WORK/ca.crt"
rec() { srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name="$1" true < /dev/null > /dev/null 2>&1 || true; }
die() { rec "r-abort-$(echo "$*" | tr -c 'A-Za-z0-9_.-' '_' | cut -c1-60)"; exit 2; }
sha() { [[ -s "$1" ]] && sha256sum "$1" | cut -c1-64 || echo none; }
mkdir -p "$WORK/home" || die mkdir
export HOME="$WORK/home" XDG_CACHE_HOME="$WORK/home/.cache"
awk 'f { print } /^__CA_BUNDLE__$/ { f = 1 }' "$SELF" > "$CA"
grep -q 'BEGIN CERTIFICATE' "$CA" 2>/dev/null || cp /etc/ssl/certs/ca-certificates.crt "$CA" 2>/dev/null || die "no CA"
ulimit -s unlimited 2>/dev/null || true
unset SOUC_BIN SOUNIO_SOUC_BIN MADAROS_BIN MADAROS_RAW_BIN SOUNIO_MADAROS_CACHE
arm() {
  local n="$1" c="$2" d="$WORK/$1"
  git init -q "$d" || die "init $n"
  git -C "$d" -c http.sslCAInfo="$CA" fetch -q --depth 1 --no-tags "$REMOTE" "$c" > /dev/null 2>&1 || die "fetch $n"
  git -C "$d" -c advice.detachedHead=false checkout -q --detach FETCH_HEAD || die "checkout $n"
  [[ "$(git -C "$d" rev-parse HEAD)" == "$c" ]] || die "HEAD $n"
  local got_tree; got_tree="$(git -C "$d" rev-parse HEAD:self-hosted)"
  [[ "$got_tree" == "$HEAD_TREE" ]] || die "tree $n"
  rec "r-$n-tree-$got_tree"
  local ik; ik="$( (cd "$d" && bash scripts/ci/gen2_receipt_gate.sh 2>/dev/null) | sed -n "s/^gen2 inputs key at HEAD: //p")"
  [[ "$ik" == "$EXPECT_KEY" ]] || die "key $n got ${ik:-none}"
  rec "r-$n-key-$ik"
  ( cd "$d" && SOUNIO_BUILD_LOCK="$WORK/$n.lock" bash scripts/ci/build_modular_madaros.sh "$WORK/$n.gen1" > "$WORK/$n.build.log" 2>&1 )
  [[ -x "$WORK/$n.gen1" ]] || die "build $n"
  rec "r-$n-${c:0:10}-gen1-$(sha "$WORK/$n.gen1")"
  local t0=$SECONDS rc=0
  ( cd "$d" && srun --ntasks=1 --cpus-per-task=4 --mem=0 --job-name="$n-gate" --export=ALL \
      env MADAROS_BIN="$WORK/$n.gen1" SOUNIO_MADAROS_FP_DIR="$WORK/$n.fp" SOUNIO_MADAROS_FP_MIN_INTO_ACC_DONE=122 \
      bash scripts/ci/madaros_fixed_point_gate.sh < /dev/null > "$WORK/$n.gate.log" 2>&1 ) || rc=$?
  rec "r-$n-gate-rc$rc-s$((SECONDS - t0))"
  [[ "$rc" -eq 0 ]] || exit "$rc"
  rec "r-$n-gen2-$(sha "$WORK/$n.fp/madaros.gen2")"
  rec "r-$n-gen3-$(sha "$WORK/$n.fp/madaros.gen3")"
  grep -m 2 -iE "ir parity|parity" "$WORK/$n.gate.log" | while read -r l; do
    rec "r-$n-irparity-$(echo "$l" | tr -c 'A-Za-z0-9_.:=-' '_' | cut -c1-100)"; done
  { grep -m 6 -E "reached|rung|FAIL|error|Error|PASS|_OK" "$WORK/$n.gate.log"; tail -n 3 "$WORK/$n.gate.log"; } | while read -r l; do
    rec "r-$n-log-$(echo "$l" | tr -c 'A-Za-z0-9_.:=-' '_' | cut -c1-100)"; done
}
rec "r-node-$(hostname | cut -c1-30)"
arm head "$HEAD_FULL"
rec "r-done"
exit 0
__CA_BUNDLE__