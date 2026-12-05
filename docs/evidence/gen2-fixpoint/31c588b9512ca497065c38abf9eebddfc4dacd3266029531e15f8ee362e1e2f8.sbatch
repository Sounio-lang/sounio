#!/bin/bash
#SBATCH --job-name=gen2-main-d01f
#SBATCH --no-requeue
#SBATCH --partition=gpu-orangefs
#SBATCH --nodelist=gpuorangefs-multi-r740-proxmox
#SBATCH --cpus-per-task=4
#SBATCH --mem=54G
#SBATCH --time=08:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/gen2-main-d01f-%j.log
#
# Batch gen2 on the main head after compiler merges (process of #3780,
# claude/coordination/2026-12-01-gen2-post-merge.md). Main d01f2f99f1 = #3783 (generic-body check on by
# default) on top of 0c76d15ef2 (batch receipt pending: Slurm 34025 on R770). Runs on the R740 because the
# R770 (57 GiB in Slurm) is busy with 34025. Self-hosted tree 0043fbdb13cbc2116294bbbcc218b529cec92035,
# inputs key 31c588b9512ca497065c38abf9eebddfc4dacd3266029531e15f8ee362e1e2f8 (PENDING).
#
# Prediction, registered before submission (2026-12-02 ~03:00 UTC):
#   gen1 = ecddf45335443150a5f0058354cb03cd30c32d2dfda5db6fe5964fc4ef17052e, the sha of the same build on
#     sounio-ws for this commit (139,538,935 bytes, same size as 0c76's gen1: only two constants change).
#   fixpoint gen2 == gen3, rc 0, IR parity PASS.
#   MaxRSS within +3% of 39,617,828 K (34021); wall time longer than on the R770.
# Model: #3783 flips SPEC_GENERIC_BODIES_ON to 1 and the env test to "0". With the check on, the specializer
#   parks never-instantiated generic fn templates; the compiler's own source declares no generic fn
#   (S2 receipt), so nothing is parked during self-compile and gen2/gen3 differ from 0c76's only by the
#   two constants. Falsifier: gen1 differs from the sounio-ws build, gen2 != gen3, rc != 0, IR parity
#   FAIL, or a checker diagnostic on the compiler's own source (that would mean a generic fn exists).
#   If it fails, #3783 is reverted per the process.
HEAD_C="d01f2f99f1"
HEAD_FULL="d01f2f99f121ca68d9eb45e44eab57f4f7a30ea3"
HEAD_TREE="0043fbdb13cbc2116294bbbcc218b529cec92035"
SELF="$0"
REMOTE="https://github.com/Sounio-lang/sounio.git"
JOB="${SLURM_JOB_ID:-manual}"
WORK="/tmp/gen2-main-d01f-$JOB"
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
  rec "r-$n-key-${ik:-none}"
  ( cd "$d" && SOUNIO_BUILD_LOCK="$WORK/$n.lock" bash scripts/ci/build_modular_madaros.sh "$WORK/$n.gen1" > "$WORK/$n.build.log" 2>&1 )
  [[ -x "$WORK/$n.gen1" ]] || die "build $n"
  rec "r-$n-${c:0:10}-gen1-$(sha "$WORK/$n.gen1")"
  local t0=$SECONDS rc=0
  ( cd "$d" && srun --ntasks=1 --cpus-per-task=4 --mem=0 --job-name="$n-gate" --export=ALL \
      env MADAROS_BIN="$WORK/$n.gen1" SOUNIO_MADAROS_FP_DIR="$WORK/$n.fp" SOUNIO_MADAROS_FP_MIN_INTO_ACC_DONE=122 \
      bash scripts/ci/madaros_fixed_point_gate.sh < /dev/null > "$WORK/$n.gate.log" 2>&1 ) || rc=$?
  rec "r-$n-gate-rc$rc-s$((SECONDS - t0))"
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
