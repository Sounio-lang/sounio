#!/bin/bash
#SBATCH --job-name=gen2-bcdef
#SBATCH --no-requeue
#SBATCH --partition=cpu-hpc
#SBATCH --qos=selfcompile
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/gen2-bcdef-%j.log
#
# gen2 fixed point with the ADR-023 §1 bounds check ON BY DEFAULT: PR feat/bounds-check-default-on
# head 61da908f5d (main 2f1f366131 = #3805 + NC_BOUNDS_CHECK defaults to 1, opt-out
# SOUNIO_NV2_BOUNDS_CHECK=0). Self-hosted tree 5ba896577c745c559a8ed6142bf9f0e995eecf89,
# inputs key 17a49b60a0a657f965b6b9432469b9e320d84d3ba9891a1f4f9f4d25df3e2b90 (from the gate on the head).
# The gate does not set SOUNIO_NV2_BOUNDS_CHECK, so gen1 emits a CHECKED gen2, and gen2 a checked gen3.
#
# Prediction, registered before submission (2026-12-04 ~07:30 UTC):
#   gen1 = 5e36840156bbc466880561cfcaccc3cd7c009abaeab50834d388e52a285c40e1 (workspace build of this tree,
#     139,733,952 B; the seed-built gen1 does not depend on NC_BOUNDS_CHECK's default).
#   check rung rc 0, 0 errors. No exit 101 in gen2 -> gen3 (34060 found none after #3790).
#   gen2 == gen3; gate rc 0; IR parity PASS.
#   checked gen2 size 186.0..188.5 MB: the unchecked gen2 of this lineage is ~183.4 MB and the check
#     adds ~76k sites x 44 B = +1.8 % (34060 checked gen2 was 186,790,344 B, before #3797/#3803).
#     Recorded as step r-head-gen2size-<bytes>.
#   gate MaxRSS within +5 % of 40,495,632 K (34118, unchecked, same tree but the default).
# Model: the check is a pure guard (34117: no outcome changes on 3,244 programs); the compiler's own
#   self-compile has no out-of-range index the check can see (34060). Falsifier: an exit 101 at gen3
#   (a real out-of-range index in the compiler, or a check defect: classify), gen2 != gen3, rc != 0,
#   size outside the band (a cost model error).
HEAD_C="61da908f5d"
HEAD_FULL="61da908f5d24524a1d80eabc4215ab937c28135b"
HEAD_TREE="5ba896577c745c559a8ed6142bf9f0e995eecf89"
SELF="$0"
REMOTE="https://github.com/Sounio-lang/sounio.git"
JOB="${SLURM_JOB_ID:-manual}"
WORK="/tmp/gen2-bcdef-$JOB"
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
  rec "r-$n-gen2size-$(stat -c %s "$WORK/$n.fp/madaros.gen2" 2>/dev/null || echo none)"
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
