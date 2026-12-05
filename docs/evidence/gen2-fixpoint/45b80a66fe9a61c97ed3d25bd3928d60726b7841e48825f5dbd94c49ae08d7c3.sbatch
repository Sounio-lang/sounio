#!/usr/bin/env bash
#SBATCH --job-name=gen2-gate-3487
#SBATCH --no-requeue
#SBATCH --partition=gpu-orangefs
#SBATCH --nodelist=gpuorangefs-r770-proxmox
#SBATCH --cpus-per-task=4
#SBATCH --mem=54G
#SBATCH --time=08:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/gen2-gate-3487-%j.log
#
# Fixed-point gate for PR #3487 (fix/stage0-refuse-field-name-hash: Stage 0 refuses a field index
# invented from the field name, hard-error reason 11; ADR-026 amendment 2026-11-09) at e023b1afe4,
# = #3487 + merge of main (2026-12-05) + the ref-return field fix (e023b1afe). Inputs key 45b80a66fe9a61c97ed3d25bd3928d60726b7841e48825f5dbd94c49ae08d7c3, self-hosted tree a57fe435a6584cd8ad5eda4683d51dddda72a55f.
# Supersedes the never-run preregistration for key ce6dd88e (the fix changed lower.sio).
# Built from template ed21b756...sbatch (#3752) without its Q1 LLM step, which is specific to that PR.
# Prediction, registered before submission (2026-12-05):
#   Q1 rung fixpoint, gen2 == gen3, gate rc 0, gen1/gen2 IR parity PASS, into_acc_done >= 122.
#   Q2 no "field access(es) whose index is not in the layout table" in the gate log: every receiver the
#      compiler reads a field through is typed. Basis: the census on #3046 + #3487 (run 42633631312,
#      0 sites) and the exact-head proof on 802942224 (run 42673186798, MADAROS_FIXED_POINT_OK).
#   Q3 gate MaxRSS <= 1.15 x 39,484,072 K (the #3752 receipt); wall about 5.5 ks on the R770.
# Model: the refusal fires only where the lowerer would otherwise hash a field name. Main's 1599 commits
#   since 802942224 may add untyped receivers; each would surface as a Q2 failure naming the function.
# Falsifier: a reason-11 refusal in the gate log (Q2) and so gen2 not emitted; gen2 != gen3; rc != 0;
#   IR parity FAIL; OOM; key at node != 45b80a66.
# Results: r-head-tree-, r-head-key-, r-head-<c>-gen1-, r-head-gate-rc, r-head-gen2-, r-head-gen3-, r-head-log-...
# Submit from t560: cat this file /etc/ssl/certs/ca-certificates.crt | slurm-live sbatch -
set -uo pipefail
HEAD_FULL="e023b1afe4a1dc39f95b42ecf203cae0e16dd055"
HEAD_TREE="a57fe435a6584cd8ad5eda4683d51dddda72a55f"
SELF="$0"
REMOTE="https://github.com/Sounio-lang/sounio.git"
JOB="${SLURM_JOB_ID:-manual}"
WORK="/tmp/gen2-gate-3487-$JOB"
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
  { grep -m 8 -E "reached|rung|FAIL|error|Error|PASS|_OK|into_acc_done|not in the layout table|^         - " "$WORK/$n.gate.log"; tail -n 3 "$WORK/$n.gate.log"; } | while read -r l; do
    rec "r-$n-log-$(echo "$l" | tr -c 'A-Za-z0-9_.:=-' '_' | cut -c1-100)"; done
}
rec "r-node-$(hostname | cut -c1-30)"
arm head "$HEAD_FULL"
rec "r-done"
exit 0
__CA_BUNDLE__
