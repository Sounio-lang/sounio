#!/usr/bin/env bash
#SBATCH --job-name=gen2-gate-3752b
#SBATCH --no-requeue
#SBATCH --partition=gpu-orangefs
#SBATCH --nodelist=gpuorangefs-r770-proxmox
#SBATCH --cpus-per-task=4
#SBATCH --mem=54G
#SBATCH --time=08:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/gen2-gate-3752-%j.log
#
# Fixed-point gate for PR #3752 (fix/linux-x86-exit-group: Linux x86-64 process exit via exit_group 231,
# re-landing #292) at 2b7ccd87ef = #3752 + merge of #3764 head d9e3ffbf97 (itself 0 behind main e252abd02c).
# Inputs key ed21b7567c78a196398ea9e8c5f95a6f6f83fae81686995e19beb626f7d2a330 (computed before submission in the
# chat workspace and on the Mac clone), self-hosted tree cfbb8f933f7bc8c4bbd8f9f6e2804b21754660e3. The key is
# content-addressed (path + object id), so this receipt stays valid on main once #3764 lands unchanged.
# Supersedes the never-run preregistration for key de3503ad (docs/evidence/gen2-fixpoint/de3503ad....sbatch).
#
# RERUN 2026-11-30 ~03:40 UTC (33838 lost to R740 NODE_FAIL 03:07:56) at a80811d915 = 2b7ccd87ef + merge of main 67bf9dd7b3,
# zero-diff merge: same tree cfbb8f93, same key ed21b756 (checked on the Mac clone). Q2 refined: gen1 = 36f1c265... (33838).
# Q5 wall on the R770 alone: about 5.5 ks (the 33838 overrun was on a shared, failing R740).
# Prediction, registered before submission (2026-11-29 ~21:25 BRT):
#   Q1 (before the gate) tests/llm/llm_v2_q4_soa_parity.sio run with this gen1 on a host with an NVIDIA driver
#      (L4) exits by itself with rc 0 and LLM_V2_Q4_SOA_PARITY_PASS in < 120 s. Control: the same test with the
#      #3764 gen1 aea91798 on the R740 (jobs 33835, 33837) stayed Zl with a live cuda* thread in poll until killed.
#   Q2 gen1 sha256 != aea91798... (the source differs).
#   Q3 rung fixpoint, gen2 == gen3, gate rc 0, gen1/gen2 IR parity PASS (6 programs).
#   Q4 gen2 sha256 != 8a97f91f... (gen1 now emits 231 where #3764 emitted 60).
#   Q5 gate MaxRSS <= 1.15 x 39,484,072 K; wall about 5.5 ks.
# Model: the patch changes only the immediate in the exit sequences (60 -> 231) on process-exit paths; IR is
#   untouched, so IR parity and the fixpoint carry over; exit_group ends every thread, so the driver thread can
#   no longer keep the process alive. The post-fork execve-failure paths keep 60 by design.
# Falsifier: Q1 hang or rc != 0; gen2 != gen3; rc != 0; IR parity FAIL; OOM; key at node != ed21b756...
# Results: r-head-tree-, r-head-key-, r-head-<c>-gen1-, r-q4-rc<rc>-s<sec>-<marker>, r-head-gate-rc, r-head-gen2-, ...
# Submit from t560: cat this file /etc/ssl/certs/ca-certificates.crt | slurm-live sbatch -
set -uo pipefail
HEAD_C="a80811d915d3c17e90f9b7b166c5902609e01519"
HEAD_FULL="2b7ccd87ef1dae4b10c7ba437681d65646a093a4"
HEAD_TREE="cfbb8f933f7bc8c4bbd8f9f6e2804b21754660e3"
SELF="$0"
REMOTE="https://github.com/Sounio-lang/sounio.git"
JOB="${SLURM_JOB_ID:-manual}"
WORK="/tmp/gen2-gate-3752-$JOB"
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
  local q0=$SECONDS qrc=0
  ( cd "$d" && ulimit -S -s 524288 && CUDA_VISIBLE_DEVICES="" SOUNIO_SOUC_BIN="$WORK/$n.gen1" SOUNIO_SOUC_RAW_MODE=modular SOUNIO_MADAROS_AVAILABLE=1 \
      timeout 300 bash scripts/ci/souc-native-wrapper.sh run tests/llm/llm_v2_q4_soa_parity.sio < /dev/null > "$WORK/q4.out" 2>&1 ) || qrc=$?
  local qm=none; grep -q LLM_V2_Q4_SOA_PARITY_PASS "$WORK/q4.out" && qm=PASS
  rec "r-q4-rc$qrc-s$((SECONDS - q0))-$qm"
  tail -n 2 "$WORK/q4.out" | while read -r l; do rec "r-q4o-$(echo "$l" | tr -c "A-Za-z0-9_.:=-" "_" | cut -c1-100)"; done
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
