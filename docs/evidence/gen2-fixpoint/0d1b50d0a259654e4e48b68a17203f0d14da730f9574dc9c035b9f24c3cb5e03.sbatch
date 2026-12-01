#!/usr/bin/env bash
#SBATCH --job-name=gen2-gate-ffmodels3
#SBATCH --no-requeue
#SBATCH --partition=gpu-orangefs
#SBATCH --nodelist=gpuorangefs-r770-proxmox
#SBATCH --cpus-per-task=4
#SBATCH --mem=54G
#SBATCH --time=08:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/gen2-gate-ffmodels3-%j.log
#
# Fixed-point gate for PR #3765 (feat/molecular-simplex-systems) after merging main ea4e60fc61 (#3752 landed).
# Head ee76e673f8 = #3765 (stdlib/molecular forcefield_models + generator + twin + tests) on top of main.
# Compiler input key 0d1b50d0a259654e4e48b68a17203f0d14da730f9574dc9c035b9f24c3cb5e03,
# self-hosted tree cfbb8f933f7bc8c4bbd8f9f6e2804b21754660e3 (= main's, = #3752 gate 33877's).
# --mem=54G: the R770 advertises 57,344 MB now (60G refused at submission for 33877).
#
# Prediction, registered before submission (2026-11-30 ~06:35 UTC):
#   gen1 = 36f1c2650fb8b23c07542c98079107f0c0e50876b9ce3f8b6fd208c585cc69bf and
#   gen2 = gen3 = 0c1a991b9df613f1966306e87518dfcab36d6c9d34986ef6b17c9ddc18e61920, the hashes of #3752's gate 33877;
#   rc 0, IR parity PASS (6 programs); gate MaxRSS within 1% of 39,495,628 K; wall about 5.5 ks (not a criterion).
# Model: same self-hosted tree as 33877; #3765 adds only stdlib/molecular, scripts/molecular, tests and docs,
#   which the self-compile does not read (shown for the previous base by 33344 vs 33834: same hashes, keys differ).
# Falsifier: any hash different from 33877's (log as an anomaly before explaining), gen2 != gen3, rc != 0, OOM.
# Results as Slurm step names: r-head-tree-, r-head-key-, r-head-<c>-gen1-, r-head-gate-rc, r-head-gen2-, r-head-gen3-, ...
# Submit (t560 drained): cat this file /etc/ssl/certs/ca-certificates.crt > job.sbatch on sounio-ws; sbatch job.sbatch
set -uo pipefail
HEAD_C="ee76e673f8"
HEAD_FULL="ee76e673f85d99394b04680166c287202ebdc45f"
HEAD_TREE="cfbb8f933f7bc8c4bbd8f9f6e2804b21754660e3"
SELF="$0"
REMOTE="https://github.com/Sounio-lang/sounio.git"
JOB="${SLURM_JOB_ID:-manual}"
WORK="/tmp/gen2-gate-ffmodels3-$JOB"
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
