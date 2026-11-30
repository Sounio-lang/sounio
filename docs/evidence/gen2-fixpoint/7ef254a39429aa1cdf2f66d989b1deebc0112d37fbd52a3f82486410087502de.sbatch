#!/usr/bin/env bash
#SBATCH --job-name=gen2-gate-pin2
#SBATCH --no-requeue
#SBATCH --partition=gpu-orangefs
#SBATCH --nodelist=gpuorangefs-r770-proxmox
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=08:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/gen2-gate-pin2-%j.log
#
# Fixed-point gate for PR #3764 (feat/llm-granite-metal-pin2) at head 57388c47b9, 0 behind main e252abd02c
# (main merged in at f603ed68). Compiler inputs key 7ef254a39429aa1cdf2f66d989b1deebc0112d37fbd52a3f82486410087502de
# (computed locally with scripts/ci/gen2_receipt_gate.sh at this head), self-hosted tree
# 7f22876d61f4455919088f485f35e2e9ab76f3aa (HEAD:self-hosted).
#
# Prediction, registered before submission (2026-11-29 ~19:35 BRT):
#   rung fixpoint reached (gen2 == gen3), gate rc 0, gen1/gen2 IR parity PASS.
#   Gate-step MaxRSS <= 1.15 x 39,484,072 K (job 31701); jobs 33019/33344 gave 39.35M/39.48M K.
#   Wall ~5.5 ks on the R770 (33019: 5,533 s; 33344: 5,549 s); <= 1.3 x 5,549 s.
# Model: the branch's delta against main is LLM stdlib/runtime (granite Metal pin-2 files, receipts, docs)
#   plus main's own compiler sources merged in; the merge conflict was resolved by taking main's version of
#   stdlib/llm/epistemic_clinical_pbpk.sio. Nothing in the branch's own delta touches the self-hosted compiler
#   passes, so gen1 compiles the compiler with no new diagnostics and gen2 reproduces gen1's output byte for byte.
#   The inputs key differs from main's because the key covers files the branch changes, not because the
#   compiler's semantics change.
# Falsifier: gen2 != gen3, gate rc != 0, OOM on 60 GiB, a build failure of gen1, or a key at the node
#   different from 7ef254a3... An OOM is a receipt too (rerun on the R740, 512 GiB).
# Results as Slurm step names: r-head-tree-<40hex>, r-head-key-<64hex>, r-head-<c>-gen1-<64hex>,
#   r-head-gate-rc<rc>-s<sec>, r-head-gen2-<64hex>, r-head-gen3-<64hex>, r-head-irparity-..., r-head-log-...
# Submit from t560: cat this file /etc/ssl/certs/ca-certificates.crt | slurm-live sbatch -
set -uo pipefail
HEAD_C="57388c47b9"
HEAD_FULL="57388c47b952c4e2e28197cb081e037413d6a11d"
HEAD_TREE="7f22876d61f4455919088f485f35e2e9ab76f3aa"
SELF="$0"
REMOTE="https://github.com/Sounio-lang/sounio.git"
JOB="${SLURM_JOB_ID:-manual}"
WORK="/tmp/gen2-gate-pin2-$JOB"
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
