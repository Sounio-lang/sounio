#!/usr/bin/env bash
#SBATCH --job-name=n01-stage1-main
#SBATCH --no-requeue
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=32
#SBATCH --mem=90G
#SBATCH --time=03:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/n01-stage1-%j.log
#
# N-01 (ledger): re-run bootstrap/model/sporos_stage1_proofs.sh on current main after the Lean 4.33 upgrade,
# the ledger's own criterion for SURVIVED-SEARCH -> DEMONSTRATED.
# Commit under test: main 5c0675427da8192030e59b9a07996ffda2eb87a9 (2026-12-05 09:35 -0300, #3828),
# read with git ls-remote at ~12:40 UTC 2026-12-05.
# Toolchain: official leanprover/lean4 v4.33.0 linux x86_64 release (formal/lean-toolchain pins v4.33.0).
#   Tarball lean-4.33.0-linux.tar.zst sha256 4b3fb03c29a1e0a253fb1d11f9bae3725f19a0dc6fc09b3ea16d2c9df3349e2c
#   (equals the GitHub release asset digest), extracted on t560 into CephFS (nodes have no zstd/curl);
#   the job copies the tree to node-local /tmp and checks its file manifest digest before use.
#
# Prediction, registered before submission (2026-12-05 ~12:55 UTC).
# Model: the 8 SporosX1Final*.lean modules have not changed since c998f4b7 (2026-11-21, the v4.33 port);
#   main has since touched only formal/lakefile.lean (other libraries: Core grammar #3745, sporos_vm, L1_0 #3796)
#   and possibly modules imported transitively via SporosX1Image. Lean 4.33 runs of the same script at
#   ancestors of main (Slurm 24999 at 1f3104308c, 25000 at f287cb3dbb, r740, 72 CPUs) proved 3/3 in a
#   ~25 min step with MaxRSS 45.7 / 48.7 GB. Source scan at main: 0 `sorry`, 0 top-level `axiom` in the
#   SporosX1Final* files. Here the step has 32 CPUs (less module parallelism: lower peak, longer wall).
# P1 script rc 0 and it prints SPOROS_STAGE1_PROOFS_OK.
# P2 #print axioms for each of SporosX1.stage1_oracle_exists_target, stage1_final_target,
#    stage1_final_exit2_target is exactly [propext, Classical.choice, Quot.sound] (subset accepted;
#    no sorryAx, no Lean.ofReduceBool, no custom axiom).
# P3 scan: 0 `sorry` tokens and 0 `axiom` declarations in formal/Bootstrap/SporosX1Final*.lean and
#    SporosX1Image.lean.
# P4 proof step wall 20-50 min; whole job < 60 min.
# P5 proof step MaxRSS 25-55 GiB (well under the 90G allocation).
# Falsifiers: any target missing or with another axiom; a Lean error in any SporosX1Final* module
#   (regression from main's lakefile/transitive changes); OOM at 90G; rc != 0. Any of these keeps N-01
#   at SURVIVED-SEARCH and is logged as an anomaly before being classified.
set -uo pipefail
HEAD_FULL="5c0675427da8192030e59b9a07996ffda2eb87a9"
LEAN_SRC="/orangefs/training/claude/n01-lean-4.33.0/lean-4.33.0-linux"
LEAN_TREE_DIGEST="411d83bd26672f2831064e294f000982d976c506247e6ee83e11f3e089414464"
SELF="$0"
REMOTE="https://github.com/Sounio-lang/sounio.git"
JOB="${SLURM_JOB_ID:-manual}"
WORK="/tmp/n01-$JOB"
OUT="/orangefs/training/claude/n01-out-$JOB"
CA="$WORK/ca.crt"
rec() { srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name="$1" true < /dev/null > /dev/null 2>&1 || true; }
tag() { echo "$*" | tr -c 'A-Za-z0-9_.:=+-' '_' | cut -c1-110; }
publish() { mkdir -p "$OUT" && cp -f "$WORK"/*.log "$WORK"/*.txt "$OUT"/ 2>/dev/null; cp -f "/tmp/n01-stage1-$JOB.log" "$OUT"/job.log 2>/dev/null; true; }
die() { rec "r-abort-$(tag "$*")"; publish; exit 2; }
sha() { [[ -s "$1" ]] && sha256sum "$1" | cut -c1-64 || echo none; }
mkdir -p "$WORK/home" || die mkdir
export HOME="$WORK/home" XDG_CACHE_HOME="$WORK/home/.cache"
awk 'f { print } /^__CA_BUNDLE__$/ { f = 1 }' "$SELF" > "$CA"
grep -q 'BEGIN CERTIFICATE' "$CA" 2>/dev/null || cp /etc/ssl/certs/ca-certificates.crt "$CA" 2>/dev/null || die "no CA"
rec "r-node-$(tag "$(hostname)")-cpus$(nproc)"
# toolchain: copy to node-local scratch, verify manifest digest
cp -a "$LEAN_SRC" "$WORK/lean" || die leancopy
( cd "$WORK/lean" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum ) > "$WORK/lean_tree.txt"
[[ "$(sha "$WORK/lean_tree.txt")" == "$LEAN_TREE_DIGEST" ]] || die "lean tree digest $(sha "$WORK/lean_tree.txt")"
export PATH="$WORK/lean/bin:$PATH"
rec "r-toolchain-$(tag "$(lean --version)")"
# source: exact commit
d="$WORK/src"
git init -q "$d" || die init
git -C "$d" -c http.sslCAInfo="$CA" fetch -q --depth 1 --no-tags "$REMOTE" "$HEAD_FULL" > /dev/null 2>&1 || die fetch
git -C "$d" -c advice.detachedHead=false checkout -q --detach FETCH_HEAD || die checkout
[[ "$(git -C "$d" rev-parse HEAD)" == "$HEAD_FULL" ]] || die head
rec "r-commit-${HEAD_FULL:0:12}-pin-$(tag "$(cat "$d/formal/lean-toolchain")")"
# P3 scan (supplementary to #print axioms, which covers the transitive closure)
( cd "$d/formal/Bootstrap" && for f in SporosX1Final*.lean SporosX1Image.lean; do
    s=$(grep -c -w 'sorry' "$f"); a=$(grep -c -E '^[[:space:]]*(@\[[^]]*\][[:space:]]*)?((private|protected|noncomputable|unsafe)[[:space:]]+)*axiom[[:space:]]' "$f")
    echo "$f sorry=$s axiom=$a sha256=$(sha256sum "$f" | cut -c1-64)"; done ) > "$WORK/scan.txt"
cat "$WORK/scan.txt"
rec "r-scan-sorry$(awk -F'sorry=' '{split($2,x," "); s+=x[1]} END{print s+0}' "$WORK/scan.txt")-axiom$(awk -F'axiom=' '{split($2,x," "); s+=x[1]} END{print s+0}' "$WORK/scan.txt")-files$(wc -l < "$WORK/scan.txt")"
( cd "$d/formal" && grep -rl -w 'sorry' --include='*.lean' Bootstrap Sporos 2>/dev/null ) > "$WORK/sorry_files_all.txt"
rec "r-scan-wide-sorryfiles$(wc -l < "$WORK/sorry_files_all.txt")"
# P1/P2/P4/P5: the proof script itself, as its own step for Elapsed/MaxRSS
t0=$SECONDS
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-32}" --mem=0 --job-name=n01-stage1-run \
  bash -c "cd '$d' && bash bootstrap/model/sporos_stage1_proofs.sh" < /dev/null > "$WORK/run.log" 2>&1
rc=$?
rec "r-run-rc$rc-s$((SECONDS - t0))"
grep -E "^'SporosX1\.stage1_" "$WORK/run.log" > "$WORK/axioms.txt"
cat "$WORK/axioms.txt"
rec "r-axioms-lines$(wc -l < "$WORK/axioms.txt")-sha$(sha "$WORK/axioms.txt" | cut -c1-16)"
while read -r l; do rec "r-ax-$(tag "$(echo "$l" | sed -E "s/^'SporosX1\.//; s/' depends on axioms: / /")")"; done < "$WORK/axioms.txt"
grep -q '^SPOROS_STAGE1_PROOFS_OK$' "$WORK/run.log" && rec "r-SPOROS_STAGE1_PROOFS_OK" || rec "r-NO_OK_MARKER"
if [[ $rc -ne 0 ]]; then grep -m4 -E 'error' "$WORK/run.log" | while read -r l; do rec "r-err-$(tag "$l")"; done; fi
echo "run.log sha256 $(sha "$WORK/run.log")"; echo "axioms.txt sha256 $(sha "$WORK/axioms.txt")"
publish
rec "r-published-$(tag "$OUT")"
rm -rf "$WORK/src/formal/.lake" "$WORK/lean"
exit $rc
__CA_BUNDLE__
