#!/usr/bin/env bash
# N-21 step 6 (d ⊆ p) — Slurm build of the Sporos lineage modules plus formal/n21wip/ShadowSub.lean.
# SOURCE_COMMIT: @COMMIT@
# PREDICTION_FILE: claude/research/2026-12-08-n21-dsub-prediction.md (frozen at 7e14354a5)
# PREDICTION (frozen): Q1 the 14 execPrim_sub cases (ld/st x4, copy, fill, mcmp, alloc, release,
#   strhash) close by family lemmas with explicit destructuring, +150-300 lines; Q2 default
#   heartbeats, every build < 5 min; Q3 failures are elaboration detail, 3-6 builds to green;
#   Q4 step_sub..lineage_sub_provenance_ds pass with <= 2 fix rounds; Q5 axioms <=
#   [propext, Classical.choice, Quot.sound], no sorry; Q6 0 local builds; Q7 DONE ~60%.
# Results are recorded as Slurm step names r-<module>-<PASS|FAIL|SKIP> (read with sacct).
#SBATCH --job-name=n21-dsub
#SBATCH --no-requeue
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/n21-lineage/slurm-%j.out
#SBATCH --error=/orangefs/training/claude/n21-lineage/slurm-%j.err

set -euo pipefail
export LC_ALL=C
source_commit=@COMMIT@
remote=https://github.com/Sounio-lang/sounio.git
root=/orangefs/training/claude/n21-lineage
out="$root/job-$SLURM_JOB_ID"
work="/tmp/n21-shadow-v3-$SLURM_JOB_ID"
mkdir -m 700 -p "$work/home/.cache" "$out" "$out/inputs" "$out/checkout"
export HOME="$work/home" XDG_CACHE_HOME="$work/home/.cache" GIT_TERMINAL_PROMPT=0
export GIT_SSL_CAINFO="$work/ca.crt" SSL_CERT_FILE="$work/ca.crt"
exec > >(tee "$out/job.stdout") 2> >(tee "$out/job.stderr" >&2)
finish() {
  rc=$?; trap - EXIT
  printf '%s\n' "$rc" > "$out/exit-code"
  (cd "$out" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS) || true
  rm -rf -- "$work"; exit "$rc"
}
trap finish EXIT
awk 'p { print } /^__CA_BUNDLE__$/ { p=1 }' "$0" > "$GIT_SSL_CAINFO"
grep -q 'BEGIN CERTIFICATE' "$GIT_SSL_CAINFO"
sed '/^__CA_BUNDLE__$/q' "$0" > "$out/inputs/job.sbatch"
printf 'node=%s\njob=%s\npartition=%s\nqos=%s\n' "$(hostname)" "$SLURM_JOB_ID" "$SLURM_JOB_PARTITION" "$SLURM_JOB_QOS" | tee "$out/allocation.txt"

# Fetch the commit under test: git if present, else the SHA-addressed GitHub tarball.
if command -v git >/dev/null 2>&1; then
  git init -q "$work/repo"
  git -C "$work/repo" remote add origin "$remote"
  timeout 180 git -C "$work/repo" fetch --depth 1 --no-tags origin "$source_commit"
  git -C "$work/repo" checkout -q -f --detach FETCH_HEAD
  got=$(git -C "$work/repo" rev-parse HEAD)
  git -C "$work/repo" archive HEAD formal claude/research | tar -x -C "$out/checkout"
else
  mkdir -p "$work/tar"
  curl -fsSL --cacert "$GIT_SSL_CAINFO" "https://codeload.github.com/Sounio-lang/sounio/tar.gz/$source_commit" | tar -xz -C "$work/tar"
  d=$(ls -d "$work/tar"/*/); got=${d%/}; got=${got##*-}
  got=$(curl -fsSL --cacert "$GIT_SSL_CAINFO" "https://api.github.com/repos/Sounio-lang/sounio/commits/$source_commit" | sed -n 's/^  "sha": "\([0-9a-f]*\)".*/\1/p' | head -1)
  cp -a "$d/formal" "$out/checkout/"; mkdir -p "$out/checkout/claude"; cp -a "$d/claude/research" "$out/checkout/claude/"
fi
printf 'HEAD=%s expected=%s\n' "$got" "$source_commit" | tee "$out/revisions.txt"
[[ "$got" == "$source_commit" ]]
sha256sum "$out/checkout/claude/research/2026-12-08-n21-dsub-prediction.md" | tee "$out/inputs/prediction.sha256"

lean_root=/orangefs/training/claude/n01-lean-4.33.0/lean-4.33.0-linux
printf 'lean=%s\n' "$lean_root/bin/lean" | tee "$out/lean-toolchain.txt"
"$lean_root/bin/lean" --version | tee -a "$out/lean-toolchain.txt"

CHECKOUT_DIR="$out/checkout" LEAN_ROOT="$lean_root" OUT="$out" \
srun --exclusive -n1 --job-name=r-compile bash -c '
  set -uo pipefail
  d=/tmp/n21-shadow-v3-lean-$SLURM_JOB_ID
  mkdir -m 700 -p "$d/home" "$d/formal"
  export HOME="$d/home"
  cp -a "$CHECKOUT_DIR/formal/." "$d/formal/"
  cd "$d/formal"
  export LEAN_PATH="$d/formal"
  ok=1
  for m in Core Step Check Safe SafeStep Labels Run LabelsSound LabelsSoundGen Shadow ShadowAlign ShadowLabels ShadowSub; do
    f="Sporos/$m.lean"
    if [ ! -f "$f" ]; then echo "$m ABSENT" >> "$OUT/status.tsv"; continue; fi
    if [ "$ok" = 0 ]; then echo "$m SKIP" >> "$OUT/status.tsv"; continue; fi
    t0=$(date +%s)
    if "$LEAN_ROOT/bin/lean" -o "Sporos/$m.olean" "$f" > "$OUT/lean-$m.log" 2>&1; then
      echo "$m PASS $(( $(date +%s) - t0 ))s" >> "$OUT/status.tsv"
    else
      echo "$m FAIL $(( $(date +%s) - t0 ))s" >> "$OUT/status.tsv"; ok=0
    fi
  done
  if [ "$ok" = 1 ] && [ -f n21wip/ShadowSub.lean ]; then
    t0=$(date +%s)
    if "$LEAN_ROOT/bin/lean" n21wip/ShadowSub.lean > "$OUT/lean-ShadowSub.log" 2>&1; then
      echo "ShadowSub PASS $(( $(date +%s) - t0 ))s" >> "$OUT/status.tsv"
    else
      echo "ShadowSub FAIL $(( $(date +%s) - t0 ))s" >> "$OUT/status.tsv"
    fi
  fi
  if [ "$ok" = 1 ] && [ -f Bootstrap/AxiomReport.lean ]; then
    { echo "import Sporos.ShadowSub"; grep "^#print axioms Sporos\." Bootstrap/AxiomReport.lean; } > AxiomReportN21.lean
    want=$(grep -c "^#print axioms" AxiomReportN21.lean)
    "$LEAN_ROOT/bin/lean" AxiomReportN21.lean > "$OUT/lean-AxiomReport.log" 2>&1
    got=$(grep -cE "depends on axioms|does not depend on any axioms" "$OUT/lean-AxiomReport.log")
    if [ "$want" = "$got" ] && ! grep -q sorryAx "$OUT/lean-AxiomReport.log"; then
      echo "AxiomReport PASS n$got" >> "$OUT/status.tsv"
    else
      echo "AxiomReport FAIL want$want-got$got" >> "$OUT/status.tsv"
    fi
  fi
  rm -rf -- "$d"
'
cat "$out/status.tsv"
while read -r m st _; do
  srun -n1 --job-name="r-$m-$st" true < /dev/null || true
done < "$out/status.tsv"
grep -q FAIL "$out/status.tsv" && exit 1
exit 0
__CA_BUNDLE__
