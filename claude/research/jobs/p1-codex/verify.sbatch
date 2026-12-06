#!/usr/bin/env bash
#SBATCH --job-name=p1-codex-verify
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:20:00
#SBATCH --chdir=/tmp
#SBATCH --no-requeue
#SBATCH --output=/orangefs/training/claude/p1-codex/evidence/readback-%j.log
# Corpus 5ba5dbccbf863466f07e24238a93e1840b8ec7c8. P1.1 compares the same bytes across kernels.
set -euo pipefail
base=/orangefs/training/claude/p1-codex
E=$base/evidence
work=/tmp/p1-verify-$SLURM_JOB_ID
mkdir -p "$work/home"
cd "$work"
export HOME="$work/home" XDG_CACHE_HOME="$work/home/.cache"
cat > readback.sh <<'SH'
set -euo pipefail
for f in "$1"/export-*/SHA256SUMS; do
  dir=${f%/*}
  (cd "$dir" && sha256sum --status -c SHA256SUMS)
  read -r expected _ < "$dir/bytes"
  size=$(stat -c %s "$dir/export.ndjson")
  [[ $size == "$expected" ]]
  read -r digest _ < "$f"
  printf '%s\t%s\t%s\n' "${dir##*-}" "$size" "$digest"
done
SH
rc=0
srun -n1 -c1 --mem=0 -J p1-readback "$base/bin/time" -f '%e %M' -o "$work/time" bash "$work/readback.sh" "$E" > "$work/streams.tsv" || rc=$?
read -r sec rss < <(tail -1 "$work/time")
srun -n1 -c1 --mem=0 -J "r-p1-readback-rc$rc-s${sec%.*}-rss$rss" true
cp "$work/streams.tsv" "$E/readback-$SLURM_JOB_ID.tsv"
rm -rf "$work"
exit "$rc"
