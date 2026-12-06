#!/usr/bin/env bash
#SBATCH --job-name=p1-codex-consolidated
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=8
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/p1-codex/evidence/consolidated-%j.log
# Corpus 5ba5dbccbf863466f07e24238a93e1840b8ec7c8.
# P1.1 predicts agreement. P1.3 predicts k2/k1=0.5-2, k3/k1=1.2-2. P1.4 predicts <=96 GiB.
# All kernel and observer arms were running or complete at consolidation. Parallelize remaining evidence checks here.
set -euo pipefail
base=/orangefs/training/claude/p1-codex
export E=$base/evidence
work=/tmp/p1-consolidated-$SLURM_JOB_ID
out=$E/consolidated-$SLURM_JOB_ID
mkdir -p "$work/home" "$out"
cd "$work"
export HOME="$work/home" XDG_CACHE_HOME="$work/home/.cache"
export RESULT="$out"
# Format: replay job, export job, profile job, arms.
cat > plan <<'PLAN'
34574 34572 34574 profile k2 k1 k3
34576 34572 34574 timed-k1 timed-k2 timed-k3 ops
34582 34580 34582 profile k2 timed-k2
34670 34668 34670 profile k2 k1 k3
34672 34668 34670 timed-k1 timed-k2 timed-k3 ops
34684 34680 34682 timed-k1 timed-k2 timed-k3 ops
34690 34688 34690 profile k2 timed-k2
PLAN
cat > verify-arm <<'SH'
#!/usr/bin/env bash
set -euo pipefail
job=$1; stream=$2; profile=$3; arm=$4
dir=$E/check-$job
cmp "$E/export-$stream/SHA256SUMS" "$dir/SHA256SUMS"
row=$(awk -F '\t' -v arm="$arm" '$1==arm {n++; print} END{if(n!=1)exit 1}' "$dir/times.tsv")
read -r _ rc wall rss <<< "$row"
[[ $rss =~ ^[1-9][0-9]*$ ]]
awk -v wall="$wall" 'BEGIN{exit !(wall>0)}'
file=$dir/$arm.log
measurements=0
if [[ $rc != 0 ]]; then
  [[ $rc == 2 && ( $arm == k2 || $arm == timed-k2 ) ]]
  grep -q 'unsafe and partial definitions not supported' "$file"
  awk -F '\t' '$8=="true"||$9=="true" {print $3; found=1;exit} END{if(!found)exit 1}' "$E/check-$profile/rows.tsv" > "$RESULT/rejected-$job-$arm.txt"
else
  case "$arm" in
    timed-k2)
      expected=$(awk 'END{print NR-1}' "$E/check-$profile/rows.tsv")
      measurements=$(perl -0777 -pe 's/Checked \d+ declarations with no errors\n//' "$file" |
        awk -F '\t' '$1=="P1TIME"{if(NF!=3||$2!~/^[0-9]+$/||$3!=++n)bad=1} END{print n;exit bad}')
      [[ $expected == "$measurements" ]];;
    timed-k1|timed-k3) measurements=$(grep -c '^P1TIME' "$file");;
    ops) measurements=$(grep -c '^P1OPS' "$file");;
    profile) measurements=$(awk 'END{print NR-1}' "$dir/rows.tsv");;
    k1) grep -q 'Accepted .* declarations' "$file";;
    k2) grep -q 'Checked .* declarations with no errors' "$file";;
    k3) grep -q 'checked .* declarations' "$file";;
    *) exit 64;;
  esac
fi
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$job" "$stream" "$arm" "$rc" "$wall" "$rss" "$measurements" > "$RESULT/$job-$arm.tsv"
SH
chmod +x verify-arm
awk '{for(i=4;i<=NF;i++)print $1,$2,$3,$i}' plan > worklist
rc=0
srun -n1 -c"$SLURM_CPUS_PER_TASK" --mem=0 -J p1-verify "$base/bin/time" -f '%e %M' -o "$work/time" xargs -P "$SLURM_CPUS_PER_TASK" -n4 -a "$work/worklist" "$work/verify-arm" || rc=$?
read -r sec rss < <(tail -1 "$work/time")
srun -n1 -c1 --mem=0 -J "r-p1-verify-rc$rc-s${sec%.*}-rss$rss" true
if ((rc == 0)); then
  cat "$out"/*.tsv | LC_ALL=C sort > "$out/summary.tmp"
  mv "$out/summary.tmp" "$out/summary.tsv"
fi
echo "$rc" > "$out/rc"
rm -rf "$work"
exit "$rc"
