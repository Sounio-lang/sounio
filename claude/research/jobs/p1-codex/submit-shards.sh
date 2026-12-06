#!/usr/bin/env bash
set -euo pipefail
base=/var/lib/cephfs-slurm/training/claude/p1-codex
E=$base/evidence
src=$1
layout=$2
build=${src##*-}
pkg=${src%-*}
files=("$E/layout-$layout"/group-*.txt)
prefix=
directory=layout-$layout
if [[ $layout == 34499 ]]; then
  prefix=early-
elif [[ $layout == 34492 ]]; then
  prefix=final-
  directory=remaining-$layout
  mkdir -p "$E/$directory"
  for file in "${files[@]}"; do
    awk 'NR==FNR {early[$0]; next} !($0 in early)' "$E/layout-34499/modules.txt" "$file" > "$E/$directory/${file##*/}"
  done
  cat "$E/layout-34499/modules.txt" "$E/$directory"/group-*.txt | LC_ALL=C sort > "$E/$directory/union.txt"
  cmp "$E/layout-$layout/modules.txt" "$E/$directory/union.txt"
  files=("$E/$directory"/group-*.txt)
else
  (( ${#files[@]} > 1 )) || exit 0
fi
submit() {
  /usr/local/bin/sbatch --test-only "$@" >&2
  /usr/local/bin/sbatch --parsable "$@"
}
for file in "${files[@]}"; do
  [[ -s $file ]] || continue
  group=${file##*/}; idx=${group#group-}; idx=${idx%.txt}
  mode="shard-$prefix$idx"
  mem=12G
  expTime=00:35:00
  checkTime=02:30:00
  if [[ $idx == 1 ]] || grep -Eq '^Bootstrap\.(SporosX1Final|SporosVm)' "$file"; then mem=90G; expTime=03:00:00; checkTime=12:00:00; fi
  exportMem=12G
  eid=$(submit --mem="$exportMem" -t "$expTime" "$base/export.sbatch" "$src" --group "$directory/$group")
  echo "$pkg $build $mode export $eid" >> "$E/pipeline.txt"
  dep=(--dependency="afterok:$eid" --kill-on-invalid-dep=yes)
  jid=$(submit "${dep[@]}" --mem="$mem" -t "$checkTime" "$base/check.sbatch" "$eid" profile k2 k1 k3)
  echo "$pkg $build $mode check $jid" >> "$E/pipeline.txt"
  oj=$(submit "${dep[@]}" --mem="$mem" -t "$checkTime" "$base/check.sbatch" "$eid" timed-k1 timed-k2 timed-k3 ops)
  echo "$eid $oj timed-k1 timed-k2 timed-k3 ops" >> "$E/observers.txt"
  aj=$(submit "${dep[@]}" "$base/audit.sbatch" "$src" "$eid")
  echo "$eid $aj" >> "$E/audits.txt"; echo "$aj" >> "$E/extra-jobs.txt"
  # Check the safe-domain complement for a checker that refuses partial input during parsing.
  sf=$(submit --mem="$exportMem" -t "$expTime" "$base/export.sbatch" "$src" --group "$directory/$group" --safe)
  echo "$pkg $build safe-$prefix$idx export $sf" >> "$E/pipeline.txt"
  sj=$(submit --dependency="afterok:$sf" --kill-on-invalid-dep=yes --mem="$mem" -t "$checkTime" "$base/check.sbatch" "$sf" profile k2 timed-k2)
  echo "$pkg $build safe-$prefix$idx check $sj" >> "$E/pipeline.txt"
  echo "$sf $sj timed-k2" >> "$E/observers.txt"
done
