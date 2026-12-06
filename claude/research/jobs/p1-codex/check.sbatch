#!/usr/bin/env bash
#SBATCH --job-name=p1-codex-check
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/p1-codex/evidence/check-%j.log
# Corpus 5ba5dbccbf863466f07e24238a93e1840b8ec7c8.
# Predict agreement; three axioms for each named target; k3/k1 1.2–2, k2/k1 0.5–2, peak <=96 GiB.
# Paired P1.5 controls each get 1800s. The optional k3-noNat instrument only disables reduceNat.
set -euo pipefail
base=/orangefs/training/claude/p1-codex
work=/tmp/p1-check-$SLURM_JOB_ID
src=$base/evidence/export-${1:?export job ID}
shift
out=$base/evidence/check-$SLURM_JOB_ID
mkdir -p "$work/home" "$out"
export HOME="$work/home" XDG_CACHE_HOME="$work/home/.cache" LEAN_NUM_THREADS=1
cd "$work"
cp "$src/export.ndjson" "$src/SHA256SUMS" .
sha256sum -c SHA256SUMS
cp SHA256SUMS "$out/"
hostname > "$out/hostname"
: > "$out/nanoda-axioms.txt"
cat > "$work/nanoda.json" <<JSON
{"export_file_path":"$work/export.ndjson","num_threads":1,"stack_size_bytes":268435456,"nat_extension":true,"string_extension":true,"unsafe_permit_all_axioms":true,"unpermitted_axiom_hard_error":false,"pp_output_path":"$out/nanoda-axioms.txt","print_success_message":true}
JSON
worst=0
for arm in "$@"; do
  limit=10800
  case "$arm" in
    profile) cmd=("$base/bin/profile" "$work/export.ndjson" "$src/inventory.jsonl" "$out/rows.tsv" "$out/axioms.tsv");;
    k1) cmd=("$base/bin/kernel" "$work/export.ndjson");;
    k2) cmd=("$base/bin/nanoda_bin" "$work/nanoda.json");;
    ax-k1|ax-k3) cmd=("$base/bin/checkedAxioms" "${arm#ax-}" "$work/export.ndjson");;
    ax-k2) sed 's/"num_threads":1/"num_threads":1,"print_axioms":true/' "$work/nanoda.json" > "$work/print-axioms.json"; cmd=("$base/bin/nanoda_bin" "$work/print-axioms.json");;
    k2-noNat) sed 's/"nat_extension":true/"nat_extension":false/' "$work/nanoda.json" > "$work/noNat.json"; cmd=("$base/bin/nanoda_bin" "$work/noNat.json");;
    timed-k2) cmd=("$base/bin/timed-k2" "$work/nanoda.json");;
    timed-k1) cmd=("$base/bin/timed-k1" "$work/export.ndjson");;
    timed-k3) cmd=("$base/bin/timed-k3" --import "$work/export.ndjson");;
    ops) cmd=("$base/bin/k3-ops" --import "$work/export.ndjson");;
    k3) cmd=("$base/bin/lean4lean-ndjson" --import "$work/export.ndjson");;
    k3-on) cmd=("$base/bin/lean4lean-seed-control" --import "$work/export.ndjson"); limit=1800;;
    k3-off) cmd=("$base/bin/lean4lean-noNat" --import "$work/export.ndjson"); limit=1800;;
    k3-guard-on|k3-guard-off)
      flag=0
      if [[ $arm == k3-guard-off ]]; then
        flag=1
        if ! grep -q "^P1END" "$out/k3-guard-on.log"; then echo "Enabled control did not complete" > "$out/guard-skipped"; continue; fi
      fi
      fuel=()
      if [[ ${P1_RAISE_FUEL:-0} == 1 ]]; then
        # Paired follow-up after the default-fuel rejection. Preserve recursion-depth limits.
        fuel=(--config:whnf=10000000000 --config:whnfEager=10000000000 --config:lazyDelta=10000000000 --config:etaExpand=10000000000)
      fi
      cmd=(env P1_SEED_TARGET="${P1_SEED_TARGET:-X86Min.SeedA.iter_false_none}" P1_DISABLE_NAT="$flag" "$base/bin/k3-seed-guard" "${fuel[@]}" --import "$work/export.ndjson");;
    *) exit 2;;
  esac
  rc=0
  srun -n1 -c1 --mem=0 -J "p1-$arm" "$base/bin/time" -f '%e %M' -o "$out/$arm.time" timeout -k 10 "$limit" "${cmd[@]}" > "$out/$arm.log" 2>&1 || rc=$?
  if [[ $arm == k3-guard-* && $rc == 0 ]] && ! grep -q "^P1END" "$out/$arm.log"; then rc=65; fi
  read -r wall rss < <(tail -1 "$out/$arm.time") || { wall=0; rss=0; ((rc != 0)) || rc=1; }
  echo -e "$arm\t$rc\t$wall\t$rss" >> "$out/times.tsv"
  srun -n1 -c1 --mem=0 -J "r-p1-$arm-rc$rc-s${wall%.*}-rss$rss" true || exit 1
  (( rc <= worst )) || worst=$rc
done
echo "$worst" > "$out/rc"
rm -rf "$work"
exit "$worst"
