#!/usr/bin/env bash
#SBATCH --job-name=tribe-i0-deep-gpu
#SBATCH --partition=gpu-orangefs
#SBATCH --qos=gpuorangefs
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --output=/orangefs/training/claude/tribe-music/receipts/runtime/deep/slurm-%x-%j.out
#SBATCH --error=/orangefs/training/claude/tribe-music/receipts/runtime/deep/slurm-%x-%j.err

set -euo pipefail
# I0 deep audit; I-P3 remains unchanged: cpu-hpc nodes have no container runtime.
# This audit intentionally requests no GRES to avoid colliding with live GPU leases.

set +e
RESULT_ROOT=/orangefs/training/claude/tribe-music/receipts/runtime/deep
RESULT_DIR="$RESULT_ROOT/gpu-${SLURM_JOB_ID}"
mkdir -p "$RESULT_DIR"
RESULT="$RESULT_DIR/probe.txt"
CANDIDATES="$RESULT_DIR/candidates.txt"
: > "$CANDIDATES"

{
  echo 'status=OBSERVED'
  echo "job_id=${SLURM_JOB_ID}"
  echo "node=${SLURMD_NODENAME:-unknown}"
  echo "partition=${SLURM_JOB_PARTITION}"
  echo "qos=${SLURM_JOB_QOS:-unknown}"
  echo 'prediction.I0-P3=cpu-hpc nodes have no container runtime'
  echo 'gres_requested=none'
  echo "PATH=${PATH:-NOT_SET}"
  echo "MODULEPATH=${MODULEPATH:-NOT_SET}"
  echo "SPACK_ROOT=${SPACK_ROOT:-NOT_SET}"
  echo "NIX_PATH=${NIX_PATH:-NOT_SET}"
  echo "FS_LICENSE=${FS_LICENSE:-NOT_SET}"
  echo "kernel=$(uname -srvmo)"
  echo "glibc=$(getconf GNU_LIBC_VERSION 2>&1)"
  for tool in apptainer singularity docker podman fmriprep recon-all freesurfer; do
    if command -v "$tool" >/dev/null 2>&1; then
      path=$(command -v "$tool")
      echo "command-v-$tool=$path"
      "$path" --version 2>&1 | head -3
      sha256sum "$path"
    else
      echo "command-v-$tool=NOT_FOUND"
    fi
  done
  echo '-- type -a --'
  type -a apptainer singularity docker podman fmriprep recon-all freesurfer 2>&1
  echo '-- ldconfig --'
  ldconfig -p 2>/dev/null | rg -i 'apptainer|singularity|freesurfer|fmriprep' || true
  echo '-- nvidia-smi --'
  nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used --format=csv,noheader 2>&1 || true
  echo '-- modules --'
  if test -f /etc/profile.d/modules.sh; then . /etc/profile.d/modules.sh; fi
  if type module >/dev/null 2>&1; then module avail 2>&1 | rg -i 'apptainer|singularity|freesurfer|fmriprep' || true; else echo module=NOT_FOUND; fi
  echo '-- spack --'
  if command -v spack >/dev/null 2>&1; then spack find -p apptainer singularity freesurfer fmriprep 2>&1 | head -200; else echo spack=NOT_FOUND; fi
  echo '-- nix --'
  if command -v nix >/dev/null 2>&1; then nix profile list 2>&1 | rg -i 'apptainer|singularity|freesurfer|fmriprep' || true; else echo nix=NOT_FOUND; fi
  echo '-- candidate paths --'
  cat "$CANDIDATES"
} > "$RESULT"

for root in /opt /usr/local /cm /nix /orangefs/training/claude/tribe-music; do
  if test -d "$root"; then
    timeout 45s find "$root" -xdev -maxdepth 8 -type f \
      \( -iname 'apptainer' -o -iname 'singularity' -o -iname 'fmriprep' -o -iname 'recon-all' -o -iname 'license.txt' -o -name '.license' -o -iname '*.sif' -o -iname '*fmriprep*' -o -iname '*freesurfer*' \) \
      -print >> "$CANDIDATES" 2>/dev/null || echo "search-timeout-or-error=$root" >> "$CANDIDATES"
  fi
done
sort -u "$CANDIDATES" -o "$CANDIDATES"

{
  echo '-- candidate hashes and versions --'
  while IFS= read -r path; do
    test -f "$path" || continue
    printf 'candidate=%s\n' "$path"
    stat -c 'mode=%A size=%s' "$path" 2>&1
    sha256sum "$path" 2>&1
    case "$path" in
      *.sif|*/apptainer|*/singularity|*/fmriprep|*/recon-all) "$path" --version 2>&1 | head -3;;
    esac
  done < "$CANDIDATES"
  echo "finished=$(date --iso-8601=seconds)"
} >> "$RESULT"

sha256sum "$RESULT" > "$RESULT_DIR/SHA256SUMS"
printf 'OBSERVED deep_probe=%s sha256=%s\n' "$RESULT" "$(cut -d' ' -f1 "$RESULT_DIR/SHA256SUMS")"
exit 0

# --- I0_CA_BUNDLE_FOLLOWS ---
