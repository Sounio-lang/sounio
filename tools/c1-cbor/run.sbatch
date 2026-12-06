#!/bin/bash
#SBATCH --job-name=c1-codex-cbor
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/c1-codex/slurm-%j.log
set -euo pipefail
share=/orangefs/training/claude/c1-codex
run="$share/run-$SLURM_JOB_ID"
mkdir "$run"
# Slurm's job-private /tmp is mounted on node-local scratch.
work=$(mktemp -d /tmp/c1-codex.XXXXXXXX)
cd "$work"
df -PT .
hostname
tar -xf "$share/stage.tar"
sha256sum --check --quiet verify-stage.sha256
export SOUNIO_SOUC_ENGINE=madaros SOUNIO_REQUIRE_COMMITTED_MADAROS=1
./bin/souc check tools/c1-cbor/cbor.sio > "$run/check.log" 2>&1
./bin/souc compile tools/c1-cbor/cbor.sio -o ./cbor-sio > "$run/compile.log" 2>&1
grep -F 'Madaros v' "$run/compile.log"
sha256sum bin/madaros-linux-x86_64
cp cbor-sio cbor-twin "$run/"
perl tools/c1-cbor/compare.pl corpus.tsv ./cbor-sio ./cbor-twin "$run" | tee "$run/counts.txt"
