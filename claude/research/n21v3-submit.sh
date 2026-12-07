#!/usr/bin/env bash
# Submit the v3 build for a pushed commit: fills the commit into the sbatch and appends the CA bundle.
set -euo pipefail
c=${1:?commit}
here=$(cd "$(dirname "$0")" && pwd)
dst=/var/lib/cephfs-slurm/training/claude/n21-lineage/sbatch-v3-$c.sbatch
sed "s/@COMMIT@/$c/g" "$here/2026-12-07-n21-lineage-v3.sbatch" > "$dst"
cat /etc/ssl/certs/ca-certificates.crt >> "$dst"
sbatch --parsable "$dst"
