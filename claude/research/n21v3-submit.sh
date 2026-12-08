#!/usr/bin/env bash
# Submit the build for a pushed commit: fills the commit into the sbatch, appends the CA bundle,
# and submits a private copy (mktemp, mode 600) so nobody else can swap the script before sbatch reads it.
set -euo pipefail
umask 077
c=${1:?commit}
[[ "$c" =~ ^[0-9a-f]{40}$ ]] || { echo "commit must be a full 40-hex sha" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
dir=/var/lib/cephfs-slurm/training/claude/n21-lineage
[[ -d "$dir" && ! -L "$dir" ]] || { echo "$dir is not a real directory" >&2; exit 2; }
dst=$(mktemp "$dir/sbatch-v3-$c.XXXXXX")
sed "s/@COMMIT@/$c/g" "$here/2026-12-07-n21-lineage-v3.sbatch" > "$dst"
cat /etc/ssl/certs/ca-certificates.crt >> "$dst"
sbatch --parsable "$dst"
