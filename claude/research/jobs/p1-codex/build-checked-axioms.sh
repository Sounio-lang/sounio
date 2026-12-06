#!/usr/bin/env bash
set -euo pipefail
base=${1:?staging directory}
here=$(cd "$(dirname "$0")" && pwd)
cd "$base/src/lean4lean"
export PATH="/var/lib/cephfs-slurm/training/claude/n01-lean-4.33.0/lean-4.33.0-linux/bin:$PATH" LEAN_NUM_THREADS=2
for f in Lean4Lean/{Replay,Expr,TypeChecker}.lean lakefile.toml; do git show "f38a4509971938efcad3474120b64c9b54dcde88:$f" > "$f"; done
cp "$here/CheckedAxioms.lean" .
cat >> lakefile.toml <<'TOML'
[[lean_exe]]
name = "checkedAxioms"
root = "CheckedAxioms"
TOML
lake build checkedAxioms
cp .lake/build/bin/checkedAxioms "$base/bin/"
