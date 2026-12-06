#!/usr/bin/env bash
# Preserve the original serialized proof when Lean's importer coalesces duplicate theorem names.
set -euo pipefail
base=${1:?staging directory}
here=$(cd "$(dirname "$0")" && pwd)
cd "$base/src/lean4export"
git show 15f6055e299ad5b89345e533cc2192f4cc00f659:Export.lean | sed \
 -e '/^structure Context where/{n;a\  owned : Std.HashMap Name ConstantInfo := {}\n\ndef Context.findOwned? (ctx : Context) (n : Name) : Option ConstantInfo := ctx.owned[n]? <|> ctx.env.find? n
 }' \
 -e 's/(act : M α) : IO α :=/(act : M α) (owned : Std.HashMap Name ConstantInfo := {}) : IO α :=/' \
 -e 's/(r := { env })/(r := { env, owned })/' \
 -e 's/(← read).env.find?/(← read).findOwned?/g' > OwnedExport.lean
cp "$here/OwnedRoots.lean" .
if ! grep -q 'name = "ownedExport"' lakefile.toml; then cat >> lakefile.toml <<'TOML'

[[lean_lib]]
name = "OwnedExport"
[[lean_exe]]
name = "ownedExport"
root = "OwnedRoots"
TOML
fi
export PATH="/var/lib/cephfs-slurm/training/claude/n01-lean-4.33.0/lean-4.33.0-linux/bin:$PATH" LEAN_NUM_THREADS=2
lake build ownedExport
cp .lake/build/bin/ownedExport "$base/bin/"
