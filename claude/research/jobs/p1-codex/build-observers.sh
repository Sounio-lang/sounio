#!/usr/bin/env bash
# Supplemental timing builds. The primary verdicts come from the uninstrumented binaries.
set -euo pipefail
base=${1:?instrument directory}
tc=/var/lib/cephfs-slurm/training/claude/n01-lean-4.33.0/lean-4.33.0-linux
export PATH="$tc/bin:$PATH" LEAN_NUM_THREADS=2
cd "$base/src/arena/checkers/official-v4.33.0"
git -C "$base/src/arena" show 4f92109362d047acc868109cd1f2b4df491e7971:checkers/official-v4.33.0/lakefile.toml > lakefile.toml
sed -e 's/^namespace Lean.Environment$/namespace Lean.Environment.P1/' \
    -e '/^def addDecl (d : Declaration).*:= do$/a\  let started ← IO.monoNanosNow' \
    -e '/^  | .ok env => modify fun s => { s with env := env }/c\  | .ok env => do\n    let elapsed := (← IO.monoNanosNow) - started\n    IO.println s!"P1TIME\\t{elapsed}\\t{d.getTopLevelNames}"\n    modify fun s => { s with env := env }' \
    "$tc/src/lean/Lean/Replay.lean" > TimedReplay.lean
{ echo 'import TimedReplay'; sed 's/env.replay constMap/Lean.Environment.P1.replay constMap env/' Main.lean; } > Timed.lean
cat >> lakefile.toml <<'TOML'

[[lean_lib]]
name = "TimedReplay"
[[lean_exe]]
name = "timed-k1"
root = "Timed"
TOML
lake build timed-k1
cp .lake/build/bin/timed-k1 "$base/bin/"

cd "$base/src/lean4lean"
for source in Lean4Lean/{Replay,TypeChecker,Expr}.lean lakefile.toml; do
  git show "f38a4509971938efcad3474120b64c9b54dcde88:$source" > "$source"
done
# The stock checker's >1s reporting threshold masks small declarations. Record every addDecl around the same kernel call.
sed -i '/let t1 ← IO.monoMsNow/a\  let started ← IO.monoNanosNow' Lean4Lean/Replay.lean
sed -i '/let t2 ← IO.monoMsNow/i\    let elapsed := (← IO.monoNanosNow) - started\n    IO.println s!"P1TIME\\t{elapsed}\\t{d.getTopLevelNames}"' Lean4Lean/Replay.lean
lake build lean4lean
cp .lake/build/bin/lean4lean "$base/bin/timed-k3"
# A paired control uses stock reduction and the same per-declaration trace.
# Trace the current declaration before checking, including one interrupted by timeout.
sed -i '/let started ← IO.monoNanosNow/i\  IO.println s!"P1START\\t{d.getTopLevelNames}"\n  (← IO.getStdout).flush' Lean4Lean/Replay.lean
lake build lean4lean
cp .lake/build/bin/lean4lean "$base/bin/lean4lean-seed-control"
# Disable the arithmetic fast path only. Preserve literal ingestion, constructors and proof rules.
sed -i '/^def reduceNat (e : Expr).*:= do$/,/^  return none$/c\def reduceNat (_e : Expr) : RecM (Option Expr) := pure none' Lean4Lean/TypeChecker.lean
lake build lean4lean
cp .lake/build/bin/lean4lean "$base/bin/lean4lean-noNat"
