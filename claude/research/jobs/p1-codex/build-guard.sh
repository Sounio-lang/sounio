#!/usr/bin/env bash
set -euo pipefail
base=${1:?staging directory}
cd "$base/src/lean4lean"
export PATH="/var/lib/cephfs-slurm/training/claude/n01-lean-4.33.0/lean-4.33.0-linux/bin:$PATH" LEAN_NUM_THREADS=2
for p in Lean4Lean/{Replay,Expr,TypeChecker}.lean lakefile.toml; do git show HEAD:"$p" > "$p"; done
gcc -O2 -fPIC -c "$base/support/seed-guard.c" -o "$base/support/seed-guard.o"
gcc -O2 -DP1_INTERP -fPIC -shared "$base/support/seed-guard.c" -o "$base/support/seed-interp.so"
export LD_PRELOAD="$base/support/seed-interp.so"
sed -i '/^def reduceNat (e : Expr)/i\@[extern "p1_skip_nat"] def skipGuardedNat (_e : @& Expr) : Bool := false\n' Lean4Lean/TypeChecker.lean
sed -i '/^def reduceNat (e : Expr)/a\  if skipGuardedNat e then return none' Lean4Lean/TypeChecker.lean
sed -i '/^def addDecl (d : Declaration)/i\@[extern "p1_enter_decl"] opaque enterGuard (selected off : UInt8) (env : Environment) : Environment\n@[extern "p1_leave_decl"] opaque leaveGuard (env : Environment) : Environment\n' Lean4Lean/Replay.lean
sed -i '/let t1 ← IO.monoMsNow/i\  let target := (← IO.getEnv "P1_SEED_TARGET").getD ""\n  let selected := d.getTopLevelNames.any (·.toString == target)\n  let off := (← IO.getEnv "P1_DISABLE_NAT") == some "1"\n  if selected then\n    IO.println s!"P1START\\t{d.name}\\tdisabled={off}\\tlimit=1800"\n    (← IO.getStdout).flush\n  let env := enterGuard (if selected then 1 else 0) (if off then 1 else 0) (← get).env' Lean4Lean/Replay.lean
sed -i -e 's/match Lean4Lean.addDecl (← get).env d true/match Lean4Lean.addDecl env d true/' -e '/let t2 ← IO.monoMsNow/a\    let env := leaveGuard env\n    if selected then IO.println s!"P1END\\t{d.name}\\tms={t2-t1}"' Lean4Lean/Replay.lean
sed -i '/^supportInterpreter = true/a moreLinkArgs = ["'"$base"'/support/seed-guard.o"]' lakefile.toml
lake build lean4lean
cp .lake/build/bin/lean4lean "$base/bin/k3-seed-guard"
