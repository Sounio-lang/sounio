#!/usr/bin/env bash
set -euo pipefail
base=${1:?staging directory}
cd "$base/src/lean4lean"
export PATH="/var/lib/cephfs-slurm/training/claude/n01-lean-4.33.0/lean-4.33.0-linux/bin:$PATH" LEAN_NUM_THREADS=2
gcc -O2 -fPIC -c "$base/support/literal-ops.c" -o "$base/support/literal-ops.o"
# Restore the original instrument sources after the paired variant was saved.
git show HEAD:Lean4Lean/TypeChecker.lean > Lean4Lean/TypeChecker.lean
git show HEAD:Lean4Lean/Replay.lean > Lean4Lean/Replay.lean
git show HEAD:Lean4Lean/Expr.lean > Lean4Lean/Expr.lean
sed -i '/^namespace Expr$/a\@[extern "p1_mark_nat"] opaque markNatOp : Expr → Expr\n@[extern "p1_mark_string"] opaque markStringOp : Expr → Expr' Lean4Lean/Expr.lean
sed -i -e 's/^def natLitToConstructor :/def natLitToConstructorCore :/' \
       -e '/^def strLitToConstructor (s/i\def natLitToConstructor (n : Nat) := markNatOp (natLitToConstructorCore n)\n' \
       -e 's/^def strLitToConstructor (s/def strLitToConstructorCore (s/' \
       -e '/^end Expr$/i\def strLitToConstructor (s : String) := markStringOp (strLitToConstructorCore s)\n' Lean4Lean/Expr.lean
sed -i -e 's/^def reduceNat (e/def reduceNatCore (e/' \
       -e '/^@\[inherit_doc whnf\]/i\def reduceNat (e : Expr) : RecM (Option Expr) := do\n  return (← reduceNatCore e).map Expr.markNatOp\n' Lean4Lean/TypeChecker.lean
sed -i '/^def addDecl (d : Declaration)/i\@[extern "p1_take_flags"] opaque takeFlags (env : @& Environment) (decl : @& Declaration) : UInt8\n' Lean4Lean/Replay.lean
sed -i '/let t2 ← IO.monoMsNow/a\    IO.println s!"P1OPS\\t{takeFlags env d}\\t{d.getTopLevelNames}"' Lean4Lean/Replay.lean
git show HEAD:lakefile.toml > lakefile.toml
sed -i '/^supportInterpreter = true/a moreLinkArgs = ["'"$base"'/support/literal-ops.o"]' lakefile.toml
gcc -DP1_INTERP -shared -fPIC "$base/support/literal-ops.c" -o "$base/support/literal-interp.so"
export LD_PRELOAD="$base/support/literal-interp.so"
lake build lean4lean
cp .lake/build/bin/lean4lean "$base/bin/k3-ops"
