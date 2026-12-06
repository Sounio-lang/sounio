import Lean
import Export.Parse
import Lean4Lean.Replay

open Lean

/-- Query the checked environment using Lean's ordinary axiom collector. -/
def main (args : List String) : IO Unit := do
  let [arm, file] := args | throw <| IO.userError "expected k1 or k3 and a target export"
  let sol ← Export.parseStream <| .ofHandle (← IO.FS.Handle.mk file .read)
  let constants := sol.constMap.erase `Quot.mk |>.erase `Quot.lift |>.erase `Quot.ind
  let env ← match arm with
    | "k1" => (← mkEmptyEnvironment).replay constants
    | "k3" => do
      let empty ← mkEmptyEnvironment
      let (_, checked) ← Lean4Lean.Replay.replay { newConstants := constants, checkQuot := false }
        empty.toKernelEnv none
      pure (Environment.ofKernelEnv checked)
    | _ => throw <| IO.userError s!"unknown kernel {arm}"
  for name in [`SporosX1.stage1_oracle_exists_target, `SporosX1.stage1_final_target,
      `SporosX1.stage1_final_exit2_target, `Sporos.Labels.labels_sound, `Sporos.Labels.measured_sound] do
    if constants.contains name then
      unless (env.toKernelEnv.find? name).isSome do throw <| IO.userError s!"checked environment is missing {name}"
      let ax ← (collectAxioms (m := CoreM) name).toIO' { fileName := file, fileMap := default } { env }
      IO.println s!"P1AX\t{arm}\t{name}\t{ax.qsort Name.lt}"
