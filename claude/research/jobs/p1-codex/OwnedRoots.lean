import OwnedExport
open Lean

def components : Name → List Json
  | .anonymous => []
  | .str p s => components p ++ [toJson s]
  | .num p i => components p ++ [toJson i]

def main (args : List String) : IO Unit := do
  let [mode, inventory, moduleFile] := args | throw <| IO.userError "expected mode, inventory and module list"
  initSearchPath (← findSysroot)
  let modules := (← IO.FS.lines moduleFile).map String.toName
  let env ← importModules (modules.map fun n => {module := n}) {}
  let side ← IO.FS.Handle.mk inventory .write
  let mut owned : Std.HashMap Name ConstantInfo := {}
  let mut roots := #[]
  for m in modules do
    let file ← findOLean m
    let mut paths := #[file]
    for l in [OLeanLevel.server, OLeanLevel.private] do
      let p := l.adjustFileName file
      if ← p.pathExists then paths := paths.push p
    let ps ← readModuleDataParts paths
    let some (md, _) := ps.back? | throw <| IO.userError s!"missing module data {m}"
    for n in md.constNames, ci in md.constants do
      if owned.contains n then throw <| IO.userError s!"overlapping root {m}/{n}"
      if ci.name != n then throw <| IO.userError s!"misaligned .olean {m}/{n}"
      owned := owned.insert n ci
      side.putStrLn <| (Json.mkObj [("parts", toJson (components n)), ("module", toJson m.toString),
        ("unsafe", toJson ci.isUnsafe), ("partial", toJson ci.isPartial)]).compress
      if mode == "all" || (!ci.isUnsafe && !ci.isPartial) then roots := roots.push n
  M.run env (do
    initState env (if mode == "all" then ["--export-unsafe"] else [])
    dumpMetadata
    for n in roots.qsort Name.lt do
      modify fun st => {st with noMDataExprs := {}}
      dumpConstant n) owned
