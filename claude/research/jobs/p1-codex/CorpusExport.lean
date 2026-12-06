import Export
open Lean

/-- Name components preserve the distinction between numeric and string suffixes. -/
def parts : Name → List Json
  | .anonymous => []
  | .str p s => parts p ++ [toJson s]
  | .num p i => parts p ++ [toJson i]

def main (args : List String) : IO Unit := do
  let mode :: inventory :: moduleList :: targets := args
    | throw <| IO.userError "expected mode, inventory file, module list and optional constants"
  let modules := ((← IO.FS.lines moduleList).filter (!·.isEmpty)).map String.toName
  if modules.isEmpty then throw <| IO.userError "empty module list"
  initSearchPath (← findSysroot)
  let env ← importModules (modules.map fun n => {module := n}) {}
  let own := NameSet.ofList modules.toList
  let h ← IO.FS.Handle.mk inventory .write
  let mut roots := #[]
  for (name, ci) in env.constants do
    if let some i := env.getModuleIdxFor? name then
      let modName := env.header.moduleNames[i.toNat]!
      if own.contains modName then
        h.putStrLn <| (Json.mkObj [("parts", toJson (parts name)), ("module", toJson modName.toString),
          ("unsafe", toJson ci.isUnsafe), ("partial", toJson ci.isPartial)]).compress
        if mode == "all" || (!ci.isUnsafe && !ci.isPartial) then roots := roots.push name
  if !targets.isEmpty then
    roots := targets.toArray.map String.toName
    for n in roots do
      if !env.contains n then throw <| IO.userError s!"missing target {n}"
  M.run env do
    initState env (if mode == "all" then ["--export-unsafe"] else [])
    dumpMetadata
    for n in roots.qsort Name.lt do
      modify fun s => {s with noMDataExprs := {}}
      dumpConstant n
