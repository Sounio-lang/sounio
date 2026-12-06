import Lean
open Lean

def decode (j : Json) : IO Name := do
  let mut n := Name.anonymous
  for c in ← IO.ofExcept j.getArr? do
    if let .str s := c then n := .str n s
    else n := .num n (← IO.ofExcept c.getNat?)
  return n

def main (args : List String) : IO UInt32 := do
  let [moduleFile, inventory] := args | throw <| IO.userError "expected module list and inventory"
  initSearchPath (← findSysroot)
  let mut owners : NameMap String := {}
  for line in ← IO.FS.lines inventory do
    let j ← IO.ofExcept (Json.parse line)
    owners := owners.insert (← decode (← IO.ofExcept (j.getObjVal? "parts")))
      (← IO.ofExcept (j.getObjValAs? String "module"))
  let mut seen := NameSet.empty
  let mut missing := 0
  for m in ← IO.FS.lines moduleFile do
    if m.isEmpty then continue
    let file ← findOLean m.toName
    let mut files := #[file]
    for level in [OLeanLevel.server, OLeanLevel.private] do
      let part := level.adjustFileName file
      if ← part.pathExists then files := files.push part
    let parts ← readModuleDataParts files
    let some (md, _) := parts.back? | throw <| IO.userError s!"missing module data {m}"
    if md.constNames.size != md.constants.size then throw <| IO.userError s!"unaligned declarations {m}"
    IO.println s!"MODULE\t{m}\t{md.constants.size}"
    for n in md.constNames, ci in md.constants do
      if n != ci.name then throw <| IO.userError s!"name mismatch {m} {n} {ci.name}"
      if owners.find? n != some m then
        IO.println s!"MISSING_OWNER\t{m}\t{n}\t{owners.find? n}"
        missing := missing + 1
      seen := seen.insert n
  let extra := owners.toList.filter (fun (n, _) => !seen.contains n)
  for (n, m) in extra do IO.println s!"INVENTORY_ONLY\t{m}\t{n}"
  IO.println s!"TOTAL\tunique={seen.size}\tinventory={owners.size}\tmissingOwners={missing}\textra={extra.length}"
  return if missing == 0 && extra.isEmpty then 0 else 1
