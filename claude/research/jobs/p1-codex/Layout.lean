import Lean
open Lean

structure ModInfo where
  deps : Array Name
  names : Array Name
  deriving Inhabited

def moduleClosure (ms : NameMap ModInfo) (root : Name) : NameSet := Id.run do
  let mut seen := NameSet.empty
  let mut todo := #[root]
  repeat
    let some n := todo.back? | break
    todo := todo.pop
    if seen.contains n then continue
    let some info := ms.find? n | continue
    seen := seen.insert n
    todo := todo ++ info.deps
  return seen

def main (args : List String) : IO Unit := do
  let [moduleFile, output] := args | throw <| IO.userError "expected module list and destination"
  initSearchPath (← findSysroot)
  let mut ms : NameMap ModInfo := {}
  let mut first : NameMap Name := {}
  let mut nonTheorems := NameSet.empty
  let mut conflicts := NameSet.empty
  for m in ← IO.FS.lines moduleFile do
    let mod := m.toName
    let file ← findOLean mod
    let mut files := #[file]
    for level in [OLeanLevel.server, OLeanLevel.private] do
      let part := level.adjustFileName file
      if ← part.pathExists then files := files.push part
    let ps ← readModuleDataParts files
    let some (md, _) := ps.back? | throw <| IO.userError s!"missing module data {mod}"
    ms := ms.insert mod ⟨md.imports.map (·.module), md.constNames⟩
    for n in md.constNames, ci in md.constants do
      unless ci matches .thmInfo _ do nonTheorems := nonTheorems.insert n
      if let some earlier := first.find? n then
        if earlier != mod then
          conflicts := conflicts.insert n
          IO.println s!"COLLISION\t{n}\t{earlier}\t{mod}"
      else first := first.insert n mod
  let mut groups : Array (NameMap Name × NameSet × Array Name) := #[]
  for (mod, _) in ms do
    let mut occupied : NameMap Name := {}
    let rawNames := NameSet.ofList ((ms.find? mod).get!.names.toList.filter conflicts.contains)
    for dep in moduleClosure ms mod do
      for n in (ms.find? dep).get!.names do
        if conflicts.contains n && nonTheorems.contains n then
          if let some old := occupied.find? n then
            if old != dep then throw <| IO.userError s!"conflict within imports of {mod}: {n} from {old} and {dep}"
          occupied := occupied.insert n dep
    let fits (existing : NameMap Name) := occupied.toList.all fun (n, owner) =>
      (existing.find? n).all (· == owner)
    if let some i := groups.findIdx? (fun g => fits g.1 && rawNames.toList.all (!g.2.1.contains ·)) then
      let (existing, owned, roots) := groups[i]!
      let merged := occupied.foldl (fun acc k v => acc.insert k v) existing
      groups := groups.set! i (merged, owned.union rawNames, roots.push mod)
    else groups := groups.push (occupied, rawNames, #[mod])
  for i in [:groups.size] do
    let roots := groups[i]!.2.2
    IO.FS.writeFile (System.FilePath.mk output / s!"group-{i+1}.txt")
      (String.intercalate "\n" (roots.toList.map Name.toString) ++ "\n")
    IO.println s!"GROUP\t{i+1}\t{roots.size}"
