import Export.Parse
import Lean
open Lean

def exprs (c : ConstantInfo) : Array Expr := Id.run do
  let mut es := #[c.type]
  if let some v := c.value? (allowOpaque := true) then es := es.push v
  if let .recInfo r := c then for rule in r.rules do es := es.push rule.rhs
  return es

def kind : ConstantInfo → String
  | .axiomInfo _ => "axiom"
  | .defnInfo _ => "def"
  | .thmInfo _ => "thm"
  | .opaqueInfo _ => "opaque"
  | .quotInfo _ => "quot"
  | .recInfo _ => "rec"
  | .ctorInfo _ => "ctor"
  | .inductInfo _ => "inductive"

def readName (j : Json) : IO Name := do
  let arr ← IO.ofExcept j.getArr?
  let mut n := Name.anonymous
  for x in arr do
    if let .str s := x then n := .str n s
    else n := .num n (← IO.ofExcept x.getNat?)
  return n

def closure (e : Export.ExportedEnv) (target : Name) : IO NameSet := do
  let mut seen := NameSet.empty
  let mut pending := #[target]
  let mut axioms := NameSet.empty
  repeat
    let some n := pending.back? | break
    pending := pending.pop
    if seen.contains n then continue
    seen := seen.insert n
    let some ci := e.constMap[n]? | throw <| IO.userError s!"unresolved dependency {n} of {target}"
    if let .axiomInfo _ := ci then axioms := axioms.insert n
    -- Match CollectAxioms' inductive and quotient treatment.
    if let .quotInfo _ := ci then continue
    if let .inductInfo i := ci then pending := pending ++ i.ctors.toArray
    for term in #[ci.type] ++ (ci.value? (allowOpaque := true)).toArray do
      pending := pending ++ term.getUsedConstants
  return axioms

def main (args : List String) : IO Unit := do
  let [file, inventory, rows, axs] := args | throw <| IO.userError "expected export inventory rows axioms"
  let mut own : NameMap String := {}
  for line in ← IO.FS.lines inventory do
    let j ← IO.ofExcept (Json.parse line)
    let n ← readName (← IO.ofExcept (j.getObjVal? "parts"))
    own := own.insert n (← IO.ofExcept (j.getObjValAs? String "module"))
  let e ← Export.parseStream <| .ofHandle (← IO.FS.Handle.mk file .read)
  let h ← IO.FS.Handle.mk rows .write
  h.putStrLn "module\tkind\tname\tnatLiteral\tstringLiteral\tmutual\tnested\tunsafe\tpartial"
  for n in e.constOrder do
    let c := e.constMap[n]!
    let es := exprs c
    let nat := es.any (fun x => (x.find? (fun x => x matches .lit (.natVal _))).isSome)
    let str := es.any (fun x => (x.find? (fun x => x matches .lit (.strVal _))).isSome)
    let (mutualBlock, nested) := match c with
      | .inductInfo i => (decide (i.all.length > 1), i.numNested)
      | _ => (false, 0)
    h.putStrLn s!"{(own.find? n).getD "(dependency)"}\t{kind c}\t{n}\t{nat}\t{str}\t{mutualBlock}\t{nested}\t{c.isUnsafe}\t{c.isPartial}"
  let ax ← IO.FS.Handle.mk axs .write
  for name in [`SporosX1.stage1_oracle_exists_target, `SporosX1.stage1_final_target,
      `SporosX1.stage1_final_exit2_target, `Sporos.Labels.labels_sound, `Sporos.Labels.measured_sound] do
    if e.constMap.contains name then
      ax.putStrLn s!"{name}\t{(← closure e name).toList}"
  IO.println s!"parsed {e.constOrder.size} records, {e.constMap.size} unique, inventory {own.size}"
  for (n, m) in own do
    if !e.constMap.contains n then IO.println s!"inventory-only\t{m}\t{n}"
