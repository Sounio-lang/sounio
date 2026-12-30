import RuntimeStudy

namespace StudyRoute
open RuntimeStudy SignedRecord

-- A local arm stores the family bytes and its exact expected V4 body.
-- Matching compares all fields, including the local instruction sequence.
structure Arm where
  family : List Nat
  ceiling : Nat
  arity : Nat
  result : Nat
  steps : Nat
  program : List Nat
  deriving DecidableEq

def body (a : Arm) : List Nat :=
  [a.ceiling,a.arity,a.result,a.steps,a.family.length] ++ a.family ++ a.program

theorem body_injective (a b : Arm) (h : body a = body b) : a = b := by
  cases a with
  | mk f c n r s p =>
    cases b with
    | mk g d m t u q =>
      simp [body] at h
      have name := congrArg (List.take f.length) h.2.2.2.2.2
      have eq : f = g := by
        rw [List.take_left, h.2.2.2.2.1, List.take_left] at name
        exact name
      subst g
      simp at h
      grind

def route (arms : List Arm) (incoming : Arm) (id : Nat)
    (compute : Arm → Option Int) (s m : Nat) : Option (List Nat × Nat × Int) :=
  match arms with
  | [] => none
  | a :: rest =>
    if body a = body incoming then
      (discover id (body a) (body incoming) (compute a) s m).map (a.family, ·)
    else route rest incoming id compute s m

theorem selection (arms : List Arm) (incoming : Arm) (id : Nat)
    (compute : Arm → Option Int) (s m : Nat) :
    route arms incoming id compute s m =
    if incoming ∈ arms then
      (discover id (body incoming) (body incoming) (compute incoming) s m).map (incoming.family, ·)
    else none := by
  induction arms with
  | nil => simp [route]
  | cons a rest ih =>
    by_cases eq : body a = body incoming
    · obtain rfl := body_injective a incoming eq
      simp [route]
    · have ne : incoming ≠ a := fun h => eq (congrArg body h.symm)
      simp [route,eq,ne,ih]

theorem order_independent (a b : List Arm) (perm : a.Perm b)
    (incoming : Arm) (id : Nat) (compute : Arm → Option Int) (s m : Nat) :
    route a incoming id compute s m = route b incoming id compute s m := by
  simp only [selection, perm.mem_iff]

theorem exact_handler (arms : List Arm) (incoming : Arm) (id : Nat)
    (compute : Arm → Option Int) (s m : Nat) (family : List Nat) (released : Nat) (y : Int) :
    route arms incoming id compute s m = some (family,released,y) ↔
    incoming ∈ arms ∧ incoming.family = family ∧ id = released ∧
    (0 < (id : Int) ∧ (id : Int) ≤ maxWord) ∧ compute incoming = some y ∧
    encode y = (s,m) ∧ y.natAbs ≤ maxWord := by
  rw [selection]
  have pair : ∀ o : Option (Nat × Int), o.map (incoming.family, ·) = some (family,released,y) ↔
      incoming.family = family ∧ o = some (released,y) := by
    intro o
    cases o <;> simp
  split
  · rename_i h
    rw [pair, exact_discovery]
    simp [h]
  · rename_i h
    simp [h]

#print axioms body_injective
#print axioms selection
#print axioms order_independent
#print axioms exact_handler
end StudyRoute

-- Build a single reader with every declared model in scope. Include the
-- selected handler number in the output to distinguish equal scalar results.
def StudyRoute.reader (dir : String) : IO Unit := do
  let rows := (← IO.FS.readFile "tests/compiler/finite_evidence.txt").trimAscii.toString.splitOn "\n"
  let names := (← IO.FS.readFile "tests/compiler/evidence_families.txt").trimAscii.toString.splitOn "\n"
  let mut defs := "fn reject(code:i64) -> i64 { 0-code }\n"
  let mut cases := ""
  let mut expected := ""
  for row in rows do
    let [k,_,_,_,_,_,r] := row.splitOn " " | throw (IO.userError row)
    let some id := k.toNat? | throw (IO.userError k)
    let some entry := names[id-1]? | throw (IO.userError k)
    let [index,name] := entry.splitOn " " | throw (IO.userError entry)
    unless index == k && OperationalPayload.validRowAt 10000 row do throw (IO.userError row)
    let get := if [68,75,82,87,89,93].contains id then "if payload_bool(p) { 1 } else { 0 }" else "payload_i64(p)"
    defs := defs ++ s!"fn h{k}(id:i64,w:FiniteEvidence<{name},RuntimeStudy>) -> i64 with IO, Epistemic " ++
      "{ let p = freeze_payload(w) if study_id(p) != id { return 99 } " ++
      s!"print_int({k}) print(\" \") print_int(id) print(\" \") " ++ get ++ " }\n"
    cases := cases ++ s!", {name}: h{k}"
    expected := expected ++ s!"{k} 9223372036854775807 {r}\n"
  let main := "fn main() -> i64 with IO, Epistemic { print_int(route_study(\"incoming.evd\", reject" ++
    cases ++ ")) print(\"\\n\") 0 }\n"
  IO.FS.writeFile (dir ++ "/all_routes.sio") (defs ++ main)
  IO.FS.writeFile (dir ++ "/routes.expected") expected
