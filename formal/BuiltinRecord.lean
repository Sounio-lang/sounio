import OperationalPayload

namespace EvidenceRecord

-- One checked transition in the fixed-width decimal parser.
def push (v d : Nat) : Option Nat :=
  if d < 10 ∧ v ≤ (9223372036854775807 - d) / 10 then some (10*v+d) else none

theorem push_exact (v d x : Nat) :
    push v d = some x ↔ d < 10 ∧ 10*v+d ≤ 9223372036854775807 ∧ x = 10*v+d := by
  unfold push
  split <;> simp <;> omega

#print axioms push_exact

def decimal (n : Nat) : String :=
  let s := toString n
  String.ofList (List.replicate (19 - s.length) '0') ++ s

def wire (xs : List Nat) : String := String.join (xs.map decimal)

end EvidenceRecord

namespace SignedRecord

open EvidenceRecord

def maxWord : Nat := 9223372036854775807

def encode (x : Int) : Nat × Nat :=
  (if x < 0 then 1 else 0, x.natAbs)

def decode (s m : Nat) : Option Int :=
  if s ≤ 1 ∧ s ≤ m ∧ m ≤ maxWord then
    some (if s = 1 then -(m : Int) else (m : Int))
  else none

theorem exact (s m : Nat) (x : Int) :
    decode s m = some x ↔ encode x = (s,m) ∧ x.natAbs ≤ maxWord := by
  simp only [decode, encode, Prod.mk.injEq]
  repeat' split
  all_goals simp <;> omega

theorem roundTrip (x : Int) (h : x.natAbs ≤ maxWord) :
    decode (encode x).1 (encode x).2 = some x :=
  (exact _ _ _).mpr ⟨rfl,h⟩

theorem negativeZero : decode 1 0 = none := by decide

#print axioms SignedRecord.exact
#print axioms SignedRecord.roundTrip
#print axioms SignedRecord.negativeZero
end SignedRecord

namespace BuiltinRecord
open SignedRecord OperationalPayload

-- The consumer computes the header locally, including the program and,
-- for V5, the calibrated graph. The file cannot supply executable code.
def header (calibrated : Bool) (study : Nat) (body : List Nat) : List Nat :=
  83697879 :: (if calibrated then 5 else 4) :: study :: body

def accept (expected actual : List Nat) (computed : Option Int) (s m : Nat) : Option Int :=
  if actual = expected then
    match computed with
    | some y => if decode s m = some y then some y else none
    | none => none
  else none

theorem exactClaim (h h' : List Nat) (result : Option Int) (s m : Nat) (y : Int) :
    accept h h' result s m = some y ↔
    h' = h ∧ result = some y ∧ encode y = (s,m) ∧ y.natAbs ≤ maxWord := by
  cases result <;> simp [accept, SignedRecord.exact] <;> grind

theorem delivered (h : List Nat) (y : Int) (bound : y.natAbs ≤ maxWord) :
    accept h h (some y) (encode y).1 (encode y).2 = some y :=
  (exactClaim ..).mpr ⟨rfl,rfl,rfl,bound⟩

theorem sameContract (c d : Bool) (i j : Nat) (a b : List Nat)
    (result : Option Int) (s m : Nat) (y : Int)
    (ok : accept (header c i a) (header d j b) result s m = some y) :
    c = d ∧ i = j ∧ a = b := by
  have h := ((exactClaim ..).mp ok).1
  cases c <;> cases d <;> simp [header] at h ⊢ <;> grind

theorem legacyRejected (c : Bool) (i v : Nat) (a b : List Nat)
    (result : Option Int) (s m : Nat) (legacy : v ≤ 3) :
    accept (header c i a) (83697879 :: v :: b) result s m = none := by
  cases c <;> simp [accept, header] <;> grind

#print axioms exactClaim
#print axioms delivered
#print axioms sameContract
#print axioms legacyRejected
end BuiltinRecord

namespace BuiltinRecord
open OperationalPayload

def extraRows : List String := ["60 UnitResponse 1 7 1 0 -6", "67 CausalContrast 9223372036854775807 0 0 0 -9223372036854775807",
    "70 AverageEffect 9 3 5 1 -5", "86 EulerStep 1 2 7 0 -4", "67 CausalContrast 3 3 0 0 0"]

-- Generate separate Sounio programs. Keep one study throughout, so a record
-- swap between two equivalent relations tests family identity alone.
def generate (dir : String) (study : Option Nat := none) : IO Unit := do
  let indexType := if study.isSome then "RuntimeStudy" else "S42"
  let idArg := toString (study.getD 42)
  let replayOp := if study.isSome then "replay_study" else "replay_evidence"
  let readRows := fun (name : String) => do
    let text ← IO.FS.readFile ("tests/compiler/" ++ name ++ ".txt")
    pure (text.trimAscii.toString.splitOn "\n")
  let families ← readRows "evidence_families"
  let rows ← readRows "finite_evidence"
  let mut defs := ""
  let mut writer := "fn main() -> i64 with IO, Epistemic, Panic {\n"
  let mut pinned := "fn main() -> i64 with IO, Epistemic {\n"
  let mut mismatch := pinned
  let mut openCases := pinned
  let mut receivers := "fn abstain(id:i64,family:i64,reason:i64) -> i64 { 0-999 }\n"
  let mut arms := ""
  let mut sampleWriter := pinned
  let mut sampleReader := pinned
  let mut keyedReader := pinned
  let mut consumeReader := pinned
  let mut staleReader := pinned
  let mut reader := "fn main() -> i64 with IO, Epistemic {\n"
  let mut expected := ""
  let mut ids := []
  let mut n := 0
  for row in rows ++ extraRows do
    let [k,_,a,b,c,d,r] := row.splitOn " " | throw (IO.userError row)
    let some id := k.toNat? | throw (IO.userError row)
    let some entry := families[id-1]? | throw (IO.userError row)
    let [index,name] := entry.splitOn " " | throw (IO.userError entry)
    let limit := if n < rows.length then 10000 else 9223372036854775807
    unless index == k && validRowAt limit row do throw (IO.userError row)
    let args := String.intercalate "," ([a,b,c,d].take (modelArity id))
    let path := if n < rows.length then k else "extra" ++ toString n
    let bound := if n < rows.length then "" else ",ceiling: " ++ toString limit
    let call := s!"{idArg},\"{name}\",\"{path}.evd\""
    if !ids.contains id then
      ids := id :: ids
      let get := if [68,75,82,87,89,93].contains id then "if payload_bool(p) { 1 } else { 0 }" else "payload_i64(p)"
      defs := defs ++ s!"fn ok{k}(w:FiniteEvidence<{name},{indexType}>) -> i64 with Epistemic " ++
        "{ let p = freeze_payload(w) " ++ get ++ " }\n" ++
        s!"fn bad{k}(e:EvidenceFailure<{name},{indexType}>) -> i64 with Epistemic " ++ "{ 0-failure_code(e) }\n"
      if study.isSome then
        receivers := receivers ++ s!"fn take{k}(t:EvidenceAttempt<{name},RuntimeStudy>) -> i64 with Epistemic " ++
          "{ resolve_evidence(t," ++ s!"ok{k},bad{k}" ++ ") }\n"
        arms := arms ++ s!",\"{name}\",take{k}"
    if study.isSome then
      openCases := openCases ++ s!"    let t{n} = try_open_study({idArg},\"{name}\",{args}{bound})\n    print_int(route(t{n})) print(\"\\n\")\n"
      let sample := s!"{idArg},\"{name}\",\"{path}.sample\",17,23,100"
      let emit := fun (callText : String) =>
        s!"    let t{n} = {callText}\n    print_int(resolve_evidence(t{n},ok{k},bad{k})) print(\"\\n\")\n"
      sampleWriter := sampleWriter ++ emit s!"try_record_sample({sample},{args}{bound})"
      sampleReader := sampleReader ++ emit s!"replay_sample_at({sample},110,10,{args}{bound})"
      keyedReader := keyedReader ++ emit s!"consume_acquisition_at({sample},110,10,{args}{bound})"
      consumeReader := consumeReader ++ emit s!"consume_sample_at({sample},110,10,\"{path}.used\",{args}{bound})"
      staleReader := staleReader ++ emit s!"replay_sample_at({sample},111,10,{args}{bound})"
      let changed := if a == "0" then "1" else "0"
      let wrong := String.intercalate "," ([changed,b,c,d].take (modelArity id))
      pinned := pinned ++ s!"    let t{n} = replay_study_inputs({call},{args}{bound})\n    print_int(resolve_evidence(t{n},ok{k},bad{k})) print(\"\\n\")\n"
      mismatch := mismatch ++ s!"    let t{n} = replay_study_inputs({call},{wrong}{bound})\n    print_int(resolve_evidence(t{n},ok{k},bad{k})) print(\"\\n\")\n"
      writer := writer ++ s!"    let w{n} = try_record_study({call},{args}{bound})\n    print_int(resolve_evidence(w{n},ok{k},bad{k})) print(\"\\n\")\n"
    else
      writer := writer ++ s!"    let w{n} = record_evidence({call},{args}{bound})\n    print_int(ok{k}(w{n})) print(\"\\n\")\n"
    reader := reader ++ s!"    let t{n} = {replayOp}({call}{bound})\n    print_int(resolve_evidence(t{n},ok{k},bad{k})) print(\"\\n\")\n"
    expected := expected ++ r ++ "\n"
    n := n+1
  unless rows.length == 49 && ids.length == 49 do throw (IO.userError "missing family")
  IO.FS.writeFile (dir ++ "/builtin_writer.sio") (defs ++ writer ++ "    0\n}\n")
  IO.FS.writeFile (dir ++ "/builtin_reader.sio") (defs ++ reader ++ "    0\n}\n")
  if study.isSome then
    let route := "fn route(t:EvidenceChoice<RuntimeStudy>) -> i64 with Epistemic { dispatch_study(t" ++ arms ++ ",abstain) }\n"
    IO.FS.writeFile (dir ++ "/open_cases.sio") (defs ++ receivers ++ route ++ openCases ++ "    0\n}\n")
    for (name,code) in [("sample_writer",sampleWriter),("sample_reader",sampleReader),("stale_reader",staleReader),("consume_reader",consumeReader),("keyed_reader",keyedReader)] do
      IO.FS.writeFile (dir ++ s!"/{name}.sio") (defs ++ code ++ "    0\n}\n")
    IO.FS.writeFile (dir ++ "/pinned.sio") (defs ++ pinned ++ "    0\n}\n")
    IO.FS.writeFile (dir ++ "/mismatch.sio") (defs ++ mismatch ++ "    0\n}\n")
  IO.FS.writeFile (dir ++ "/builtin.expected") expected
end BuiltinRecord

namespace BuiltinRecord
open EvidenceRecord

-- Register 21 divides slots 0 and 1 after range, padding and divisor checks.
def policy (calibrated : Bool) (limit : Nat) :=
  header calibrated 42 ([limit,2,21,12,18] ++ "FAcquisitionPolicy".toList.map Char.toNat ++
    [11,0,4,2, 9,0,9,2, 11,1,4,2, 9,1,9,2, 11,2,4,2, 9,2,9,2, 11,3,4,2, 9,3,9,2,
     6,2,4,1, 6,3,4,1, 10,1,4,1, 4,0,1,0])

def fixtures (dir : String) : IO Unit := do
  let save := fun (name : String) xs => IO.FS.writeFile (dir ++ "/" ++ name) (wire xs)
  let h := policy false 10000
  let record := h ++ [12,3,0,4]
  save "policy.reference" record
  for i in [:h.length] do
    save s!"policy.changed{i}" (record.set i (record[i]!+1))
  save "policy.premise" (h ++ [12,0,0,4])
  save "policy.domain" (h ++ [10001,3,0,3333])
  save "policy.claim" (h ++ [12,3,0,5])
  save "policy.updated" (h ++ [15,3,0,5])
  save "policy.zero" (h ++ [1,3,0,0])
  save "policy.negativeZero" (h ++ [1,3,1,0])
end BuiltinRecord
