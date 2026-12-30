import BuiltinRecord

namespace RuntimeStudy
open BuiltinRecord SignedRecord

-- The file stores the full ID. The family and the rest of the local
-- contract are supplied by the reader, independently of the file.
def deliver (requested : Int) (localBody actual : List Nat)
    (computed : Option Int) (s m : Nat) : Option Int :=
  if 0 < requested ∧ requested ≤ maxWord then
    accept (header false requested.toNat localBody) actual computed s m
  else none

theorem exact_delivery (requested : Int) (issued : Nat) (expected actual : List Nat)
    (computed : Option Int) (s m : Nat) (y : Int) :
    deliver requested expected (header false issued actual) computed s m = some y ↔
    (0 < requested ∧ requested ≤ maxWord) ∧ (issued : Int) = requested ∧
    actual = expected ∧ computed = some y ∧ encode y = (s,m) ∧ y.natAbs ≤ maxWord := by
  unfold deliver
  split
  · rename_i valid
    have ids : issued = requested.toNat ↔ (issued : Int) = requested := by omega
    simp [valid,exactClaim,header,ids,and_assoc]
  · rename_i invalid
    simp [invalid]

theorem mismatch (requested : Int) (issued : Nat) (expected actual : List Nat)
    (computed : Option Int) (s m : Nat) (different : (issued : Int) ≠ requested) :
    deliver requested expected (header false issued actual) computed s m = none := by
  cases h : deliver requested expected (header false issued actual) computed s m with
  | none => rfl
  | some y => exact (different ((exact_delivery ..).mp h).2.1).elim

theorem valid_roundtrip (id : Int) (body : List Nat) (y : Int)
    (valid : 0 < id ∧ id ≤ maxWord) (bounded : y.natAbs ≤ maxWord) :
    deliver id body (header false id.toNat body) (some y) (encode y).1 (encode y).2 = some y :=
  (exact_delivery ..).mpr ⟨valid,by omega,rfl,rfl,rfl,bounded⟩

-- The type index used for an existential is disjoint from every
-- static study, even when the concrete runtime ID is itself small.
theorem tags_disjoint (family study other : Nat) (small : family < 256)
    (positive : study > 0) : family ≠ study * 256 + other := by omega

-- The runtime packet stores the ID and scalar. The static type keeps
-- the family and metric. Promotion decodes the static tag only once.
def promote (wire : Nat) (value : Int) : Nat × (Nat × Int) :=
  (wire % 256, wire / 256, value)

theorem promote_exact (k : EvidenceTransport.Key) (ok : EvidenceTransport.Legal k) (v : Int) :
    promote (EvidenceTransport.encode k) v = (k.family,k.study,v) := by
  have h := EvidenceTransport.roundtrip k ok
  exact Prod.ext (congrArg EvidenceTransport.Key.family h)
    (Prod.ext (congrArg EvidenceTransport.Key.study h) rfl)

theorem same_id (a b : EvidenceTransport.Key)
    (ha : EvidenceTransport.Legal a) (hb : EvidenceTransport.Legal b) (x y : Int) :
    (promote (EvidenceTransport.encode a) x).2.1 =
      (promote (EvidenceTransport.encode b) y).2.1 ↔ a.study = b.study := by
  rw [promote_exact a ha, promote_exact b hb]

#print axioms promote_exact
#print axioms same_id
-- Only a successful replay releases the study and its computed value.
def discover (issued : Nat) (expected actual : List Nat) (computed : Option Int)
    (s m : Nat) : Option (Nat × Int) :=
  (deliver issued expected (header false issued actual) computed s m).map (issued, ·)

theorem exact_discovery (issued id : Nat) (expected actual : List Nat)
    (computed : Option Int) (s m : Nat) (y : Int) :
    discover issued expected actual computed s m = some (id,y) ↔
    issued = id ∧ (0 < (issued : Int) ∧ (issued : Int) ≤ maxWord) ∧
    actual = expected ∧ computed = some y ∧ encode y = (s,m) ∧ y.natAbs ≤ maxWord := by
  have pair : ∀ o : Option Int, o.map (issued, ·) = some (id,y) ↔
      issued = id ∧ o = some y := by
    intro o
    cases o <;> simp
  rw [discover, pair, exact_delivery]
  simp

def released (result : Option (Nat × Int)) : Nat :=
  (result.map Prod.fst).getD 0

theorem released_exact (issued : Nat) (expected actual : List Nat) (computed : Option Int)
    (s m : Nat) :
    released (discover issued expected actual computed s m) ≠ 0 ↔
    ∃ y, deliver issued expected (header false issued actual) computed s m = some y := by
  unfold discover
  cases h : deliver issued expected (header false issued actual) computed s m with
  | none => simp [released]
  | some y =>
    have valid := ((exact_delivery ..).mp h).1.1
    simp [released, show issued ≠ 0 by omega]

#print axioms exact_discovery
#print axioms released_exact

#print axioms exact_delivery
#print axioms mismatch
#print axioms valid_roundtrip
#print axioms tags_disjoint

def fixtures (dir : String) : IO Unit := do
  generate dir (some maxWord)
  let base := policy false 10000 ++ [12,3,0,4]
  IO.FS.writeFile (dir ++ "/maximum.reference") (EvidenceRecord.wire (base.set 2 maxWord))

-- Some IDs agree in the low 32 or 56 bits. A packed or truncated
-- implementation must disagree with at least one off-diagonal test.
def matrix (dir : String) : IO Unit := do
  let ids : List Nat := [1, 42, 4294967338, 72057594037927978, maxWord-1, maxWord]
  let base := policy false 10000
  let mut calls := ""
  let mut expected := ""
  for issued in ids do
    let path := s!"id{issued}.evd"
    IO.FS.writeFile (dir ++ "/" ++ path)
      (EvidenceRecord.wire (base.set 2 issued ++ [12,3,0,4]))
    for requested in ids do
      let result := deliver requested (base.drop 3) (base.set 2 issued) (some 4) 0 4
      let answer := if result.isSome then 4 else -1
      expected := expected ++ s!"{requested} {answer}\n"
      calls := calls ++ s!"    print_int(resolve_study(replay_study({requested},\"FAcquisitionPolicy\",\"{path}\"),ok,bad)) print(\"\\n\")\n"
  IO.FS.writeFile (dir ++ "/calls") calls
  IO.FS.writeFile (dir ++ "/matrix.expected") expected

end RuntimeStudy
