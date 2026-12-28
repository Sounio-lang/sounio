import EvidenceClock

namespace PublicationEvent
open EvidenceClock

def frame (id : Nat) (model : List Nat) (device seq tick issued : Nat) (xs : List Nat) :=
  [83697879,7,id] ++ model ++ [device,seq,tick,issued] ++ xs

def issue (live origin : State) (n : Nat) : Prop :=
  publishable live origin ∧ 0 < n ∧ n = live.ordinal

def replay (live reference origin : State) (n : Nat) (age : Int) : Prop :=
  permits live reference (word origin) age ∧ 0 < n ∧ n ≤ live.ordinal ∧
  (n = live.ordinal → word origin = word reference)

instance (live origin : State) (n : Nat) : Decidable (issue live origin n) := by
  unfold issue
  infer_instance

instance (live reference origin : State) (n : Nat) (age : Int) :
    Decidable (replay live reference origin n age) := by
  unfold replay permits
  infer_instance

theorem sameTickCannotReissue (a b : State) (advanced : a.ordinal < b.ordinal)
    (equalTick : a.tick = b.tick) (ok : a.status = 0) (ok' : b.status = 0) :
    publishable b a ∧ ¬ issue b a a.ordinal := by
  constructor
  · exact (publication b a).mpr ⟨ok',ok,equalTick.symm⟩
  · intro h
    exact (Nat.ne_of_lt advanced) h.2.2

theorem distinctVersion (id id' d e i j t u n : Nat) (m m' xs ys : List Nat) :
    frame id m d i t n xs ≠ SampleWindow.samplePrefix id' m' e j u ys := by
  simp [frame, SampleWindow.samplePrefix]

theorem identity (id d e i j t u n k : Nat) (m xs ys : List Nat) :
    frame id m d i t n xs = frame id m e j u k ys ↔
    d = e ∧ i = j ∧ t = u ∧ n = k ∧ xs = ys := by
  simp [frame, List.append_assoc]

theorem causalDelivery (writer birth reader origin reference : State)
    (id d e i j n k : Nat) (m xs ys : List Nat) (age : Int)
    (sent : issue writer birth n)
    (same : frame id m d i birth.tick n xs = frame id m e j origin.tick k ys)
    (received : replay reader reference origin k age) :
    (d,i) = (e,j) ∧ writer.ordinal = k ∧ k ≤ reader.ordinal ∧
    writer.tick = origin.tick ∧ (reader.tick : Int) - writer.tick ≤ age := by
  have eq := (identity _ _ _ _ _ _ _ _ _ _ _ _).mp same
  have pub := (publication _ _).mp sent.1
  have use := usable _ _ _ _ received.1
  refine ⟨Prod.ext eq.1 eq.2.1, sent.2.2.symm.trans eq.2.2.2.1, received.2.2.1,
    pub.2.2.trans eq.2.2.1, ?_⟩
  have := eq.2.2.1
  unfold word at use
  split at use <;> omega

theorem sameEventTick (live reference origin : State) (age : Int)
    (ok : replay live reference origin live.ordinal age) :
    origin.status = 0 ∧ origin.tick = live.tick := by
  have eq := (ok.2.2.2 rfl).trans ok.1.1
  have use := usable _ _ _ _ ok.1
  unfold word at eq
  split at eq <;> split at eq <;> omega

#print axioms sameEventTick
#print axioms sameTickCannotReissue
#print axioms distinctVersion
#print axioms identity
#print axioms causalDelivery

-- Fixed successful readings at the same tick, all other fields pinned.
def rows : IO Unit := do
  for live in [1,2,3] do
    for requested in [0,1,2,3,4,9223372036854775807] do
      let s : State := ⟨live,100,0⟩
      let canWrite := decide (issue s s requested)
      let canRead := decide (replay s s s requested 10)
      IO.println s!"{live} {requested} {canWrite} {canRead}"

#eval rows
end PublicationEvent
