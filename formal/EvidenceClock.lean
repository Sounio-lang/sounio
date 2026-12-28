import SampleWindow

namespace EvidenceClock

-- One sequential stream. The status is represented separately from the
-- nonnegative tick here. A negative runtime word encodes a nonzero status.
structure State where
  ordinal : Nat
  tick : Nat
  status : Nat
  deriving DecidableEq, Repr

def initial : State := ⟨0,0,0⟩

def advance (s : State) (error ordinal tick : Nat) : State :=
  if s.status ≠ 0 then s
  else if error ≠ 0 then ⟨s.ordinal,0,error⟩
  else if ordinal ≠ s.ordinal+1 then ⟨s.ordinal,0,5⟩
  else if tick < s.tick then ⟨s.ordinal,0,22⟩
  else ⟨ordinal,tick,0⟩

theorem successful (s : State) (err i t : Nat) :
    (advance s err i t).status = 0 ↔
    s.status = 0 ∧ err = 0 ∧ i = s.ordinal+1 ∧ s.tick ≤ t := by
  by_cases hs : s.status = 0 <;> by_cases he : err = 0 <;>
    by_cases hi : i = s.ordinal + 1 <;> by_cases ht : t < s.tick <;>
    simp [advance,hs,he,hi,ht] <;> omega

theorem poisoned (s : State) (bad : s.status ≠ 0) (err i t : Nat) :
    advance s err i t = s := by simp [advance,bad]

theorem rollback (s : State) (ok : s.status = 0) (t : Nat) (back : t < s.tick) :
    advance s 0 (s.ordinal+1) t = ⟨s.ordinal,0,22⟩ := by simp [advance,ok,back]

theorem sameTick (s : State) (ok : s.status = 0) :
    advance s 0 (s.ordinal+1) s.tick = ⟨s.ordinal+1,s.tick,0⟩ := by simp [advance,ok]

def word (s : State) : Int :=
  if s.status = 0 then s.tick else -(s.status : Int)

def permits (current snapshot : State) (captured age : Int) : Prop :=
  word snapshot = word current ∧ SampleWindow.valid captured (word snapshot) age

theorem usable (current snapshot : State) (captured age : Int)
    (ok : permits current snapshot captured age) :
    current.status = 0 ∧ snapshot.status = 0 ∧ current.tick = snapshot.tick ∧
    0 ≤ captured ∧ captured ≤ (current.tick : Int) ∧ (current.tick : Int) - captured ≤ age := by
  unfold permits word SampleWindow.valid at ok
  split at ok <;> split at ok <;> omega

theorem stale (a b : State) (later : a.tick < b.tick) (captured age : Int) :
    ¬permits b a captured age := by
  intro h
  have := (usable b a captured age h).2.2.1
  omega

theorem tickBound (high low : Nat) (h : high < 1000) (l : low < 1000) :
    high * 1000 + low ≤ 999999 := by omega

#print axioms successful
#print axioms poisoned
#print axioms rollback
#print axioms sameTick
#print axioms usable
#print axioms stale
#print axioms tickBound

end EvidenceClock

namespace EvidenceClock

def display (s : State) : IO Unit :=
  IO.println s!"{s.status} {s.tick}"

-- Differential trace crosses both decimal width boundaries, then rolls
-- back and retries. Frame decoding is tested separately in the native gate.
def trace : IO Unit := do
  let mut s := initial
  for i in [1:101] do
    s := advance s 0 i (if i = 100 then 999999 else i)
    display s
  s := advance s 0 101 999999
  display s
  s := advance s 0 102 0
  display s
  display (advance s 0 102 999999)

#eval trace

end EvidenceClock

namespace EvidenceClock

-- Time guard only. A successful guard still requires a valid device,
-- sequence, model, and a successful exclusive publication.
def publishable (current origin : State) : Prop :=
  0 ≤ word origin ∧ word origin = word current

instance (c o : State) : Decidable (publishable c o) := by
  unfold publishable
  infer_instance

theorem publication (c o : State) :
    publishable c o ↔ c.status = 0 ∧ o.status = 0 ∧ c.tick = o.tick := by
  unfold publishable word
  split <;> split <;> omega

theorem noBackdating (c o : State) (later : o.tick < c.tick) : ¬ publishable c o := by
  rw [publication]
  omega

-- The reader supplies a possibly different device, sequence and list of
-- inputs. Successful V6 delivery establishes equality with the written fields.
theorem originBound (writer origin reader now snapshot : State)
    (id d e i j : Nat) (model xs ys : List Nat) (age : Int)
    (computed : Option Int) (sign magnitude : Nat) (value : Int)
    (sent : publishable writer origin)
    (nonnegative : 0 ≤ word reader)
    (live : word snapshot = word now)
    (delivered : SampleWindow.readAt id model e j reader.tick ys
      (SampleWindow.samplePrefix id model d i origin.tick xs)
      (word snapshot) age computed sign magnitude = some value) :
    d = e ∧ i = j ∧ xs = ys ∧ reader.status = 0 ∧ now.status = 0 ∧
    writer.tick = reader.tick ∧ (writer.tick : Int) ≤ now.tick ∧
    (now.tick : Int) - writer.tick ≤ age := by
  have claim := (SampleWindow.delivery _ _ _ _ _ _ _ _ _ _ _ _ _).mp delivered
  have eq := (SampleWindow.stamp _ _ _ _ _ _ _ _ _ _).mp claim.2.1
  have h := (publication writer origin).mp sent
  have use := usable now snapshot reader.tick age ⟨live,claim.1.2.2.2⟩
  refine ⟨eq.1,eq.2.1,eq.2.2.2,?_,use.1,?_⟩
  · unfold word at nonnegative
    split at nonnegative <;> omega
  · have := eq.2.2.1
    omega

#print axioms publication
#print axioms noBackdating
#print axioms originBound

-- Unoccupied paths, fixed valid device, sequence and counts.
def originCases : IO Unit := do
  for first in [0, 100, 999999] do
    for second in [0, 100, 103, 110, 111, 999999] do
      let birth := advance initial 0 1 first
      let now := advance birth 0 2 second
      let replay := if SampleWindow.valid (word birth) (word now) 10 then 1 else 0
      IO.println s!"origin {first} {second} {replay} {if publishable now birth then 1 else 0}"

#eval originCases

end EvidenceClock
