import ClockHistory

namespace ClockCheckpoint
open ClockHistory

structure Image where
  stream : Nat
  ticks : List Nat
  deriving DecidableEq

-- Model after exact-length decoding of the SC1 header and signed words.
def ordered (previous : Nat) : List Nat → Bool
  | [] => true
  | t :: ts => decide (previous ≤ t ∧ t ≤ 999999) && ordered t ts

def accepts (live disk : Image) (id n : Nat) : Bool :=
  decide (0 < id ∧ 0 < n ∧ (live.stream = 0 ∨ live.stream = id) ∧
    disk.stream = id ∧ disk.ticks.length = n ∧
    live.ticks.length ≤ n ∧ disk.ticks.take live.ticks.length = live.ticks) &&
    ordered 0 disk.ticks

def restore (live disk : Image) (id n : Nat) : Image :=
  if accepts live disk id n then disk else live

theorem rejection (live disk : Image) (id n : Nat)
    (bad : accepts live disk id n = false) : restore live disk id n = live := by
  simp [restore,bad]

theorem pin (live disk : Image) (id n : Nat) (ok : accepts live disk id n = true) :
    disk.stream = id ∧ disk.ticks.length = n ∧ live.ticks.length ≤ n ∧
    disk.ticks.take live.ticks.length = live.ticks := by
  simp [accepts] at ok
  exact ok.1.2.2.2

theorem noRollback (live disk : Image) (id n : Nat) :
    live.ticks.length ≤ (restore live disk id n).ticks.length := by
  unfold restore
  split
  · rename_i ok
    have h := pin live disk id n ok
    omega
  · exact Nat.le_refl _

theorem preserves (live disk : Image) (id n i tick : Nat)
    (was : recorded live.ticks i tick) :
    recorded (restore live disk id n).ticks i tick := by
  unfold restore
  split
  · rename_i ok
    have eq := (pin live disk id n ok).2.2.2
    have lt := (List.getElem?_eq_some_iff.mp was.2).choose
    have same := congrArg (fun xs : List Nat => xs[i-1]?) eq
    simp [lt] at same
    have old := was.2
    simp [lt] at old
    exact ⟨was.1, same.trans (congrArg some old)⟩
  · exact was

theorem tickBounds (ts : List Nat) (previous t : Nat)
    (ok : ordered previous ts = true) (member : t ∈ ts) :
    previous ≤ t ∧ t ≤ 999999 := by
  induction ts generalizing previous with
  | nil => simp at member
  | cons x xs ih =>
    simp [ordered] at ok
    rcases List.mem_cons.mp member with h | h
    · subst t
      exact ok.1
    · have := ih x ok.2 h
      omega

theorem byteBound (count : Nat) (h : count ≤ 1152921504606846971) :
    (count + 4) * 8 ≤ 9223372036854775807 := by omega

#print axioms rejection
#print axioms pin
#print axioms noRollback
#print axioms preserves
#print axioms tickBounds
#print axioms byteBound

def bytes (n : Nat) : List Nat := (List.range 8).map fun i => n / (256 ^ i) % 256

def wire (image : Image) : List Nat :=
  ([0x314353, image.stream, image.ticks.length] ++ image.ticks).flatMap bytes

#eval IO.println (String.intercalate " " ((wire ⟨42,[100,103]⟩).map toString))
end ClockCheckpoint
