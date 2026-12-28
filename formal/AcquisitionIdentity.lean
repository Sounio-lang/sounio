import SampleConsumption

namespace AcquisitionIdentity
open SampleConsumption SignedRecord

-- The fixed-width writer fills each decimal field from the right.
def digits : Nat → Nat → List Nat
  | 0, _ => []
  | w+1, n => digits w (n/10) ++ [48+n%10]

theorem width (w n : Nat) : (digits w n).length = w := by
  induction w generalizing n with
  | zero => rfl
  | succ w ih => simp [digits, ih]

def decode (xs : List Nat) := xs.foldl (fun v d => 10*v + (d-48)) 0

theorem roundTrip (w n : Nat) (h : n < 10^w) : decode (digits w n) = n := by
  induction w generalizing n with
  | zero => simp at h; simp [digits, decode, h]
  | succ w ih =>
    rw [Nat.pow_succ] at h
    have small := ih (n/10) ((Nat.div_lt_iff_lt_mul (by decide : 0 < 10)).mpr h)
    unfold decode at *
    rw [digits, List.foldl_append, small]
    simp
    omega

theorem ascii (w n b : Nat) (h : b ∈ digits w n) : 48 ≤ b ∧ b ≤ 57 := by
  induction w generalizing n with
  | zero => simp [digits] at h
  | succ w ih =>
    simp [digits] at h
    rcases h with h|h
    · exact ih _ h
    · omega

def key (d s : Nat) :=
  [97,99,113,45] ++ (digits 19 d ++ (45 :: (digits 19 s ++ [46,117,115,101,100,0])))

theorem storage (d s : Nat) : (key d s).length = 49 ∧ (key d s).length ≤ 7*8 := by
  simp [key, width]

theorem terminated (d s : Nat) :
    ∃ path, key d s = path ++ [0] ∧ path.length = 48 ∧ 0 ∉ path := by
  have nz (n : Nat) : 0 ∉ digits 19 n := by
    intro h
    have := ascii 19 n 0 h
    omega
  refine ⟨[97,99,113,45] ++ digits 19 d ++ [45] ++ digits 19 s ++ [46,117,115,101,100], ?_⟩
  simp [key, width, nz, List.append_assoc]

theorem unique (d s e t : Nat) (hd : d ≤ maxWord) (hs : s ≤ maxWord)
    (he : e ≤ maxWord) (ht : t ≤ maxWord) :
    key d s = key e t ↔ d = e ∧ s = t := by
  constructor
  · intro h
    unfold key at h
    have both := List.append_inj (List.append_cancel_left h) (by simp [width])
    have dev := congrArg decode both.1
    have seq := congrArg decode (List.append_cancel_right (List.cons.inj both.2).2)
    have bound : maxWord < 10^19 := by decide
    rw [roundTrip 19 d (Nat.lt_of_le_of_lt hd bound), roundTrip 19 e (Nat.lt_of_le_of_lt he bound)] at dev
    rw [roundTrip 19 s (Nat.lt_of_le_of_lt hs bound), roundTrip 19 t (Nat.lt_of_le_of_lt ht bound)] at seq
    exact ⟨dev,seq⟩
  · rintro ⟨rfl,rfl⟩
    rfl

-- The lowering copies two words from the encoded record. The local
-- program has variable length, so the offset is relative to the first
-- observation, never a family-specific constant.
def wire (words : List Nat) := words.flatMap (digits 19)

theorem wireLength (words : List Nat) : (wire words).length = words.length * 19 := by
  induction words with
  | nil => rfl
  | cons x xs ih =>
    simp [wire, width] at ih
    simp [wire, width, ih, Nat.add_mul, Nat.add_comm]

def copiedKey (bytes : List Nat) (firstInput : Nat) :=
  let stamp := bytes.drop ((firstInput - 3) * 19)
  [97,99,113,45] ++ (stamp.take 19 ++ (45 :: ((stamp.drop 19).take 19 ++ [46,117,115,101,100,0])))

theorem copyExact (prefixWords tailWords : List Nat) (d s t : Nat) :
    copiedKey (wire (prefixWords ++ d :: s :: t :: tailWords)) (prefixWords.length + 3) = key d s := by
  unfold copiedKey
  rw [Nat.add_sub_cancel, ← wireLength]
  simp only [wire, List.flatMap_append, List.flatMap_cons, List.drop_left]
  have take (n : Nat) (ys : List Nat) : (digits 19 n ++ ys).take 19 = digits 19 n := by
    exact List.take_left' (width 19 n)
  have drop (n : Nat) (ys : List Nat) : (digits 19 n ++ ys).drop 19 = ys := by
    exact List.drop_left' (width 19 n)
  simp only [take, drop, key]

-- Group an arbitrary interleaving of attempts by their publication key.
-- All aliases and all studies for one acquisition share that key.
structure Event where
  device : Nat
  sequence : Nat
  attempt : Attempt

def competing (d s : Nat) (events : List Event) :=
  (events.filter fun e => key e.device e.sequence == key d s).map Event.attempt

theorem oneDelivery (d s : Nat) (events : List Event) :
    (deliveries false (competing d s events)).length ≤ 1 :=
  atMostOnce _

theorem distinct (d s e t : Nat) (hd : d ≤ maxWord) (hs : s ≤ maxWord)
    (he : e ≤ maxWord) (ht : t ≤ maxWord) (diff : d ≠ e ∨ s ≠ t)
    (a : Attempt) (events : List Event) :
    competing d s (⟨e,t,a⟩ :: events) = competing d s events := by
  have ne : key e t ≠ key d s := by
    intro h
    obtain ⟨rfl,rfl⟩ := (unique d s e t hd hs he ht).mp h.symm
    simp at diff
  simp [competing, ne]

#print axioms ascii
#print axioms terminated
#print axioms wireLength
#print axioms copyExact
#print axioms width
#print axioms roundTrip
#print axioms storage
#print axioms unique
#print axioms oneDelivery
#print axioms distinct

def name (d s : Nat) : String :=
  String.ofList (((key d s).take 48).map Char.ofNat)

-- Pairs with ambiguous unpadded concatenations, permutations and i64 limits.
def rows : IO Unit := do
  for (d,s) in [(1,23),(12,3),(23,1),(1,1),(maxWord,1),(1,maxWord),
                (maxWord,maxWord),(maxWord-1,maxWord),(maxWord,maxWord-1),(17,23)] do
    IO.println s!"{d} {s} {name d s}"

end AcquisitionIdentity
