import Init

namespace EvidenceTransport

-- Family numbers are stable wire codes, independent of compiler enum ordinals.
structure Key where
  family : Nat
  study : Nat
  deriving DecidableEq

def Legal (k : Key) := 0 < k.family ∧ k.family ≤ 96 ∧ 0 < k.study ∧ k.study ≤ 9999999

def encode (k : Key) := 256 * k.study + k.family

def decode (n : Nat) : Key := ⟨n % 256, n / 256⟩

theorem roundtrip (k : Key) (h : Legal k) : decode (encode k) = k := by
  cases k
  simp only [Legal,decode,encode,Key.mk.injEq] at *
  omega

theorem fits (k : Key) (h : Legal k) : 0 < encode k ∧ encode k < 2^32 := by
  unfold Legal at h
  unfold encode
  omega

theorem exact (a b : Key) (ha : Legal a) (hb : Legal b) :
    encode a = encode b ↔ a = b := by
  constructor
  · intro h
    have e := congrArg decode h
    rwa [roundtrip a ha, roundtrip b hb] at e
  · exact congrArg encode

theorem no_cross_family (a b : Key) (ha : Legal a) (hb : Legal b)
    (h : a.family ≠ b.family) : encode a ≠ encode b := by
  intro e
  exact h (congrArg Key.family ((exact a b ha hb).mp e))

theorem no_cross_study (a b : Key) (ha : Legal a) (hb : Legal b)
    (h : a.study ≠ b.study) : encode a ≠ encode b := by
  intro e
  exact h (congrArg Key.study ((exact a b ha hb).mp e))

-- A raw capability is deliberately absent from the type of exported words.
inductive Mode where
  | seal | reading
  deriving DecidableEq

def Payload : Mode → Type
  | .seal => Unit
  | .reading => Int

structure Certificate (k : Key) (m : Mode) where
  value : Payload m

def emit {k : Key} {m : Mode} (c : Certificate k m) : Nat × Int :=
  (encode k, match m, c.value with
    | .seal, _ => 0
    | .reading, v => v)

theorem snapshot (k : Key) (h : Legal k) (v : Int) :
    let w := emit (k := k) (m := .reading) ⟨v⟩
    decode w.1 = k ∧ w.2 = v := by
  exact ⟨roundtrip k h,rfl⟩

def accepts (expected : Key × Mode) (actual : Key × Mode) :=
  encode expected.1 = encode actual.1 ∧ expected.2 = actual.2

theorem boundary (a b : Key × Mode) (ha : Legal a.1) (hb : Legal b.1) :
    accepts a b ↔ a = b := by
  rw [accepts, exact _ _ ha hb, Prod.ext_iff]

-- Every member of a chain is a checked forwarding step, including imports.
-- Arbitrary functions that recompute a reading are outside this relation.
inductive Route (start : Key × Mode) : List (Key × Mode) → Key × Mode → Prop
  | done : Route start [] start
  | hop {prior next path} : Route start path prior → Legal next.1 →
      accepts prior next → Route start (next :: path) next

theorem preservation {a b path} (h : Route a path b) (ha : Legal a.1) : a = b := by
  induction h with
  | done => rfl
  | hop _ legal check ih =>
    subst_vars
    exact (boundary _ _ ha legal).mp check

theorem completeness (a : Key × Mode) (ha : Legal a.1) (n : Nat) :
    Route a (List.replicate n a) a := by
  induction n with
  | zero => exact .done
  | succ n ih =>
    rw [List.replicate_succ]
    exact .hop ih ha ((boundary a a ha ha).mpr rfl)

theorem forwarded {a b path} (h : Route a path b) (ha : Legal a.1) (v : Int) :
    (encode a.1,v) = (encode b.1,v) := by rw [preservation h ha]


-- The source checker supplies a registered acquisition ID when one exists.
-- Otherwise the producer declares a local study identity.
def mint (family : Nat) (registered : Option Nat) (requested : Key) : Option Nat :=
  if family == requested.family && registered.getD requested.study == requested.study
  then some (encode requested) else none

theorem mint_iff (f : Nat) (r : Option Nat) (k : Key) (word : Nat) :
    mint f r k = some word ↔
    f = k.family ∧ (∀ id, r = some id → id = k.study) ∧ word = encode k := by
  cases r <;> simp [mint] <;> grind

theorem registered_id (f id : Nat) (k : Key) (word : Nat) (hk : Legal k)
    (h : mint f (some id) k = some word) :
    decode word = ⟨f,id⟩ := by
  obtain ⟨hf,hi,hw⟩ := (mint_iff _ _ _ _).mp h
  rw [hw,roundtrip k hk,hf,hi id rfl]

theorem no_reading_from_seal (a b : Key) :
    ¬ accepts (a,.reading) (b,.seal) := by simp [accepts]

#print axioms mint_iff
#print axioms registered_id
#print axioms no_reading_from_seal

#print axioms roundtrip
#print axioms fits
#print axioms exact
#print axioms no_cross_family
#print axioms no_cross_study
#print axioms snapshot
#print axioms boundary
#print axioms preservation
#print axioms completeness
#print axioms forwarded

end EvidenceTransport
