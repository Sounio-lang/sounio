-- ADR-009. The input is the path chosen by the loader after root removal.
-- Model bytes as Nat. The round trip proof uses base 16 division directly.
namespace EnumModuleKey

def plain (b : Nat) : Bool :=
  (48 ≤ b && b ≤ 57) || (65 ≤ b && b ≤ 90) || (97 ≤ b && b ≤ 122)

def hex (x : Nat) := if x < 10 then 48 + x else 55 + x
def unhex (x : Nat) := if x < 65 then x - 48 else x - 55

def encode : List Nat → List Nat
  | [] => []
  | b :: bs =>
    if plain b then b :: encode bs
    else 95 :: hex (b / 16) :: hex (b % 16) :: encode bs

def decode : List Nat → List Nat
  | [] => []
  | b :: bs =>
    if b = 95 then
      match bs with
      | a :: c :: rest => (16 * unhex a + unhex c) :: decode rest
      | _ => []
    else b :: decode bs

theorem digit (x : Nat) : unhex (hex x) = x := by
  unfold hex unhex
  split <;> split <;> omega

theorem roundTrip (xs : List Nat) : decode (encode xs) = xs := by
  induction xs with
  | nil => rfl
  | cons b bs ih =>
    by_cases h : plain b = true
    · have ne : b ≠ 95 := by intro eq; subst b; contradiction
      simp only [encode,h,if_true]
      generalize encode bs = ys at *
      cases ys with
      | nil => simpa [decode,ne] using congrArg (List.cons b) ih
      | cons c cs => cases cs <;> simpa [decode,ne] using congrArg (List.cons b) ih
    · simp [encode,h,decode,digit,ih,Nat.div_add_mod]

theorem injective (a b : List Nat) (eq : encode a = encode b) : a = b := by
  rw [← roundTrip a, eq, roundTrip]

theorem sameNameDistinctPaths (name a b : List Nat) (h : a ≠ b) :
    name ++ [36,101] ++ encode a ≠ name ++ [36,101] ++ encode b := by
  intro eq
  exact h (injective _ _ (List.append_cancel_left eq))

#print axioms digit
#print axioms roundTrip
#print axioms injective
#print axioms sameNameDistinctPaths
end EnumModuleKey
