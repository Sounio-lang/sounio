-- ADR-009. Model the declaration key after module resolution. The loader,
-- the byte encoding of keys and the backend are exercised separately.
namespace ModuleEnumOwners

structure Key where
  owner : Nat
  spelling : Nat
  deriving DecidableEq

abbrev Layout := List Nat
abbrev Table := List (Key × Layout)

def lookup (key : Key) : Table → Option Layout
  | [] => none
  | (k, tags) :: rest => if key = k then some tags else lookup key rest

theorem distinctOwners (a b n : Nat) (h : a ≠ b) :
    (Key.mk a n) ≠ (Key.mk b n) := by
  simp [h]

theorem unrelated (a b : Key) (h : a ≠ b) (ys : Layout) (t : Table) :
    lookup a ((b,ys) :: t) = lookup a t := by
  simp [lookup,h]

theorem exchange (a b k : Key) (h : a ≠ b) (xs ys : Layout) (t : Table) :
    lookup k ((a,xs) :: (b,ys) :: t) = lookup k ((b,ys) :: (a,xs) :: t) := by
  by_cases ha : k = a
  · subst k
    simp [lookup,h]
  · simp [lookup,ha]

theorem preserveLayout (a b n : Nat) (h : a ≠ b) (xs ys : Layout) (t : Table) :
    lookup ⟨a,n⟩ ((⟨b,n⟩,ys) :: (⟨a,n⟩,xs) :: t) = some xs := by
  rw [unrelated _ _ (distinctOwners a b n h)]
  simp [lookup]

#print axioms distinctOwners
#print axioms unrelated
#print axioms exchange
#print axioms preserveLayout
end ModuleEnumOwners
