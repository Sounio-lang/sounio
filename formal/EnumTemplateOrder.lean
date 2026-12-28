-- Model the two collection passes over a list of declarations stamped
-- with their original module identities.
namespace EnumTemplateOrder

structure Item where
  owner : Nat
  symbol : Nat
  template : Bool

def early (xs : List Item) := xs.filter (·.template)
def late (xs : List Item) := xs.filter (fun x => !x.template)
def schedule (xs : List Item) := early xs ++ late xs

theorem permutation (xs : List Item) : (schedule xs).Perm xs := by
  induction xs with
  | nil => simp [schedule,early,late]
  | cons x xs ih =>
    unfold schedule early late at *
    cases h : x.template
    · simp only [List.filter_cons,h,Bool.not_false,if_true,Bool.false_eq_true,if_false]
      exact (List.perm_middle).trans (ih.cons x)
    · simpa [h] using ih.cons x

theorem before (xs : List Item) (x y : Item)
    (hx : x ∈ xs) (hy : y ∈ xs) (tx : x.template = true) (ty : y.template = false) :
    ∃ a b c, schedule xs = a ++ [x] ++ b ++ [y] ++ c := by
  have ex : x ∈ early xs := List.mem_filter.mpr ⟨hx,tx⟩
  have ly : y ∈ late xs := List.mem_filter.mpr ⟨hy,by simp [ty]⟩
  obtain ⟨a,b,h₁⟩ := List.append_of_mem ex
  obtain ⟨c,d,h₂⟩ := List.append_of_mem ly
  exact ⟨a,b ++ c,d,by simp [schedule,h₁,h₂]⟩

#print axioms permutation
#print axioms before
end EnumTemplateOrder
