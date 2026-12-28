import LinearCalleeAlias

namespace LinearCalleeAlias

-- A choice certifies a property shared by all possible targets. It
-- does not imply that the alternatives have the same runtime identity.
def certified (env : Env) (keys : List Nat) : Bool :=
  !keys.isEmpty && keys.all (fun k => (env k).proof.isSome)

theorem choice_exact (env : Env) (keys : List Nat) :
    certified env keys = true ↔
      keys ≠ [] ∧ ∀ k ∈ keys, ∃ f, (env k).proof = some f := by
  simp [certified, List.all_eq_true, Option.isSome_iff_exists]

theorem choice_sound (ok : Sound p env) (keys : List Nat)
    (accepted : certified env keys = true) (k : Nat) (mem : k ∈ keys) :
    p (env k).target := by
  obtain ⟨f, proof⟩ := ((choice_exact env keys).mp accepted).2 k mem
  obtain ⟨eq, forwards⟩ := ok k f proof
  rw [eq]
  exact forwards

theorem choice_after_updates (ok : Sound p env) (steps : List Step) (keys : List Nat)
    (accepted : certified (steps.foldl applyStep env) keys = true)
    (k : Nat) (mem : k ∈ keys) : p (steps.foldl applyStep env k).target :=
  choice_sound (chain steps ok) keys accepted k mem

theorem unproven_arm (env : Env) (keys : List Nat) (k : Nat)
    (mem : k ∈ keys) (missing : (env k).proof = none) : certified env keys = false := by
  apply Bool.eq_false_iff.mpr
  intro accepted
  obtain ⟨f,h⟩ := ((choice_exact env keys).mp accepted).2 k mem
  simp [missing] at h

theorem nested_choice (env : Env) (a b : List Nat) (ha : a ≠ []) (hb : b ≠ []) :
    certified env (a ++ b) = (certified env a && certified env b) := by
  cases a <;> cases b <;> simp_all [certified, Bool.and_assoc]

-- Two forwarding declarations, an alias of one, an unverified declaration
-- and a mutable binding whose initial value happens to forward.
def alternatives : Env :=
  let base := bind initial 1 ⟨1,some 1⟩
  write (aliasOf base 2 1) 4 0

def choiceRows : IO Unit := do
  for x in List.range 5 do
    for y in List.range 5 do
      IO.println s!"{x} {y} {certified alternatives [x,y]}"

end LinearCalleeAlias
#print axioms LinearCalleeAlias.choice_exact
#print axioms LinearCalleeAlias.choice_sound
#print axioms LinearCalleeAlias.choice_after_updates
#print axioms LinearCalleeAlias.unproven_arm
#print axioms LinearCalleeAlias.nested_choice
