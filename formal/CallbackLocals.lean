namespace CallbackLocals

-- Each normal path has a sequence of initializer reads followed by
-- result reads. Names are resolved to fresh declaration identifiers.
abbrev Reads := List Nat

def eraseLocal (key : Nat) (init tail : Reads) : Reads :=
  init ++ tail.filter (· != key)

theorem retainOuter (init tail : Reads) (key outer : Nat) (ne : outer ≠ key) :
    (eraseLocal key init tail).count outer = init.count outer + tail.count outer := by
  simp [eraseLocal, List.count_filter, ne]

theorem oneInternal (init tail : Reads) (key : Nat) (once : tail.count key = 1) :
    (eraseLocal key init tail).length + 1 = init.length + tail.length := by
  have aux : ∀ xs : Reads, (xs.filter (· != key)).length + xs.count key = xs.length := by
    intro xs
    induction xs with
    | nil => simp
    | cons y ys ih =>
      by_cases h : y = key
      · subst y; simp; omega
      · simp [h]; omega
  have eq := aux tail
  simp only [eraseLocal, List.length_append]
  omega

theorem exactlyOneOuter (init tail : Reads) (key outer : Nat) (ne : outer ≠ key) :
    (eraseLocal key init tail).count outer = 1 ↔
      (init.count outer = 1 ∧ tail.count outer = 0) ∨
      (init.count outer = 0 ∧ tail.count outer = 1) := by
  rw [retainOuter init tail key outer ne]
  omega

theorem noExtra (bindings reads : Reads) (unique : bindings.Nodup)
    (each : ∀ x ∈ bindings, reads.count x = 1)
    (total : reads.length = bindings.length) : List.Perm bindings reads := by
  induction bindings generalizing reads with
  | nil =>
    have h : reads = [] := List.length_eq_zero_iff.mp total
    subst reads
    exact .refl _
  | cons x xs ih =>
    obtain ⟨absent, rest⟩ := List.nodup_cons.mp unique
    have mem : x ∈ reads := List.count_pos_iff.mp (by rw [each x (by simp)]; decide)
    apply List.Perm.trans _ (List.perm_cons_erase mem).symm
    apply List.Perm.cons
    apply ih _ rest
    · intro y hy
      have ne : y ≠ x := by intro eq; exact absent (eq ▸ hy)
      rw [List.count_erase_of_ne ne, each y (by simp [hy])]
    · simp [List.length_erase_of_mem mem, total]

-- The arguments may select the original names or either computed local.
def rows : IO Unit := do
  for a in [0,1,2,3] do
    for b in [0,1,2,3] do
      let uses := [a,b]
      let valid := uses.count 2 == 1 && uses.count 3 == 1
      let result := if a == 2 then 128 else 110
      IO.println s!"{a} {b} {valid} {result}"

end CallbackLocals
#print axioms CallbackLocals.retainOuter
#print axioms CallbackLocals.oneInternal
#print axioms CallbackLocals.exactlyOneOuter
#print axioms CallbackLocals.noExtra
