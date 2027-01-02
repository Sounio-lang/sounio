-- Parameters are numbered in calling order with the callback at position 0.
-- Each step replaces exactly one live name, preserving its argument position.
namespace LinearForwardAlias

abbrev Step := Nat × Nat

def rename (s : Step) (x : Nat) := if x = s.1 then s.2 else x

def run (live : List Nat) : List Step → Option (List Nat)
  | [] => some live
  | s :: ss =>
    if s.1 ∈ live ∧ s.2 ∉ live then run (live.map (rename s)) ss else none

theorem collision (live : List Nat) (s : Step) (ss : List Step) (h : s.2 ∈ live) :
    run live (s :: ss) = none := by simp [run,h]

theorem stale (live : List Nat) (s : Step) (ss : List Step) (h : s.1 ∉ live) :
    run live (s :: ss) = none := by simp [run,h]

theorem fresh_injective (live : List Nat) (s : Step) (fresh : s.2 ∉ live)
    {x y : Nat} (hx : x ∈ live) (hy : y ∈ live) (eq : rename s x = rename s y) :
    x = y := by
  unfold rename at eq
  split at eq <;> split at eq <;> grind

theorem renamed_distinct (live : List Nat) (s : Step) (fresh : s.2 ∉ live)
    (distinct : live.Nodup) : (live.map (rename s)).Nodup := by
  induction live with
  | nil => simp
  | cons x xs ih =>
    obtain ⟨absent, rest⟩ := List.nodup_cons.mp distinct
    apply List.nodup_cons.mpr
    refine ⟨?_, ih (fun h => fresh (by simp [h])) rest⟩
    intro bad
    obtain ⟨y,hy,eq⟩ := List.mem_map.mp bad
    have same := fresh_injective (x :: xs) s fresh (List.mem_cons_of_mem x hy) (by simp) eq
    exact absent (same ▸ hy)

theorem preserve (ss : List Step) (live result : List Nat) (distinct : live.Nodup)
    (ok : run live ss = some result) : result.Nodup ∧ result.length = live.length := by
  induction ss generalizing live with
  | nil =>
    simp [run] at ok
    subst result
    exact ⟨distinct,rfl⟩
  | cons s ss ih =>
    rw [run] at ok
    split at ok
    · rename_i allowed
      have d := renamed_distinct live s allowed.2 distinct
      simpa using ih _ d ok
    · contradiction

theorem position (ss : List Step) (live result : List Nat) (ok : run live ss = some result) :
    result = live.map (fun x => ss.foldl (fun v s => rename s v) x) := by
  induction ss generalizing live with
  | nil => simpa [run,eq_comm] using ok
  | cons s ss ih =>
    rw [run] at ok
    split at ok
    · simpa [List.map_map, Function.comp_def] using ih _ ok
    · contradiction

-- Each parameter scan contributes one hit for every assignment it follows.
def hits (x : Nat) : List Step → Nat
  | [] => 0
  | s :: ss => (if x = s.1 then 1 else 0) + hits (rename s x) ss

def total (xs : List Nat) (ss : List Step) := (xs.map (fun x => hits x ss)).sum

theorem total_step (xs : List Nat) (s : Step) (ss : List Step) :
    total xs (s :: ss) = xs.count s.1 + total (xs.map (rename s)) ss := by
  induction xs with
  | nil => simp [total]
  | cons x xs ih =>
    unfold total at *
    simp only [List.map_cons, List.sum_cons, ih, List.count_cons]
    rw [hits]
    by_cases h : x = s.1 <;> simp [h] <;> omega

theorem count_live (xs : List Nat) (x : Nat) (d : xs.Nodup) :
    xs.count x = if x ∈ xs then 1 else 0 := by
  induction xs with
  | nil => simp
  | cons y ys ih =>
    obtain ⟨absent, rest⟩ := List.nodup_cons.mp d
    by_cases h : y = x
    · subst y
      simp [ih rest, absent]
    · simp [ih rest, h, Ne.symm h]

def freshTrace (xs : List Nat) : List Step → Prop
  | [] => True
  | s :: ss => s.2 ∉ xs ∧ freshTrace (xs.map (rename s)) ss

theorem scan_exact (ss : List Step) (xs : List Nat) (d : xs.Nodup)
    (fresh : freshTrace xs ss) :
    total xs ss ≤ ss.length ∧ (total xs ss = ss.length ↔ (run xs ss).isSome) := by
  induction ss generalizing xs with
  | nil =>
    have z : total xs [] = 0 := by
      clear fresh d
      induction xs with
      | nil => rfl
      | cons a l ih => unfold total at *; simp only [List.map_cons, List.sum_cons, ih]; rfl
    simp [z, run]
  | cons s ss ih =>
    rw [freshTrace] at fresh
    have tail := ih _ (renamed_distinct xs s fresh.1 d) fresh.2
    rw [total_step, count_live xs _ d, List.length_cons, run]
    by_cases h : s.1 ∈ xs
    · simp [h, fresh.1, ← tail.2]; omega
    · simp [h]; omega

-- Independent state updates in statement order. The compiler instead
-- traverses all statements once per parameter and counts matched steps.
def row (source target : Nat) (order : List Nat) : Bool :=
  run [0,1,2] [(0,3),(source,target)] == some order

end LinearForwardAlias
#print axioms LinearForwardAlias.collision
#print axioms LinearForwardAlias.stale
#print axioms LinearForwardAlias.fresh_injective
#print axioms LinearForwardAlias.renamed_distinct
#print axioms LinearForwardAlias.preserve
#print axioms LinearForwardAlias.position
#print axioms LinearForwardAlias.total_step
#print axioms LinearForwardAlias.count_live
#print axioms LinearForwardAlias.scan_exact
