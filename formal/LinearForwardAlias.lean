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
