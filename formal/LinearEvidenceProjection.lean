-- A projection identifies a sequence of field positions, independent of
-- the studies and costs stored in those fields.
namespace LinearEvidenceProjection

abbrev Path := List Nat

def overlaps (p q : Path) : Bool := p.isPrefixOf q || q.isPrefixOf p

def live (spent : List Path) (p : Path) : Bool :=
  !(spent.any (overlaps p))

theorem extend (spent : List Path) (p q : Path) :
    live (p :: spent) q = (!overlaps q p && live spent q) := by
  simp [live]

private theorem prefix_append (p rest : Path) : p.isPrefixOf (p ++ rest) = true := by
  induction p with
  | nil => rfl
  | cons a p ih => simp [ih]

theorem no_replay (spent : List Path) (p : Path) :
    live (p :: spent) p = false := by
  simp [extend, overlaps, show p.isPrefixOf p = true by simp]

theorem no_ancestor (spent : List Path) (p rest : Path) :
    live ((p ++ rest) :: spent) p = false := by
  simp [extend, overlaps, prefix_append]

theorem no_descendant (spent : List Path) (p rest : Path) :
    live (p :: spent) (p ++ rest) = false := by
  simp [extend, overlaps, prefix_append]

theorem independent (spent : List Path) (p q : Path)
    (disjoint : overlaps q p = false) :
    live (p :: spent) q = live spent q := by
  simp [extend, disjoint]

theorem siblings (pre left right : Path) (a b : Nat) (ne : a ≠ b) :
    overlaps (pre ++ a :: left) (pre ++ b :: right) = false := by
  unfold overlaps
  induction pre with
  | nil => simp [List.isPrefixOf, ne, Ne.symm ne]
  | cons k pre ih => simpa using ih

theorem join_order (spent : List Path) (p q : Path) :
    live (q :: p :: spent) = live (p :: q :: spent) := by
  funext r
  simp only [extend]
  cases overlaps r p <;> cases overlaps r q <;> simp


-- Four leaves and their two parents. A proposed two-move prefix
-- is completed by visiting exactly the leaves that are still live.
def leaves : List Path := [[0,0],[0,1],[1,0],[1,1]]

def rows : IO Unit := do
  let paths := leaves ++ [[0],[1]]
  let costs := [2,3,2,6,23,26]
  for i in [0:paths.length] do
    for j in [0:paths.length] do
      let a := paths[i]!
      let b := paths[j]!
      let mut suffix := ""
      let mut score := costs[i]! * 100 + costs[j]!
      for k in [0:leaves.length] do
        if live [a,b] leaves[k]! then
          suffix := suffix ++ toString k
          score := score * 100 + costs[k]!
      IO.println s!"{i} {j} {if live [a] b then 1 else 0} {score} {suffix}"

-- A loan excludes overlapping transfers without adding a spent path.
def transferable (spent loans : List Path) (p : Path) : Bool :=
  live spent p && live loans p

theorem loan_blocks (spent loans : List Path) (p suffix : Path) :
    transferable spent (p :: loans) (p ++ suffix) = false ∧
    transferable spent ((p ++ suffix) :: loans) p = false := by
  simp [transferable, no_descendant, no_ancestor]

theorem loan_disjoint (spent loans : List Path) (p q : Path)
    (h : overlaps q p = false) :
    transferable spent (p :: loans) q = transferable spent loans q := by
  simp [transferable, independent loans p q h]

theorem released (spent : List Path) (p : Path) :
    transferable spent [] p = live spent p := by
  simp [transferable, live]

-- The checker collapses a fully consumed product. Its remaining
-- obligations are exactly the union of its children's obligations.
def remaining (children : List (List Path)) (spent : List Path) :=
  children.flatten.filter (live spent)

theorem collapse_iff (children : List (List Path)) (spent : List Path) :
    remaining children spent = [] ↔
    ∀ group ∈ children, ∀ p ∈ group, live spent p = false := by
  simp [remaining, List.filter_eq_nil_iff]

theorem join_remaining (children : List (List Path)) (spent : List Path) (p q : Path) :
    remaining children (p :: q :: spent) = remaining children (q :: p :: spent) := by
  unfold remaining
  rw [join_order spent p q]

-- All captured reads, including transitive ones, must remain valid.
def callable (spent reads : List Path) := reads.all (live spent)

theorem compose_reads (spent outer inner : List Path) :
    callable spent (outer ++ inner) = (callable spent outer && callable spent inner) := by
  simp [callable]

theorem replay_after_move (spent reads : List Path) (p : Path) :
    callable (p :: spent) reads = true ↔
    callable spent reads = true ∧ ∀ q ∈ reads, overlaps q p = false := by
  simp only [callable, List.all_eq_true, extend, Bool.and_eq_true, Bool.not_eq_true']
  exact ⟨fun h => ⟨fun q hq => (h q hq).2, fun q hq => (h q hq).1⟩,
    fun ⟨h, disjoint⟩ q hq => ⟨disjoint q hq, h q hq⟩⟩

-- Replaying an observation inside a wrapper preserves the earlier clock.
def replayRisk (origin entered called captured back : Nat) : Prop :=
  origin ≤ entered ∧ entered < called ∧ captured < back

theorem wrap_risk (origin wrapper entered called captured back : Nat) :
    replayRisk (min origin wrapper) entered called captured back ↔
    replayRisk origin entered called captured back ∨
    replayRisk wrapper entered called captured back := by
  unfold replayRisk
  omega

theorem wrap_chain (origin first second : Nat) :
    min (min origin first) second = min origin (min first second) := by
  omega

theorem unused_closure (spent outer inner : List Path)
    (ok : callable spent outer = true) (invalid : callable spent inner = false) :
    callable spent outer = true ∧ callable spent (outer ++ inner) = false := by
  simp [compose_reads, ok, invalid]

end LinearEvidenceProjection
#print axioms LinearEvidenceProjection.wrap_risk
#print axioms LinearEvidenceProjection.wrap_chain
#print axioms LinearEvidenceProjection.unused_closure
#print axioms LinearEvidenceProjection.compose_reads
#print axioms LinearEvidenceProjection.replay_after_move
#print axioms LinearEvidenceProjection.extend
#print axioms LinearEvidenceProjection.no_replay
#print axioms LinearEvidenceProjection.no_ancestor
#print axioms LinearEvidenceProjection.no_descendant
#print axioms LinearEvidenceProjection.independent
#print axioms LinearEvidenceProjection.join_order
#print axioms LinearEvidenceProjection.siblings
#print axioms LinearEvidenceProjection.loan_blocks
#print axioms LinearEvidenceProjection.loan_disjoint
#print axioms LinearEvidenceProjection.released
#print axioms LinearEvidenceProjection.collapse_iff
#print axioms LinearEvidenceProjection.join_remaining
