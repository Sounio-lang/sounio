/-
  formal/SCConvergenceDetector.lean

  Pure-kernel Lean 4 formalization of the Executable Convergence Detector
  (Garden seed `docs/internal/garden/seeds/2026-08-30-convergence-detector.md`).

  Properties proved without custom axioms, `sorry`, or `native_decide`:
    1. `GaugeAction` and `SameOrbit` orbit equivalence under a declared gauge.
    2. `invariant_mismatch_falsifies_orbit`: any gauge-invariant fingerprint
       mismatch refutes orbit equivalence.
    3. Anti-Eurisko `EvidenceTier` promotion ceiling: blind fingerprint
       collisions cap at `.hypothesis`; `ROLE_LLM_REVIEW_ONLY` can never
       promote to `.witnessedIsomorphism`; only `.prover` with an explicit
       witness promotes.
    4. Exact Cayley-Dickson sign `cdSigma` matching `stdlib/algebra/cayley_dickson.sio`
       and the exact level-4 sedenion zero-divisor crown theorem `H₇ ⊔ K₁`:
         - 42 edges, vertex 8 isolated, 14 vertices of degree 6
         - exact edge equality with `H₇ ⊔ K₁` (bipartition `{1..7} | {9..15}`)
         - 0 triangles, 210 four-cycles (`C(7,2) * C(5,2) = 210`)
         - 1-edge sabotage falsifies the invariant vector
    5. Level-5 trigintaduonion (`bits = 5`) triangle witness `(2, 11, 26)`
       explaining distance collapse from `4` to `3`.
    6. Cross-domain order-dependence falsifier: octonion `(e₁, e₂, e₄)` fails
       associativity while satisfying left alternativity `(e₁, e₁, e₂)`.
-/

namespace SCConvergenceDetector

/-! ## 1. Declared gauge actions and orbit falsification -/

structure GaugeAction (α : Type) where
  act : Nat → α → α
  inv : Nat → Nat
  comp : Nat → Nat → Nat
  act_zero : ∀ x, act 0 x = x
  act_inv : ∀ g x, act (inv g) (act g x) = x
  act_comp : ∀ g₁ g₂ x, act g₂ (act g₁ x) = act (comp g₁ g₂) x

def SameOrbit {α : Type} (G : GaugeAction α) (a b : α) : Prop :=
  ∃ g, G.act g a = b

def GaugeInvariant {α β : Type} (G : GaugeAction α) (f : α → β) : Prop :=
  ∀ g x, f (G.act g x) = f x

theorem sameOrbit_refl {α : Type} (G : GaugeAction α) (a : α) :
    SameOrbit G a a :=
  ⟨0, G.act_zero a⟩

theorem sameOrbit_symm {α : Type} (G : GaugeAction α) {a b : α}
    (h : SameOrbit G a b) : SameOrbit G b a := by
  rcases h with ⟨g, hg⟩
  refine ⟨G.inv g, ?_⟩
  rw [← hg, G.act_inv]

theorem sameOrbit_trans {α : Type} (G : GaugeAction α) {a b c : α}
    (hab : SameOrbit G a b) (hbc : SameOrbit G b c) : SameOrbit G a c := by
  rcases hab with ⟨g₁, hg₁⟩
  rcases hbc with ⟨g₂, hg₂⟩
  refine ⟨G.comp g₁ g₂, ?_⟩
  rw [← G.act_comp, hg₁, hg₂]

theorem sameOrbit_equivalence {α : Type} (G : GaugeAction α) :
    Equivalence (SameOrbit G) :=
  ⟨sameOrbit_refl G, sameOrbit_symm G, sameOrbit_trans G⟩

theorem invariant_eq_of_sameOrbit {α β : Type} (G : GaugeAction α)
    (f : α → β) (hinv : GaugeInvariant G f) {a b : α}
    (h : SameOrbit G a b) : f a = f b := by
  rcases h with ⟨g, hg⟩
  rw [← hg]
  exact (hinv g a).symm

theorem invariant_mismatch_falsifies_orbit {α β : Type} (G : GaugeAction α)
    (f : α → β) (hinv : GaugeInvariant G f) {a b : α}
    (hne : f a ≠ f b) : ¬ SameOrbit G a b := by
  intro horb
  exact hne (invariant_eq_of_sameOrbit G f hinv horb)

/-! ## 2. Anti-Eurisko evidence tier ceiling & LLM review-only role -/

inductive EvidenceTier where
  | garden
  | hypothesis
  | witnessedIsomorphism
  deriving DecidableEq, Repr

def EvidenceTier.rank : EvidenceTier → Nat
  | .garden => 0
  | .hypothesis => 1
  | .witnessedIsomorphism => 2

inductive ActorRole where
  | detector
  | prover
  | llmReviewOnly
  deriving DecidableEq, Repr

def blindCollisionTier : EvidenceTier := .hypothesis

def promote (role : ActorRole) (hasWitness : Bool) (claimed : EvidenceTier) :
    EvidenceTier :=
  match role, hasWitness, claimed with
  | .prover, true, .witnessedIsomorphism => .witnessedIsomorphism
  | _, _, .garden => .garden
  | _, _, _ => .hypothesis

theorem blindCollision_capped_at_hypothesis :
    blindCollisionTier.rank ≤ EvidenceTier.hypothesis.rank := by
  decide

theorem promote_blocks_llm (hw : Bool) (c : EvidenceTier) :
    (promote .llmReviewOnly hw c).rank ≤ EvidenceTier.hypothesis.rank := by
  cases hw <;> cases c <;> decide

theorem promote_blocks_missing_witness (r : ActorRole) (c : EvidenceTier) :
    (promote r false c).rank ≤ EvidenceTier.hypothesis.rank := by
  cases r <;> cases c <;> decide

theorem promote_witnessed_iff_prover (r : ActorRole) (hw : Bool) (c : EvidenceTier) :
    promote r hw c = .witnessedIsomorphism ↔
      r = .prover ∧ hw = true ∧ c = .witnessedIsomorphism := by
  cases r <;> cases hw <;> cases c <;> decide

theorem promote_sound_and_blocks_llm (r : ActorRole) (hw : Bool) (c : EvidenceTier) :
    (promote r hw c = .witnessedIsomorphism → r = .prover ∧ hw = true) ∧
    (promote .llmReviewOnly hw c ≠ .witnessedIsomorphism) := by
  constructor
  · intro h
    have ⟨hr, hhw, _⟩ := (promote_witnessed_iff_prover r hw c).mp h
    exact ⟨hr, hhw⟩
  · cases hw <;> cases c <;> decide

/-! ## 3. Exact Cayley-Dickson sign & sedenion ZD crown design (`H₇ ⊔ K₁`) -/

def cdSigma : Nat → Nat → Nat → Int
  | a, b, 0 => if a == 0 || b == 0 then 1 else -1
  | a, b, 1 => if a == 0 || b == 0 then 1 else -1
  | a, b, bits + 1 =>
    if a == 0 || b == 0 then 1
    else
      let half := 1 <<< bits
      let aHi := a >= half
      let bHi := b >= half
      let aLo := a &&& (half - 1)
      let bLo := b &&& (half - 1)
      if !aHi && !bHi then cdSigma aLo bLo bits
      else if !aHi && bHi then cdSigma bLo aLo bits
      else if aHi && !bHi then
        if bLo == 0 then cdSigma aLo 0 bits
        else -(cdSigma aLo bLo bits)
      else
        if bLo == 0 then -(cdSigma 0 aLo bits)
        else cdSigma bLo aLo bits

-- Routon 2-cycle criterion: canonical pair (i, j) with 1 ≤ i < j < 2^bits is a
-- zero divisor iff there exists k ∈ {1..2^bits - 1} with
-- S[i,k] * S[j,k] * S[i,k⊕l] * S[j,k⊕l] = +1 (where l = i ⊕ j).
def zdPairPred (bits i j : Nat) : Bool :=
  let dim := 1 <<< bits
  if !(1 <= i && i < j && j < dim) then false
  else
    let ell := i ^^^ j
    (List.range dim).any fun k =>
      k >= 1 &&
      k != i &&
      k != j &&
      k != ell &&
      (cdSigma i k bits * cdSigma j k bits *
       cdSigma i (k ^^^ ell) bits * cdSigma j (k ^^^ ell) bits == 1)

def crownEdge (i j : Nat) : Bool :=
  1 <= i && i <= 7 && 9 <= j && j <= 15 && j != i + 8

theorem zdPairPred_level4_eq_crown :
    ∀ i j : Fin 16, zdPairPred 4 i.val j.val = crownEdge i.val j.val := by
  decide +kernel

def countZdEdges (bits : Nat) : Nat :=
  let dim := 1 <<< bits
  (List.range dim).foldl (fun acc i =>
    acc + (List.range dim).foldl (fun acc2 j =>
      if zdPairPred bits i j then acc2 + 1 else acc2) 0) 0

def zdDegree (bits v : Nat) : Nat :=
  let dim := 1 <<< bits
  (List.range dim).foldl (fun acc u =>
    if zdPairPred bits (min v u) (max v u) && v != u then acc + 1 else acc) 0

def countCrownTriangles : Nat :=
  (List.range 16).foldl (fun a i =>
    a + (List.range 16).foldl (fun b j =>
      b + (List.range 16).foldl (fun c k =>
        if crownEdge i j && crownEdge j k && crownEdge i k then c + 1 else c) 0) 0) 0

def countFourCyclesBip (edge : Nat → Nat → Bool) : Nat :=
  (List.range 16).foldl (fun a i1 =>
    a + (List.range 16).foldl (fun b i2 =>
      if !(i1 < i2) then b
      else b + (List.range 16).foldl (fun c j1 =>
        c + (List.range 16).foldl (fun d j2 =>
          if j1 < j2 && edge i1 j1 && edge i1 j2 && edge i2 j1 && edge i2 j2
          then d + 1 else d) 0) 0) 0) 0

structure GraphInvariants where
  activeVertices : Nat
  isolatedVertices : Nat
  edges : Nat
  minDegree : Nat
  maxDegree : Nat
  triangles : Nat
  fourCycles : Nat
  codeDistance : Nat
  deriving DecidableEq, Repr

def crown7Invariants : GraphInvariants :=
  { activeVertices := 14
    isolatedVertices := 1
    edges := 42
    minDegree := 6
    maxDegree := 6
    triangles := 0
    fourCycles := 210
    codeDistance := 4 }

theorem crown7_zd_edge_count : countZdEdges 4 = 42 := by
  decide +kernel

theorem crown7_vertex8_isolated : zdDegree 4 8 = 0 := by
  decide +kernel

theorem crown7_active_vertices_regular6 :
    ∀ v : Fin 16, v.val != 0 → v.val != 8 → zdDegree 4 v.val = 6 := by
  decide +kernel

theorem crown7_triangles_zero : countCrownTriangles = 0 := by
  decide +kernel

theorem crown7_four_cycles_210 : countFourCyclesBip crownEdge = 210 := by
  decide +kernel

-- Sabotage falsifier: deleting edge (1, 10) drops edge count from 42 to 41
-- and breaks orbit equivalence for any graph-invariant fingerprint.
def sabotagedCrownEdge (i j : Nat) : Bool :=
  crownEdge i j && !(i == 1 && j == 10)

def countEdges16 (edge : Nat → Nat → Bool) : Nat :=
  (List.range 16).foldl (fun acc i =>
    acc + (List.range 16).foldl (fun acc2 j =>
      if edge i j then acc2 + 1 else acc2) 0) 0

theorem sabotage_edge_count_drops : countEdges16 sabotagedCrownEdge = 41 := by
  decide +kernel

theorem sabotage_refutes_orbit (G : GaugeAction (Nat → Nat → Bool))
    (hinv : GaugeInvariant G countEdges16) :
    ¬ SameOrbit G crownEdge sabotagedCrownEdge := by
  apply invariant_mismatch_falsifies_orbit G countEdges16 hinv
  have h1 : countEdges16 crownEdge = 42 := by decide +kernel
  have h2 : countEdges16 sabotagedCrownEdge = 41 := sabotage_edge_count_drops
  rw [h1, h2]
  decide

-- Explicit non-trivial gauge permutation of `H₇ ⊔ K₁` (swap bipartition sides
-- `{1..7} ↔ {9..15}`, fix `0` and `8`) preserves the undirected crown graph.
def swapSide (v : Nat) : Nat :=
  if 1 <= v && v <= 7 then v + 8
  else if 9 <= v && v <= 15 then v - 8
  else v

def crownEdgeUndir (i j : Nat) : Bool :=
  crownEdge (min i j) (max i j)

theorem swapSide_involution :
    ∀ v : Fin 16, swapSide (swapSide v.val) = v.val := by
  decide +kernel

theorem swapSide_preserves_crown :
    ∀ i j : Fin 16,
      crownEdgeUndir (swapSide i.val) (swapSide j.val) = crownEdgeUndir i.val j.val := by
  decide +kernel

-- Concrete non-trivial gauge group witness (Z/2Z side-swap action on pairs).
def swapPairGauge : GaugeAction (Nat × Nat) where
  act g p := if g % 2 == 0 then p else (p.2, p.1)
  inv g := g % 2
  comp g₁ g₂ := (g₁ + g₂) % 2
  act_zero p := rfl
  act_inv g p := by
    cases p with
    | mk a b =>
      rcases Nat.mod_two_eq_zero_or_one g with h0 | h1
      · simp [h0]
      · simp [h1]
  act_comp g₁ g₂ p := by
    cases p with
    | mk a b =>
      have hm12 : (g₁ + g₂) % 2 = (g₁ % 2 + g₂ % 2) % 2 := Nat.add_mod g₁ g₂ 2
      rw [hm12]
      rcases Nat.mod_two_eq_zero_or_one g₁ with h1 | h1 <;>
        rcases Nat.mod_two_eq_zero_or_one g₂ with h2 | h2 <;>
        simp [h1, h2]

/-! ## 4. Level-5 CD triangle collapse witness `(2, 11, 26)` -/

theorem level5_triangle_witness_2_11_26 :
    zdPairPred 5 2 11 = true ∧
    zdPairPred 5 2 26 = true ∧
    zdPairPred 5 11 26 = true := by
  decide +kernel

/-! ## 5. Cross-domain order-dependence falsifier (octonions, `bits = 3`) -/

def basisMulSign (bits i j : Nat) : Int := cdSigma i j bits
def basisMulIdx (i j : Nat) : Nat := i ^^^ j

def assocNonZero (bits i j k : Nat) : Bool :=
  let sL := basisMulSign bits i j * basisMulSign bits (basisMulIdx i j) k
  let sR := basisMulSign bits j k * basisMulSign bits i (basisMulIdx j k)
  sL != sR

theorem octonion_e1_e2_e4_not_associative : assocNonZero 3 1 2 4 = true := by
  decide +kernel

theorem octonion_left_alternative_basis :
    ∀ i j : Fin 8, assocNonZero 3 i.val i.val j.val = false := by
  decide +kernel

theorem octonion_right_alternative_basis :
    ∀ i j : Fin 8, assocNonZero 3 i.val j.val j.val = false := by
  decide +kernel

theorem crown7_zd_design_invariants :
    countZdEdges 4 = crown7Invariants.edges ∧
    zdDegree 4 8 = 0 ∧
    countCrownTriangles = crown7Invariants.triangles ∧
    countFourCyclesBip crownEdge = crown7Invariants.fourCycles := by
  exact ⟨crown7_zd_edge_count, crown7_vertex8_isolated,
         crown7_triangles_zero, crown7_four_cycles_210⟩

end SCConvergenceDetector
