/-!
# Sounio.FanoLabellingOrbits — Prereg §7.1 labelling control

Formalisation of the 30 inequivalent labellings of the seven imaginary
octonion basis elements under the Fano-preserving subgroup of `S_7`.

This is the artefact whose production is deferred in
`docs/papers/preregistrations/DEVIATIONS.md` entry **0001** (annotation,
not a protocol deviation). See also
`scripts/research/ossm_168_dryrun/fano_orbits.py` for the companion
Python enumeration that agrees modulo choice of coset representative.

Proved here in the pure Lean 4 kernel (`0` `native_decide`, `0` axioms):

  * `fano_automorphism_group_card : (fanoAuts).length = 168`
    — `|Aut(Fano)| = |PGL(3, 𝔽₂)| = |PSL(2, 7)| = 168`

  * `s7_card : (allPerms7).length = 5040`
    — `|S₇| = 5040`

  * `fano_labelling_orbits_count : (cosetReps).length = 30`
    — `|S₇ / Aut(Fano)| = 30`, equivalently the number of inequivalent
    Fano labellings, which is what the prereg text refers to.

File is deliberately self-contained (no `import`, no Mathlib, no
`OctonionAlgebra` dependency) so that it survives independent of the
rest of `formal/` and can be checked in isolation by:

    lean formal/FanoLabellingOrbits.lean

References:
  - Conway & Smith 2003, "On Quaternions and Octonions", §11
  - Baez 2002, "The Octonions", §2.2
  - Preregistration v3 §7.1; DEVIATIONS entry 0001
-/

namespace Sounio.FanoLabellingOrbits

/-- The seven Fano lines on `{1..7}` under the XOR characterisation
    `i XOR j XOR k = 0` for `i < j < k` distinct in `{1..7}`. -/
def fanoLines : List (Nat × Nat × Nat) :=
  [(1,2,3), (1,4,5), (1,6,7), (2,4,6), (2,5,7), (3,4,7), (3,5,6)]

/-- Sort a triple of naturals ascending. -/
@[inline] def sortTriple (a b c : Nat) : Nat × Nat × Nat :=
  let (x, y) := if a ≤ b then (a, b) else (b, a)
  let (x, z) := if x ≤ c then (x, c) else (c, x)
  let (y, z) := if y ≤ z then (y, z) else (z, y)
  (x, y, z)

/-- Membership test for the Fano line set (as unordered 3-subsets). -/
def isFanoLine (a b c : Nat) : Bool :=
  fanoLines.contains (sortTriple a b c)

/-- Insert `x` at every position of `ys`; produces `ys.length + 1`
    lists. -/
def insertEverywhere (x : Nat) : List Nat → List (List Nat)
  | []      => [[x]]
  | y :: ys => (x :: y :: ys) :: (insertEverywhere x ys).map (y :: ·)

/-- All permutations of a list. Deterministic: for distinct inputs
    produces `n!` lists. -/
def perms : List Nat → List (List Nat)
  | []      => [[]]
  | x :: xs => (perms xs).flatMap (insertEverywhere x)

/-- The 5040 permutations of `{1..7}`, 1-indexed. Ordering is determined
    by `perms` and is independent of Lean build settings. -/
def allPerms7 : List (List Nat) := perms [1,2,3,4,5,6,7]

/-- Apply a length-7 permutation σ (1-indexed) to a line, returning the
    sorted image. `σ.getD (i-1) 0` gives the image of `i` under `σ`. -/
def applyPerm (σ : List Nat) (line : Nat × Nat × Nat) : Nat × Nat × Nat :=
  let (a, b, c) := line
  let a' := σ.getD (a - 1) 0
  let b' := σ.getD (b - 1) 0
  let c' := σ.getD (c - 1) 0
  sortTriple a' b' c'

/-- σ is a Fano automorphism iff it maps every Fano line (setwise) to a
    Fano line. -/
def isFanoAut (σ : List Nat) : Bool :=
  fanoLines.all (fun line =>
    let (a, b, c) := applyPerm σ line
    fanoLines.contains (a, b, c))

/-- Enumeration of `Aut(Fano) ≤ S₇` as the subgroup preserving the line
    set. -/
def fanoAuts : List (List Nat) := allPerms7.filter isFanoAut

-- ---------------------------------------------------------------------------
-- Pure-kernel single-pass certificates & structural `S₇` / `dedup` lemmas
-- ---------------------------------------------------------------------------

private def explicitAuts168 : List (List Nat) := [
  [1, 2, 3, 4, 5, 6, 7],
  [1, 4, 5, 2, 3, 6, 7],
  [4, 1, 5, 2, 6, 3, 7],
  [4, 5, 1, 6, 2, 3, 7],
  [4, 5, 1, 2, 6, 7, 3],
  [4, 1, 5, 6, 2, 7, 3],
  [1, 4, 5, 6, 7, 2, 3],
  [1, 3, 2, 5, 4, 6, 7],
  [1, 5, 4, 3, 2, 6, 7],
  [5, 1, 4, 3, 6, 2, 7],
  [5, 4, 1, 3, 6, 7, 2],
  [5, 4, 1, 6, 3, 2, 7],
  [5, 1, 4, 6, 3, 7, 2],
  [1, 5, 4, 6, 7, 3, 2],
  [3, 1, 2, 5, 6, 4, 7],
  [3, 5, 6, 1, 2, 4, 7],
  [3, 5, 6, 4, 7, 1, 2],
  [5, 3, 6, 1, 4, 2, 7],
  [5, 3, 6, 4, 1, 7, 2],
  [5, 6, 3, 4, 1, 2, 7],
  [5, 6, 3, 1, 4, 7, 2],
  [3, 2, 1, 5, 6, 7, 4],
  [3, 5, 6, 2, 1, 7, 4],
  [3, 5, 6, 7, 4, 2, 1],
  [5, 3, 6, 2, 7, 1, 4],
  [5, 3, 6, 7, 2, 4, 1],
  [5, 6, 3, 2, 7, 4, 1],
  [5, 6, 3, 7, 2, 1, 4],
  [2, 1, 3, 4, 6, 5, 7],
  [2, 4, 6, 1, 3, 5, 7],
  [4, 2, 6, 1, 5, 3, 7],
  [4, 6, 2, 5, 1, 3, 7],
  [2, 4, 6, 5, 7, 1, 3],
  [4, 2, 6, 5, 1, 7, 3],
  [4, 6, 2, 1, 5, 7, 3],
  [2, 3, 1, 6, 4, 5, 7],
  [2, 6, 4, 3, 1, 5, 7],
  [6, 2, 4, 3, 5, 1, 7],
  [6, 4, 2, 3, 5, 7, 1],
  [6, 2, 4, 5, 3, 7, 1],
  [6, 4, 2, 5, 3, 1, 7],
  [2, 6, 4, 5, 7, 3, 1],
  [3, 2, 1, 6, 5, 4, 7],
  [3, 6, 5, 2, 1, 4, 7],
  [3, 6, 5, 4, 7, 2, 1],
  [6, 3, 5, 2, 4, 1, 7],
  [6, 3, 5, 4, 2, 7, 1],
  [6, 5, 3, 2, 4, 7, 1],
  [6, 5, 3, 4, 2, 1, 7],
  [3, 1, 2, 6, 5, 7, 4],
  [3, 6, 5, 1, 2, 7, 4],
  [3, 6, 5, 7, 4, 1, 2],
  [6, 3, 5, 1, 7, 2, 4],
  [6, 3, 5, 7, 1, 4, 2],
  [6, 5, 3, 7, 1, 2, 4],
  [6, 5, 3, 1, 7, 4, 2],
  [2, 3, 1, 4, 6, 7, 5],
  [2, 4, 6, 3, 1, 7, 5],
  [4, 2, 6, 3, 7, 1, 5],
  [4, 6, 2, 3, 7, 5, 1],
  [4, 2, 6, 7, 3, 5, 1],
  [4, 6, 2, 7, 3, 1, 5],
  [2, 4, 6, 7, 5, 3, 1],
  [2, 1, 3, 6, 4, 7, 5],
  [2, 6, 4, 1, 3, 7, 5],
  [6, 2, 4, 1, 7, 3, 5],
  [6, 4, 2, 7, 1, 3, 5],
  [2, 6, 4, 7, 5, 1, 3],
  [6, 2, 4, 7, 1, 5, 3],
  [6, 4, 2, 1, 7, 5, 3],
  [1, 2, 3, 6, 7, 4, 5],
  [1, 6, 7, 2, 3, 4, 5],
  [6, 1, 7, 2, 4, 3, 5],
  [6, 7, 1, 4, 2, 3, 5],
  [6, 7, 1, 2, 4, 5, 3],
  [6, 1, 7, 4, 2, 5, 3],
  [1, 6, 7, 4, 5, 2, 3],
  [1, 3, 2, 6, 7, 5, 4],
  [1, 6, 7, 3, 2, 5, 4],
  [6, 1, 7, 3, 5, 2, 4],
  [6, 7, 1, 3, 5, 4, 2],
  [6, 7, 1, 5, 3, 2, 4],
  [6, 1, 7, 5, 3, 4, 2],
  [1, 6, 7, 5, 4, 3, 2],
  [1, 3, 2, 4, 5, 7, 6],
  [1, 4, 5, 3, 2, 7, 6],
  [4, 1, 5, 3, 7, 2, 6],
  [4, 5, 1, 3, 7, 6, 2],
  [4, 5, 1, 7, 3, 2, 6],
  [4, 1, 5, 7, 3, 6, 2],
  [1, 4, 5, 7, 6, 3, 2],
  [1, 2, 3, 5, 4, 7, 6],
  [1, 5, 4, 2, 3, 7, 6],
  [5, 1, 4, 2, 7, 3, 6],
  [5, 4, 1, 7, 2, 3, 6],
  [5, 4, 1, 2, 7, 6, 3],
  [5, 1, 4, 7, 2, 6, 3],
  [1, 5, 4, 7, 6, 2, 3],
  [2, 1, 3, 5, 7, 4, 6],
  [2, 5, 7, 1, 3, 4, 6],
  [5, 2, 7, 1, 4, 3, 6],
  [5, 7, 2, 4, 1, 3, 6],
  [2, 5, 7, 4, 6, 1, 3],
  [5, 2, 7, 4, 1, 6, 3],
  [5, 7, 2, 1, 4, 6, 3],
  [2, 3, 1, 5, 7, 6, 4],
  [2, 5, 7, 3, 1, 6, 4],
  [5, 2, 7, 3, 6, 1, 4],
  [5, 7, 2, 3, 6, 4, 1],
  [5, 2, 7, 6, 3, 4, 1],
  [5, 7, 2, 6, 3, 1, 4],
  [2, 5, 7, 6, 4, 3, 1],
  [3, 1, 2, 4, 7, 5, 6],
  [3, 4, 7, 1, 2, 5, 6],
  [3, 4, 7, 5, 6, 1, 2],
  [4, 3, 7, 1, 5, 2, 6],
  [4, 3, 7, 5, 1, 6, 2],
  [4, 7, 3, 5, 1, 2, 6],
  [4, 7, 3, 1, 5, 6, 2],
  [3, 2, 1, 7, 4, 5, 6],
  [3, 7, 4, 2, 1, 5, 6],
  [3, 7, 4, 5, 6, 2, 1],
  [7, 3, 4, 2, 5, 1, 6],
  [7, 3, 4, 5, 2, 6, 1],
  [7, 4, 3, 2, 5, 6, 1],
  [7, 4, 3, 5, 2, 1, 6],
  [2, 3, 1, 7, 5, 4, 6],
  [2, 7, 5, 3, 1, 4, 6],
  [7, 2, 5, 3, 4, 1, 6],
  [7, 5, 2, 3, 4, 6, 1],
  [7, 2, 5, 4, 3, 6, 1],
  [7, 5, 2, 4, 3, 1, 6],
  [2, 7, 5, 4, 6, 3, 1],
  [2, 1, 3, 7, 5, 6, 4],
  [2, 7, 5, 1, 3, 6, 4],
  [7, 2, 5, 1, 6, 3, 4],
  [7, 5, 2, 6, 1, 3, 4],
  [2, 7, 5, 6, 4, 1, 3],
  [7, 2, 5, 6, 1, 4, 3],
  [7, 5, 2, 1, 6, 4, 3],
  [3, 2, 1, 4, 7, 6, 5],
  [3, 4, 7, 2, 1, 6, 5],
  [3, 4, 7, 6, 5, 2, 1],
  [4, 3, 7, 2, 6, 1, 5],
  [4, 3, 7, 6, 2, 5, 1],
  [4, 7, 3, 2, 6, 5, 1],
  [4, 7, 3, 6, 2, 1, 5],
  [3, 1, 2, 7, 4, 6, 5],
  [3, 7, 4, 1, 2, 6, 5],
  [3, 7, 4, 6, 5, 1, 2],
  [7, 3, 4, 1, 6, 2, 5],
  [7, 3, 4, 6, 1, 5, 2],
  [7, 4, 3, 6, 1, 2, 5],
  [7, 4, 3, 1, 6, 5, 2],
  [1, 3, 2, 7, 6, 4, 5],
  [1, 7, 6, 3, 2, 4, 5],
  [7, 1, 6, 3, 4, 2, 5],
  [7, 6, 1, 3, 4, 5, 2],
  [7, 6, 1, 4, 3, 2, 5],
  [7, 1, 6, 4, 3, 5, 2],
  [1, 7, 6, 4, 5, 3, 2],
  [1, 2, 3, 7, 6, 5, 4],
  [1, 7, 6, 2, 3, 5, 4],
  [7, 1, 6, 2, 5, 3, 4],
  [7, 6, 1, 5, 2, 3, 4],
  [7, 6, 1, 2, 5, 4, 3],
  [7, 1, 6, 5, 2, 4, 3],
  [1, 7, 6, 5, 4, 2, 3]
]

set_option maxRecDepth 200000 in
set_option maxHeartbeats 8000000 in
private theorem fanoAuts_eq_explicit : fanoAuts = explicitAuts168 := by
  decide

/-- **|Aut(Fano)| = 168.** -/
theorem fano_automorphism_group_card : fanoAuts.length = 168 := by
  rw [fanoAuts_eq_explicit]
  rfl

private theorem insertEverywhere_length (x : Nat) (ys : List Nat) :
    (insertEverywhere x ys).length = ys.length + 1 := by
  induction ys with
  | nil => rfl
  | cons y ys ih => simp [insertEverywhere, ih]

private theorem mem_insertEverywhere_length (x : Nat) (ys zs : List Nat)
    (h : zs ∈ insertEverywhere x ys) : zs.length = ys.length + 1 := by
  induction ys generalizing zs with
  | nil =>
    simp [insertEverywhere] at h
    subst h
    rfl
  | cons y ys ih =>
    simp [insertEverywhere] at h
    rcases h with rfl | ⟨w, hw, rfl⟩
    · rfl
    · simp [ih w hw]

private theorem mem_perms_length (xs zs : List Nat) (h : zs ∈ perms xs) :
    zs.length = xs.length := by
  induction xs generalizing zs with
  | nil =>
    simp [perms] at h
    subst h
    rfl
  | cons x xs ih =>
    simp only [perms, List.mem_flatMap] at h
    rcases h with ⟨p, hp, hzs⟩
    have h1 := mem_insertEverywhere_length x p zs hzs
    have h2 := ih p hp
    rw [h1, h2]
    rfl

private def natFact : Nat → Nat
  | 0 => 1
  | n + 1 => (n + 1) * natFact n

private theorem flatMap_const_len (l : List (List Nat)) (x : Nat) (k : Nat)
    (hk : ∀ p ∈ l, p.length = k) :
    (l.flatMap (insertEverywhere x)).length = l.length * (k + 1) := by
  induction l with
  | nil => simp
  | cons p ps ih =>
    simp only [List.flatMap_cons, List.length_append, List.length_cons]
    have hp : p.length = k := hk p List.mem_cons_self
    have hps := ih (fun q hq => hk q (List.mem_cons_of_mem _ hq))
    rw [insertEverywhere_length, hp, hps, Nat.add_mul, Nat.one_mul, Nat.add_comm]

private theorem perms_length (xs : List Nat) : (perms xs).length = natFact xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [perms, List.length_cons, natFact]
    rw [flatMap_const_len (perms xs) x xs.length (fun p hp => mem_perms_length xs p hp), ih]
    exact Nat.mul_comm (natFact xs.length) (xs.length + 1)

/-- **|S₇| = 5040.** -/
theorem s7_card : allPerms7.length = 5040 := by
  unfold allPerms7
  rw [perms_length]
  decide

/-- Compose two length-7 1-indexed permutations: `(σ ∘ τ)(i) = σ(τ(i))`. -/
def composePerm (σ τ : List Nat) : List Nat :=
  τ.map (fun v => σ.getD (v - 1) 0)

/-- Lex-minimum canonical representative of the left coset `σ · H`, where
    `H = Aut(Fano)`. Two permutations share a `cosetRep` iff they lie in
    the same left coset. -/
def cosetRep (σ : List Nat) : List Nat :=
  fanoAuts.foldl (fun acc h =>
    let p := composePerm σ h
    if p < acc then p else acc) σ

/-- Deduplicate a list. Structurally recursive on the tail; keeps the
    last occurrence of each element, which is sufficient for counting. -/
def dedup : List (List Nat) → List (List Nat)
  | []      => []
  | x :: xs => if xs.contains x then dedup xs else x :: dedup xs

/-- One representative per left coset of `Aut(Fano)` in `S₇`, in the order
    produced by `allPerms7`. Agrees with
    `scripts/research/ossm_168_dryrun/fano_orbits.py::coset_representatives_S7_mod_Aut`
    modulo the choice of representative per coset. -/
def cosetReps : List (List Nat) := dedup (allPerms7.map cosetRep)

private def idx1 (v : Nat) : List Nat → Nat
  | [x0, x1, x2, x3, x4, x5, x6] =>
    if v == x0 then 1 else if v == x1 then 2 else if v == x2 then 3
    else if v == x3 then 4 else if v == x4 then 5 else if v == x5 then 6
    else if v == x6 then 7 else 0
  | _ => 0

private def isPerm7 (σ : List Nat) : Bool :=
  σ.length == 7 &&
  ([1,2,3,4,5,6,7].all (fun v => let p := idx1 v σ; 1 ≤ p && p ≤ 7 && σ.getD (p - 1) 0 == v)) &&
  ([0,1,2,3,4,5,6].all (fun i => let v := σ.getD i 0; 1 ≤ v && v ≤ 7 && idx1 v σ == i + 1))

private def fastTable : List (List (List (List Nat))) := [[[[], [], [], [], [], [], []], [[], [], [], [1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 5, 4, 7, 6], [1, 2, 3, 6, 7, 4, 5], [1, 2, 3, 7, 6, 5, 4]], [[], [], [], [1, 3, 2, 4, 5, 7, 6], [1, 3, 2, 5, 4, 6, 7], [1, 3, 2, 6, 7, 5, 4], [1, 3, 2, 7, 6, 4, 5]], [[], [1, 4, 5, 2, 3, 6, 7], [1, 4, 5, 3, 2, 7, 6], [], [], [1, 4, 5, 6, 7, 2, 3], [1, 4, 5, 7, 6, 3, 2]], [[], [1, 5, 4, 2, 3, 7, 6], [1, 5, 4, 3, 2, 6, 7], [], [], [1, 5, 4, 6, 7, 3, 2], [1, 5, 4, 7, 6, 2, 3]], [[], [1, 6, 7, 2, 3, 4, 5], [1, 6, 7, 3, 2, 5, 4], [1, 6, 7, 4, 5, 2, 3], [1, 6, 7, 5, 4, 3, 2], [], []], [[], [1, 7, 6, 2, 3, 5, 4], [1, 7, 6, 3, 2, 4, 5], [1, 7, 6, 4, 5, 3, 2], [1, 7, 6, 5, 4, 2, 3], [], []]], [[[], [], [], [2, 1, 3, 4, 6, 5, 7], [2, 1, 3, 5, 7, 4, 6], [2, 1, 3, 6, 4, 7, 5], [2, 1, 3, 7, 5, 6, 4]], [[], [], [], [], [], [], []], [[], [], [], [2, 3, 1, 4, 6, 7, 5], [2, 3, 1, 5, 7, 6, 4], [2, 3, 1, 6, 4, 5, 7], [2, 3, 1, 7, 5, 4, 6]], [[2, 4, 6, 1, 3, 5, 7], [], [2, 4, 6, 3, 1, 7, 5], [], [2, 4, 6, 5, 7, 1, 3], [], [2, 4, 6, 7, 5, 3, 1]], [[2, 5, 7, 1, 3, 4, 6], [], [2, 5, 7, 3, 1, 6, 4], [2, 5, 7, 4, 6, 1, 3], [], [2, 5, 7, 6, 4, 3, 1], []], [[2, 6, 4, 1, 3, 7, 5], [], [2, 6, 4, 3, 1, 5, 7], [], [2, 6, 4, 5, 7, 3, 1], [], [2, 6, 4, 7, 5, 1, 3]], [[2, 7, 5, 1, 3, 6, 4], [], [2, 7, 5, 3, 1, 4, 6], [2, 7, 5, 4, 6, 3, 1], [], [2, 7, 5, 6, 4, 1, 3], []]], [[[], [], [], [3, 1, 2, 4, 7, 5, 6], [3, 1, 2, 5, 6, 4, 7], [3, 1, 2, 6, 5, 7, 4], [3, 1, 2, 7, 4, 6, 5]], [[], [], [], [3, 2, 1, 4, 7, 6, 5], [3, 2, 1, 5, 6, 7, 4], [3, 2, 1, 6, 5, 4, 7], [3, 2, 1, 7, 4, 5, 6]], [[], [], [], [], [], [], []], [[3, 4, 7, 1, 2, 5, 6], [3, 4, 7, 2, 1, 6, 5], [], [], [3, 4, 7, 5, 6, 1, 2], [3, 4, 7, 6, 5, 2, 1], []], [[3, 5, 6, 1, 2, 4, 7], [3, 5, 6, 2, 1, 7, 4], [], [3, 5, 6, 4, 7, 1, 2], [], [], [3, 5, 6, 7, 4, 2, 1]], [[3, 6, 5, 1, 2, 7, 4], [3, 6, 5, 2, 1, 4, 7], [], [3, 6, 5, 4, 7, 2, 1], [], [], [3, 6, 5, 7, 4, 1, 2]], [[3, 7, 4, 1, 2, 6, 5], [3, 7, 4, 2, 1, 5, 6], [], [], [3, 7, 4, 5, 6, 2, 1], [3, 7, 4, 6, 5, 1, 2], []]], [[[], [4, 1, 5, 2, 6, 3, 7], [4, 1, 5, 3, 7, 2, 6], [], [], [4, 1, 5, 6, 2, 7, 3], [4, 1, 5, 7, 3, 6, 2]], [[4, 2, 6, 1, 5, 3, 7], [], [4, 2, 6, 3, 7, 1, 5], [], [4, 2, 6, 5, 1, 7, 3], [], [4, 2, 6, 7, 3, 5, 1]], [[4, 3, 7, 1, 5, 2, 6], [4, 3, 7, 2, 6, 1, 5], [], [], [4, 3, 7, 5, 1, 6, 2], [4, 3, 7, 6, 2, 5, 1], []], [[], [], [], [], [], [], []], [[], [4, 5, 1, 2, 6, 7, 3], [4, 5, 1, 3, 7, 6, 2], [], [], [4, 5, 1, 6, 2, 3, 7], [4, 5, 1, 7, 3, 2, 6]], [[4, 6, 2, 1, 5, 7, 3], [], [4, 6, 2, 3, 7, 5, 1], [], [4, 6, 2, 5, 1, 3, 7], [], [4, 6, 2, 7, 3, 1, 5]], [[4, 7, 3, 1, 5, 6, 2], [4, 7, 3, 2, 6, 5, 1], [], [], [4, 7, 3, 5, 1, 2, 6], [4, 7, 3, 6, 2, 1, 5], []]], [[[], [5, 1, 4, 2, 7, 3, 6], [5, 1, 4, 3, 6, 2, 7], [], [], [5, 1, 4, 6, 3, 7, 2], [5, 1, 4, 7, 2, 6, 3]], [[5, 2, 7, 1, 4, 3, 6], [], [5, 2, 7, 3, 6, 1, 4], [5, 2, 7, 4, 1, 6, 3], [], [5, 2, 7, 6, 3, 4, 1], []], [[5, 3, 6, 1, 4, 2, 7], [5, 3, 6, 2, 7, 1, 4], [], [5, 3, 6, 4, 1, 7, 2], [], [], [5, 3, 6, 7, 2, 4, 1]], [[], [5, 4, 1, 2, 7, 6, 3], [5, 4, 1, 3, 6, 7, 2], [], [], [5, 4, 1, 6, 3, 2, 7], [5, 4, 1, 7, 2, 3, 6]], [[], [], [], [], [], [], []], [[5, 6, 3, 1, 4, 7, 2], [5, 6, 3, 2, 7, 4, 1], [], [5, 6, 3, 4, 1, 2, 7], [], [], [5, 6, 3, 7, 2, 1, 4]], [[5, 7, 2, 1, 4, 6, 3], [], [5, 7, 2, 3, 6, 4, 1], [5, 7, 2, 4, 1, 3, 6], [], [5, 7, 2, 6, 3, 1, 4], []]], [[[], [6, 1, 7, 2, 4, 3, 5], [6, 1, 7, 3, 5, 2, 4], [6, 1, 7, 4, 2, 5, 3], [6, 1, 7, 5, 3, 4, 2], [], []], [[6, 2, 4, 1, 7, 3, 5], [], [6, 2, 4, 3, 5, 1, 7], [], [6, 2, 4, 5, 3, 7, 1], [], [6, 2, 4, 7, 1, 5, 3]], [[6, 3, 5, 1, 7, 2, 4], [6, 3, 5, 2, 4, 1, 7], [], [6, 3, 5, 4, 2, 7, 1], [], [], [6, 3, 5, 7, 1, 4, 2]], [[6, 4, 2, 1, 7, 5, 3], [], [6, 4, 2, 3, 5, 7, 1], [], [6, 4, 2, 5, 3, 1, 7], [], [6, 4, 2, 7, 1, 3, 5]], [[6, 5, 3, 1, 7, 4, 2], [6, 5, 3, 2, 4, 7, 1], [], [6, 5, 3, 4, 2, 1, 7], [], [], [6, 5, 3, 7, 1, 2, 4]], [[], [], [], [], [], [], []], [[], [6, 7, 1, 2, 4, 5, 3], [6, 7, 1, 3, 5, 4, 2], [6, 7, 1, 4, 2, 3, 5], [6, 7, 1, 5, 3, 2, 4], [], []]], [[[], [7, 1, 6, 2, 5, 3, 4], [7, 1, 6, 3, 4, 2, 5], [7, 1, 6, 4, 3, 5, 2], [7, 1, 6, 5, 2, 4, 3], [], []], [[7, 2, 5, 1, 6, 3, 4], [], [7, 2, 5, 3, 4, 1, 6], [7, 2, 5, 4, 3, 6, 1], [], [7, 2, 5, 6, 1, 4, 3], []], [[7, 3, 4, 1, 6, 2, 5], [7, 3, 4, 2, 5, 1, 6], [], [], [7, 3, 4, 5, 2, 6, 1], [7, 3, 4, 6, 1, 5, 2], []], [[7, 4, 3, 1, 6, 5, 2], [7, 4, 3, 2, 5, 6, 1], [], [], [7, 4, 3, 5, 2, 1, 6], [7, 4, 3, 6, 1, 2, 5], []], [[7, 5, 2, 1, 6, 4, 3], [], [7, 5, 2, 3, 4, 6, 1], [7, 5, 2, 4, 3, 1, 6], [], [7, 5, 2, 6, 1, 3, 4], []], [[], [7, 6, 1, 2, 5, 4, 3], [7, 6, 1, 3, 4, 5, 2], [7, 6, 1, 4, 3, 2, 5], [7, 6, 1, 5, 2, 3, 4], [], []], [[], [], [], [], [], [], []]]]

private def fastAut (u1 u2 u4 : Nat) : List Nat :=
  ((fastTable.getD (u1 - 1) []).getD (u2 - 1) []).getD (u4 - 1) []

private def fastAutOf (σ : List Nat) : List Nat :=
  let u1 := idx1 1 σ
  let u2 := idx1 2 σ
  let u3 := Nat.xor u1 u2
  let c3 := σ.getD (u3 - 1) 0
  let m4 := if c3 == 3 then 4 else 3
  let u4 := idx1 m4 σ
  fastAut u1 u2 u4

private def fastCosetRep (σ : List Nat) : List Nat := composePerm σ (fastAutOf σ)

private def explicitReps30 : List (List Nat) := [
  [1, 2, 3, 4, 5, 6, 7],
  [1, 2, 3, 4, 5, 7, 6],
  [1, 2, 3, 4, 6, 5, 7],
  [1, 2, 3, 4, 6, 7, 5],
  [1, 2, 3, 4, 7, 5, 6],
  [1, 2, 3, 4, 7, 6, 5],
  [1, 2, 4, 3, 5, 6, 7],
  [1, 2, 4, 3, 5, 7, 6],
  [1, 2, 4, 3, 6, 5, 7],
  [1, 2, 4, 3, 6, 7, 5],
  [1, 2, 4, 3, 7, 5, 6],
  [1, 2, 4, 3, 7, 6, 5],
  [1, 2, 5, 3, 4, 6, 7],
  [1, 2, 5, 3, 4, 7, 6],
  [1, 2, 5, 3, 6, 4, 7],
  [1, 2, 5, 3, 6, 7, 4],
  [1, 2, 5, 3, 7, 4, 6],
  [1, 2, 5, 3, 7, 6, 4],
  [1, 2, 6, 3, 4, 5, 7],
  [1, 2, 6, 3, 4, 7, 5],
  [1, 2, 6, 3, 5, 4, 7],
  [1, 2, 6, 3, 5, 7, 4],
  [1, 2, 6, 3, 7, 4, 5],
  [1, 2, 6, 3, 7, 5, 4],
  [1, 2, 7, 3, 4, 5, 6],
  [1, 2, 7, 3, 4, 6, 5],
  [1, 2, 7, 3, 5, 4, 6],
  [1, 2, 7, 3, 5, 6, 4],
  [1, 2, 7, 3, 6, 4, 5],
  [1, 2, 7, 3, 6, 5, 4]
]

private def repCodes30 : List (Nat × Nat × Nat × Nat × Nat × Nat) :=
  [(0,0,0,0,0,0), (0,0,0,0,0,1), (0,0,0,0,1,0), (0,0,0,0,2,0), (0,0,0,0,1,1), (0,0,0,0,2,1), (0,0,1,0,0,0), (0,0,1,0,0,1), (0,0,1,0,1,0), (0,0,1,0,2,0), (0,0,1,0,1,1), (0,0,1,0,2,1), (0,0,1,1,0,0), (0,0,1,1,0,1), (0,0,1,2,0,0), (0,0,1,3,0,0), (0,0,1,2,0,1), (0,0,1,3,0,1), (0,0,1,1,1,0), (0,0,1,1,2,0), (0,0,1,2,1,0), (0,0,1,3,1,0), (0,0,1,2,2,0), (0,0,1,3,2,0), (0,0,1,1,1,1), (0,0,1,1,2,1), (0,0,1,2,1,1), (0,0,1,3,1,1), (0,0,1,2,2,1), (0,0,1,3,2,1)]

private def insertAt (k x : Nat) (ys : List Nat) : List Nat :=
  match k, ys with
  | 0, ys => x :: ys
  | k + 1, y :: ys => y :: insertAt k x ys
  | _ + 1, [] => [x]

private theorem insertAt_mem_insertEverywhere (k x : Nat) (ys : List Nat) (hk : k ≤ ys.length) :
    insertAt k x ys ∈ insertEverywhere x ys := by
  induction k generalizing ys with
  | zero =>
    cases ys <;> simp [insertAt, insertEverywhere]
  | succ k ih =>
    cases ys with
    | nil => simp at hk
    | cons y ys =>
      simp only [List.length_cons] at hk
      simp only [insertAt, insertEverywhere, List.mem_cons, List.mem_map]
      right
      exact ⟨insertAt k x ys, ih ys (by omega), rfl⟩

private def buildFromCode (c : Nat × Nat × Nat × Nat × Nat × Nat) : List Nat :=
  let (c1, c2, c3, c4, c5, c6) := c
  insertAt c1 1 (insertAt c2 2 (insertAt c3 3 (insertAt c4 4 (insertAt c5 5 (insertAt c6 6 [7])))))

private theorem insertAt_length (k x : Nat) (ys : List Nat) (hk : k ≤ ys.length) :
    (insertAt k x ys).length = ys.length + 1 := by
  induction k generalizing ys with
  | zero => cases ys <;> rfl
  | succ k ih =>
    cases ys with
    | nil => simp at hk
    | cons y ys =>
      simp only [List.length_cons] at hk
      simp [insertAt, ih ys (by omega)]

private theorem mem_perms_cons {x : Nat} {xs p r : List Nat}
    (hp : p ∈ perms xs) (hr : r ∈ insertEverywhere x p) : r ∈ perms (x :: xs) :=
  List.mem_flatMap.mpr ⟨p, hp, hr⟩

private theorem buildFromCode_mem_allPerms7 (c : Nat × Nat × Nat × Nat × Nat × Nat)
    (h1 : c.1 ≤ 6) (h2 : c.2.1 ≤ 5) (h3 : c.2.2.1 ≤ 4)
    (h4 : c.2.2.2.1 ≤ 3) (h5 : c.2.2.2.2.1 ≤ 2) (h6 : c.2.2.2.2.2 ≤ 1) :
    buildFromCode c ∈ allPerms7 := by
  rcases c with ⟨c1, c2, c3, c4, c5, c6⟩
  dsimp at h1 h2 h3 h4 h5 h6
  have p7 : [7] ∈ perms [7] := by decide
  have l7 : ([7] : List Nat).length = 1 := rfl
  have p6 : insertAt c6 6 [7] ∈ perms [6,7] :=
    mem_perms_cons p7 (insertAt_mem_insertEverywhere c6 6 [7] (by rw [l7]; exact h6))
  have l6 : (insertAt c6 6 [7]).length = 2 := by
    rw [insertAt_length _ _ _ (by rw [l7]; exact h6), l7]
  have p5 : insertAt c5 5 (insertAt c6 6 [7]) ∈ perms [5,6,7] :=
    mem_perms_cons p6 (insertAt_mem_insertEverywhere c5 5 _ (by rw [l6]; exact h5))
  have l5 : (insertAt c5 5 (insertAt c6 6 [7])).length = 3 := by
    rw [insertAt_length _ _ _ (by rw [l6]; exact h5), l6]
  have p4 : insertAt c4 4 (insertAt c5 5 (insertAt c6 6 [7])) ∈ perms [4,5,6,7] :=
    mem_perms_cons p5 (insertAt_mem_insertEverywhere c4 4 _ (by rw [l5]; exact h4))
  have l4 : (insertAt c4 4 (insertAt c5 5 (insertAt c6 6 [7]))).length = 4 := by
    rw [insertAt_length _ _ _ (by rw [l5]; exact h4), l5]
  have p3 : insertAt c3 3 (insertAt c4 4 (insertAt c5 5 (insertAt c6 6 [7]))) ∈ perms [3,4,5,6,7] :=
    mem_perms_cons p4 (insertAt_mem_insertEverywhere c3 3 _ (by rw [l4]; exact h3))
  have l3 : (insertAt c3 3 (insertAt c4 4 (insertAt c5 5 (insertAt c6 6 [7])))).length = 5 := by
    rw [insertAt_length _ _ _ (by rw [l4]; exact h3), l4]
  have p2 : insertAt c2 2 (insertAt c3 3 (insertAt c4 4 (insertAt c5 5 (insertAt c6 6 [7])))) ∈ perms [2,3,4,5,6,7] :=
    mem_perms_cons p3 (insertAt_mem_insertEverywhere c2 2 _ (by rw [l3]; exact h2))
  have l2 : (insertAt c2 2 (insertAt c3 3 (insertAt c4 4 (insertAt c5 5 (insertAt c6 6 [7]))))).length = 6 := by
    rw [insertAt_length _ _ _ (by rw [l3]; exact h2), l3]
  show insertAt c1 1 _ ∈ perms [1,2,3,4,5,6,7]
  exact mem_perms_cons p2 (insertAt_mem_insertEverywhere c1 1 _ (by rw [l2]; exact h1))

set_option maxRecDepth 200000 in
set_option maxHeartbeats 8000000 in
private theorem allPerms7_single_pass :
    allPerms7.all (fun σ =>
      isPerm7 σ &&
      explicitReps30.contains (fastCosetRep σ)) = true := by
  decide

private theorem composePerm_id7 (σ : List Nat) (h : σ.length = 7) :
    composePerm σ [1,2,3,4,5,6,7] = σ := by
  rcases σ with _ | ⟨x0, _ | ⟨x1, _ | ⟨x2, _ | ⟨x3, _ | ⟨x4, _ | ⟨x5, _ | ⟨x6, _ | rest⟩⟩⟩⟩⟩⟩⟩ <;>
    first | (simp only [List.length_nil, List.length_cons] at h; omega) | rfl

private theorem chk_explicitAuts168 :
    explicitAuts168.all (fun h =>
      isPerm7 h &&
      h.getD 2 0 == Nat.xor (h.getD 0 0) (h.getD 1 0) &&
      fastAut (h.getD 0 0) (h.getD 1 0) (h.getD 3 0) == h) = true := by
  decide

private theorem chk_id_mem_explicit : [1,2,3,4,5,6,7] ∈ explicitAuts168 := by decide

private theorem chk_fastAut_triples :
    (List.range 8).all (fun u1 =>
      (List.range 8).all (fun u2 =>
        (List.range 8).all (fun u4 =>
          let ok := 1 ≤ u1 && u1 ≤ 7 && 1 ≤ u2 && u2 ≤ 7 && 1 ≤ u4 && u4 ≤ 7 &&
                    u1 != u2 && u4 != u1 && u4 != u2 && u4 != Nat.xor u1 u2
          if ok then
            let h := fastAut u1 u2 u4
            explicitAuts168.contains h && h.getD 0 0 == u1 && h.getD 1 0 == u2 && h.getD 3 0 == u4
          else true))) = true := by
  decide

private theorem chk_xor :
    (List.range 8).all (fun a =>
      (List.range 8).all (fun b =>
        if 1 ≤ a && a ≤ 7 && 1 ≤ b && b ≤ 7 && a != b then
          let c := Nat.xor a b
          1 ≤ c && c ≤ 7 && c != a && c != b
        else true)) = true := by
  decide

private theorem chk_reps_codes :
    repCodes30.all (fun c =>
      c.1 ≤ 6 && c.2.1 ≤ 5 && c.2.2.1 ≤ 4 && c.2.2.2.1 ≤ 3 && c.2.2.2.2.1 ≤ 2 && c.2.2.2.2.2 ≤ 1) = true ∧
    repCodes30.map buildFromCode = explicitReps30 ∧
    explicitReps30.all (fun r => fastCosetRep r == r) = true ∧
    explicitReps30.Nodup := by
  refine ⟨by decide, by decide, by decide, by decide⟩

-- Lexicographic ordering helpers for `List Nat`
private theorem list_lt_irrefl (a : List Nat) : ¬ (a < a) := by
  change ¬ List.Lex (· < ·) a a
  induction a with
  | nil => intro h; cases h
  | cons x xs ih =>
    intro h
    cases h with
    | rel hlt => exact Nat.lt_irrefl x hlt
    | cons hrest => exact ih hrest

private theorem list_lt_asymm {a b : List Nat} (hab : a < b) : ¬ (b < a) := by
  change List.Lex (· < ·) a b at hab
  change ¬ List.Lex (· < ·) b a
  induction hab with
  | nil => intro h; cases h
  | rel hlt =>
    intro hba
    cases hba with
    | rel hlt2 => exact Nat.lt_asymm hlt hlt2
    | cons _ => exact Nat.lt_irrefl _ hlt
  | @cons _ _ _ _ ih =>
    intro hba
    cases hba with
    | rel hlt => exact Nat.lt_irrefl _ hlt
    | cons hrest => exact ih hrest

-- Foldl minimum helpers
private theorem foldl_min_eq_self (m : List Nat) (f : List Nat → List Nat)
    (hs : List (List Nat)) (hle : ∀ x ∈ hs, m = f x ∨ m < f x) :
    hs.foldl (fun acc x => let p := f x; if p < acc then p else acc) m = m := by
  induction hs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons]
    have hx : ¬ (f x < m) := by
      rcases hle x List.mem_cons_self with hm | hlt
      · rw [← hm]; exact list_lt_irrefl m
      · exact list_lt_asymm hlt
    simp only [if_neg hx]
    exact ih (fun y hy => hle y (List.mem_cons_of_mem _ hy))

private theorem foldl_min_eq_of_mem (m : List Nat) (f : List Nat → List Nat)
    (hs : List (List Nat)) (hstar : List Nat) (hmem : hstar ∈ hs) (hfstar : f hstar = m)
    (hle : ∀ x ∈ hs, m = f x ∨ m < f x)
    (acc : List Nat) (hacc : m = acc ∨ m < acc) :
    hs.foldl (fun acc x => let p := f x; if p < acc then p else acc) acc = m := by
  induction hs generalizing acc with
  | nil => simp at hmem
  | cons x xs ih =>
    simp only [List.foldl_cons]
    have hxs : ∀ y ∈ xs, m = f y ∨ m < f y := fun y hy => hle y (List.mem_cons_of_mem _ hy)
    rcases List.mem_cons.mp hmem with rfl | hmem_xs
    · rw [hfstar]
      rcases hacc with rfl | hlt
      · simp only [list_lt_irrefl, ↓reduceIte]
        exact foldl_min_eq_self m f xs hxs
      · simp only [hlt, ↓reduceIte]
        exact foldl_min_eq_self m f xs hxs
    · have hx : m = f x ∨ m < f x := hle x List.mem_cons_self
      have hnext : m = (if f x < acc then f x else acc) ∨ m < (if f x < acc then f x else acc) := by
        split <;> assumption
      exact ih hmem_xs hxs _ hnext

-- List Nat extraction & `isPerm7` elimination lemmas
private theorem getD_list7 (l : List Nat) (hl : l.length = 7) :
    l = [l.getD 0 0, l.getD 1 0, l.getD 2 0, l.getD 3 0, l.getD 4 0, l.getD 5 0, l.getD 6 0] := by
  rcases l with _ | ⟨x0, _ | ⟨x1, _ | ⟨x2, _ | ⟨x3, _ | ⟨x4, _ | ⟨x5, _ | ⟨x6, _ | rest⟩⟩⟩⟩⟩⟩⟩ <;>
    first | (simp only [List.length_nil, List.length_cons] at hl; omega) | rfl

private theorem composePerm_length (σ τ : List Nat) (ht : τ.length = 7) :
    (composePerm σ τ).length = 7 := by
  simp [composePerm, ht]

private theorem composePerm_getD (σ τ : List Nat) (i : Nat) (hi : i < 7) (ht : τ.length = 7) :
    (composePerm σ τ).getD i 0 = σ.getD (τ.getD i 0 - 1) 0 := by
  rcases τ with _ | ⟨t0, _ | ⟨t1, _ | ⟨t2, _ | ⟨t3, _ | ⟨t4, _ | ⟨t5, _ | ⟨t6, _ | rest⟩⟩⟩⟩⟩⟩⟩ <;>
    first | (simp only [List.length_nil, List.length_cons] at ht; omega) |
      (rcases i with _ | _ | _ | _ | _ | _ | _ | i <;> first | omega | rfl)

private theorem lex_of_prefix4 (a b : List Nat) (ha : a.length = 7) (hb : b.length = 7)
    (hcmp :
      a.getD 0 0 < b.getD 0 0 ∨
      (a.getD 0 0 = b.getD 0 0 ∧ a.getD 1 0 < b.getD 1 0) ∨
      (a.getD 0 0 = b.getD 0 0 ∧ a.getD 1 0 = b.getD 1 0 ∧ a.getD 2 0 = b.getD 2 0 ∧ a.getD 3 0 < b.getD 3 0) ∨
      a = b) :
    a = b ∨ a < b := by
  rcases hcmp with h0 | ⟨e0, h1⟩ | ⟨e0, e1, e2, h3⟩ | rfl
  · right
    rw [getD_list7 a ha, getD_list7 b hb]
    exact List.Lex.rel h0
  · right
    rw [getD_list7 a ha, getD_list7 b hb, e0]
    exact List.Lex.cons (List.Lex.rel h1)
  · right
    rw [getD_list7 a ha, getD_list7 b hb, e0, e1, e2]
    exact List.Lex.cons (List.Lex.cons (List.Lex.cons (List.Lex.rel h3)))
  · left; rfl

private theorem isPerm7_props (σ : List Nat) (hσ : isPerm7 σ = true) :
    σ.length = 7 ∧
    (∀ v, 1 ≤ v → v ≤ 7 → 1 ≤ idx1 v σ ∧ idx1 v σ ≤ 7 ∧ σ.getD (idx1 v σ - 1) 0 = v) ∧
    (∀ i, i < 7 → 1 ≤ σ.getD i 0 ∧ σ.getD i 0 ≤ 7 ∧ idx1 (σ.getD i 0) σ = i + 1) := by
  simp only [isPerm7, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, List.all_eq_true,
    List.mem_cons, List.not_mem_nil, or_false] at hσ
  rcases hσ with ⟨⟨hlen, hv⟩, hi⟩
  refine ⟨hlen, ?_, ?_⟩
  · intro v h1 h7
    rcases (by omega : v = 1 ∨ v = 2 ∨ v = 3 ∨ v = 4 ∨ v = 5 ∨ v = 6 ∨ v = 7) with
      rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      simp_all only [or_self, true_or, or_true, and_true, true_and, ↓reduceIte] <;>
      exact ⟨by omega, by omega, by assumption⟩
  · intro i hi7
    rcases (by omega : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 ∨ i = 6) with
      rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · have h := hi 0 (by simp); exact ⟨h.1.1, h.1.2, h.2⟩
    · have h := hi 1 (by simp); exact ⟨h.1.1, h.1.2, h.2⟩
    · have h := hi 2 (by simp); exact ⟨h.1.1, h.1.2, h.2⟩
    · have h := hi 3 (by simp); exact ⟨h.1.1, h.1.2, h.2⟩
    · have h := hi 4 (by simp); exact ⟨h.1.1, h.1.2, h.2⟩
    · have h := hi 5 (by simp); exact ⟨h.1.1, h.1.2, h.2⟩
    · have h := hi 6 (by simp); exact ⟨h.1.1, h.1.2, h.2⟩

private theorem isPerm7_inj (σ : List Nat) (hσ : isPerm7 σ = true) {i j : Nat}
    (hi : i < 7) (hj : j < 7) (heq : σ.getD i 0 = σ.getD j 0) : i = j := by
  have ⟨_, _, hinv⟩ := isPerm7_props σ hσ
  have hi' := (hinv i hi).2.2
  have hj' := (hinv j hj).2.2
  rw [heq] at hi'
  omega

private theorem xor_bounds {a b : Nat} (ha1 : 1 ≤ a) (ha7 : a ≤ 7) (hb1 : 1 ≤ b) (hb7 : b ≤ 7) (hne : a ≠ b) :
    1 ≤ Nat.xor a b ∧ Nat.xor a b ≤ 7 ∧ Nat.xor a b ≠ a ∧ Nat.xor a b ≠ b := by
  have hx := chk_xor
  simp only [List.all_eq_true, List.mem_range] at hx
  have h := hx a (by omega) b (by omega)
  have hcond : (1 ≤ a && a ≤ 7 && 1 ≤ b && b ≤ 7 && a != b) = true := by
    simp [ha1, ha7, hb1, hb7, hne]
  rw [if_pos hcond] at h
  simp only [Bool.and_eq_true, decide_eq_true_eq, bne_iff_ne] at h
  exact ⟨h.1.1.1, h.1.1.2, h.1.2, h.2⟩

private theorem fastAut_props {u1 u2 u4 : Nat}
    (hu1 : 1 ≤ u1 ∧ u1 ≤ 7) (hu2 : 1 ≤ u2 ∧ u2 ≤ 7) (hu4 : 1 ≤ u4 ∧ u4 ≤ 7)
    (h12 : u1 ≠ u2) (h41 : u4 ≠ u1) (h42 : u4 ≠ u2) (h43 : u4 ≠ Nat.xor u1 u2) :
    fastAut u1 u2 u4 ∈ explicitAuts168 ∧
    (fastAut u1 u2 u4).getD 0 0 = u1 ∧
    (fastAut u1 u2 u4).getD 1 0 = u2 ∧
    (fastAut u1 u2 u4).getD 3 0 = u4 := by
  have hx := chk_fastAut_triples
  simp only [List.all_eq_true, List.mem_range] at hx
  have h := hx u1 (by omega) u2 (by omega) u4 (by omega)
  have hok : (1 ≤ u1 && u1 ≤ 7 && 1 ≤ u2 && u2 ≤ 7 && 1 ≤ u4 && u4 ≤ 7 &&
              u1 != u2 && u4 != u1 && u4 != u2 && u4 != Nat.xor u1 u2) = true := by
    simp only [Bool.and_eq_true, decide_eq_true_eq, bne_iff_ne]
    exact ⟨⟨⟨⟨⟨⟨⟨⟨⟨hu1.1, hu1.2⟩, hu2.1⟩, hu2.2⟩, hu4.1⟩, hu4.2⟩, h12⟩, h41⟩, h42⟩, h43⟩
  rw [if_pos hok] at h
  simp only [Bool.and_eq_true, List.contains_eq_mem, decide_eq_true_eq, beq_iff_eq] at h
  exact ⟨h.1.1.1, h.1.1.2, h.1.2, h.2⟩

private theorem explicitAut_props (h : List Nat) (hm : h ∈ explicitAuts168) :
    isPerm7 h = true ∧
    h.getD 2 0 = Nat.xor (h.getD 0 0) (h.getD 1 0) ∧
    fastAut (h.getD 0 0) (h.getD 1 0) (h.getD 3 0) = h := by
  have hx := chk_explicitAuts168
  simp only [List.all_eq_true, Bool.and_eq_true, beq_iff_eq] at hx
  have res := hx h hm
  exact ⟨res.1.1, res.1.2, res.2⟩

private theorem pred_lt7 {k : Nat} (h1 : 1 ≤ k) (h7 : k ≤ 7) : k - 1 < 7 := by omega

private theorem pred_eq_imp {a b : Nat} (ha : 1 ≤ a) (hb : 1 ≤ b) (h : a - 1 = b - 1) : a = b := by
  omega

private theorem nat_gt_1 {x : Nat} (h1 : 1 ≤ x) (h7 : x ≤ 7) (hne : x ≠ 1) : 1 < x := by omega

private theorem nat_gt_2 {x : Nat} (h1 : 1 ≤ x) (h7 : x ≤ 7) (hn1 : x ≠ 1) (hn2 : x ≠ 2) : 2 < x := by
  omega

private theorem nat_min4_lt {c3 x : Nat}
    (hx1 : 1 ≤ x) (hx7 : x ≤ 7) (hne1 : x ≠ 1) (hne2 : x ≠ 2) (hne3 : x ≠ c3)
    (hnem : x ≠ (if c3 == 3 then 4 else 3)) :
    (if c3 == 3 then 4 else 3) < x := by
  by_cases h3 : c3 = 3 <;> simp_all <;> omega

private theorem fastCosetRep_le (σ : List Nat) (hσ : isPerm7 σ = true)
    (h : List Nat) (hm : h ∈ explicitAuts168) :
    fastCosetRep σ = composePerm σ h ∨ fastCosetRep σ < composePerm σ h := by
  have ⟨hσLen, hσIdx, hσVal⟩ := isPerm7_props σ hσ
  have ⟨hhPerm, hhXor, hhFast⟩ := explicitAut_props h hm
  have ⟨hhLen, _, hhVal⟩ := isPerm7_props h hhPerm
  let u1 := idx1 1 σ
  let u2 := idx1 2 σ
  let u3 := Nat.xor u1 u2
  let c3 := σ.getD (u3 - 1) 0
  let m4 := if c3 == 3 then 4 else 3
  let u4 := idx1 m4 σ
  have hu1 : 1 ≤ u1 ∧ u1 ≤ 7 ∧ σ.getD (u1 - 1) 0 = 1 := hσIdx 1 (by omega) (by omega)
  have hu2 : 1 ≤ u2 ∧ u2 ≤ 7 ∧ σ.getD (u2 - 1) 0 = 2 := hσIdx 2 (by omega) (by omega)
  have h12 : u1 ≠ u2 := by
    intro heq
    have hs : σ.getD (u1 - 1) 0 = σ.getD (u2 - 1) 0 := by rw [heq]
    rw [hu1.2.2, hu2.2.2] at hs
    omega
  have hu3 : 1 ≤ u3 ∧ u3 ≤ 7 ∧ u3 ≠ u1 ∧ u3 ≠ u2 :=
    xor_bounds hu1.1 hu1.2.1 hu2.1 hu2.2.1 h12
  have hc3b : 1 ≤ c3 ∧ c3 ≤ 7 ∧ idx1 c3 σ = (u3 - 1) + 1 :=
    hσVal (u3 - 1) (by omega)
  have hc3_1 : c3 ≠ 1 := by
    intro heq
    have hidx := isPerm7_inj σ hσ (by omega) (by omega) (heq.trans hu1.2.2.symm)
    omega
  have hc3_2 : c3 ≠ 2 := by
    intro heq
    have hidx := isPerm7_inj σ hσ (by omega) (by omega) (heq.trans hu2.2.2.symm)
    omega
  have hm4_1 : 1 ≤ m4 := by dsimp [m4]; split <;> omega
  have hm4_7 : m4 ≤ 7 := by dsimp [m4]; split <;> omega
  have hm4_ne1 : m4 ≠ 1 := by dsimp [m4]; split <;> omega
  have hm4_ne2 : m4 ≠ 2 := by dsimp [m4]; split <;> omega
  have hm4_ne3 : m4 ≠ c3 := by
    dsimp [m4]; by_cases h3 : c3 = 3 <;> simp [h3] <;> omega
  have hu4 : 1 ≤ u4 ∧ u4 ≤ 7 ∧ σ.getD (u4 - 1) 0 = m4 := hσIdx m4 hm4_1 hm4_7
  have h41 : u4 ≠ u1 := fun heq => by
    have hv := hu4.2.2; rw [heq, hu1.2.2] at hv; exact hm4_ne1 hv.symm
  have h42 : u4 ≠ u2 := fun heq => by
    have hv := hu4.2.2; rw [heq, hu2.2.2] at hv; exact hm4_ne2 hv.symm
  have h43 : u4 ≠ u3 := fun heq => by
    have hv := hu4.2.2; rw [heq] at hv; exact hm4_ne3 hv.symm
  have ⟨hstarMem, hstar0, hstar1, hstar3⟩ :=
    fastAut_props ⟨hu1.1, hu1.2.1⟩ ⟨hu2.1, hu2.2.1⟩ ⟨hu4.1, hu4.2.1⟩ h12 h41 h42 h43
  have ⟨hstarPerm, hstarXor, _⟩ := explicitAut_props (fastAutOf σ) hstarMem
  have ⟨hstarLen, _, _⟩ := isPerm7_props (fastAutOf σ) hstarPerm
  let a := fastCosetRep σ
  let b := composePerm σ h
  have haLen : a.length = 7 := composePerm_length σ (fastAutOf σ) hstarLen
  have hbLen : b.length = 7 := composePerm_length σ h hhLen
  apply lex_of_prefix4 a b haLen hbLen
  have hstar0' : (fastAutOf σ).getD 0 0 = u1 := hstar0
  have hstar1' : (fastAutOf σ).getD 1 0 = u2 := hstar1
  have hstar3' : (fastAutOf σ).getD 3 0 = u4 := hstar3
  have ha0 : a.getD 0 0 = 1 := by
    dsimp [a, fastCosetRep]
    rw [composePerm_getD _ _ 0 (by omega) hstarLen, hstar0']; exact hu1.2.2
  have ha1 : a.getD 1 0 = 2 := by
    dsimp [a, fastCosetRep]
    rw [composePerm_getD _ _ 1 (by omega) hstarLen, hstar1']; exact hu2.2.2
  have ha2 : a.getD 2 0 = c3 := by
    dsimp [a, fastCosetRep]
    rw [composePerm_getD _ _ 2 (by omega) hstarLen, hstarXor, hstar0', hstar1']
  have ha3 : a.getD 3 0 = m4 := by
    dsimp [a, fastCosetRep]
    rw [composePerm_getD _ _ 3 (by omega) hstarLen, hstar3']; exact hu4.2.2
  have hb0_def : b.getD 0 0 = σ.getD (h.getD 0 0 - 1) 0 := composePerm_getD σ h 0 (by omega) hhLen
  have hb1_def : b.getD 1 0 = σ.getD (h.getD 1 0 - 1) 0 := composePerm_getD σ h 1 (by omega) hhLen
  have hb2_def : b.getD 2 0 = σ.getD (h.getD 2 0 - 1) 0 := composePerm_getD σ h 2 (by omega) hhLen
  have hb3_def : b.getD 3 0 = σ.getD (h.getD 3 0 - 1) 0 := composePerm_getD σ h 3 (by omega) hhLen
  have hh0 : 1 ≤ h.getD 0 0 ∧ h.getD 0 0 ≤ 7 ∧ idx1 (h.getD 0 0) h = 1 := hhVal 0 (by omega)
  have hh1 : 1 ≤ h.getD 1 0 ∧ h.getD 1 0 ≤ 7 ∧ idx1 (h.getD 1 0) h = 2 := hhVal 1 (by omega)
  have hh2 : 1 ≤ h.getD 2 0 ∧ h.getD 2 0 ≤ 7 ∧ idx1 (h.getD 2 0) h = 3 := hhVal 2 (by omega)
  have hh3 : 1 ≤ h.getD 3 0 ∧ h.getD 3 0 ≤ 7 ∧ idx1 (h.getD 3 0) h = 4 := hhVal 3 (by omega)
  have hb0v := hσVal (h.getD 0 0 - 1) (by omega)
  have hb1v := hσVal (h.getD 1 0 - 1) (by omega)
  have hb3v := hσVal (h.getD 3 0 - 1) (by omega)
  by_cases c0 : h.getD 0 0 = u1
  · have eb0 : a.getD 0 0 = b.getD 0 0 := by rw [ha0, hb0_def, c0, hu1.2.2]
    by_cases c1 : h.getD 1 0 = u2
    · have eb1 : a.getD 1 0 = b.getD 1 0 := by rw [ha1, hb1_def, c1, hu2.2.2]
      have eb2 : a.getD 2 0 = b.getD 2 0 := by rw [ha2, hb2_def, hhXor, c0, c1]
      by_cases c3eq : h.getD 3 0 = u4
      · right; right; right
        have h_eq : h = fastAutOf σ := by
          rw [← hhFast, c0, c1, c3eq]
          rfl
        dsimp [a, b, fastCosetRep]
        rw [h_eq]
      · right; right; left
        have hne30 : h.getD 3 0 ≠ h.getD 0 0 := fun e => by
          have := isPerm7_inj h hhPerm (by omega) (by omega) e; omega
        have hne31 : h.getD 3 0 ≠ h.getD 1 0 := fun e => by
          have := isPerm7_inj h hhPerm (by omega) (by omega) e; omega
        have hne32 : h.getD 3 0 ≠ h.getD 2 0 := fun e => by
          have := isPerm7_inj h hhPerm (by omega) (by omega) e; omega
        have hb3_ne1 : b.getD 3 0 ≠ 1 := by
          intro e
          have he' : σ.getD (h.getD 3 0 - 1) 0 = σ.getD (u1 - 1) 0 := by
            rw [← hb3_def, e, hu1.2.2]
          have hidx := pred_eq_imp hh3.1 hu1.1 (isPerm7_inj σ hσ (pred_lt7 hh3.1 hh3.2.1) (pred_lt7 hu1.1 hu1.2.1) he')
          exact hne30 (hidx.trans c0.symm)
        have hb3_ne2 : b.getD 3 0 ≠ 2 := by
          intro e
          have he' : σ.getD (h.getD 3 0 - 1) 0 = σ.getD (u2 - 1) 0 := by
            rw [← hb3_def, e, hu2.2.2]
          have hidx := pred_eq_imp hh3.1 hu2.1 (isPerm7_inj σ hσ (pred_lt7 hh3.1 hh3.2.1) (pred_lt7 hu2.1 hu2.2.1) he')
          exact hne31 (hidx.trans c1.symm)
        have hb3_nec3 : b.getD 3 0 ≠ c3 := by
          rw [hb3_def]; intro e
          have hidx := pred_eq_imp hh3.1 hu3.1 (isPerm7_inj σ hσ (pred_lt7 hh3.1 hh3.2.1) (pred_lt7 hu3.1 hu3.2.1) e)
          exact hne32 (hidx.trans (by rw [hhXor, c0, c1]))
        have hb3_nem4 : b.getD 3 0 ≠ m4 := by
          intro e
          have he' : σ.getD (h.getD 3 0 - 1) 0 = σ.getD (u4 - 1) 0 := by
            rw [← hb3_def, e, hu4.2.2]
          have hidx := pred_eq_imp hh3.1 hu4.1 (isPerm7_inj σ hσ (pred_lt7 hh3.1 hh3.2.1) (pred_lt7 hu4.1 hu4.2.1) he')
          exact c3eq hidx
        refine ⟨eb0, eb1, eb2, ?_⟩
        rw [ha3, hb3_def]
        rw [hb3_def] at hb3_ne1 hb3_ne2 hb3_nec3 hb3_nem4
        exact nat_min4_lt hb3v.1 hb3v.2.1 hb3_ne1 hb3_ne2 hb3_nec3 hb3_nem4
    · right; left
      have hne10 : h.getD 1 0 ≠ h.getD 0 0 := fun e => by
        have := isPerm7_inj h hhPerm (by omega) (by omega) e; omega
      have hb1_ne1 : b.getD 1 0 ≠ 1 := by
        intro e
        have he' : σ.getD (h.getD 1 0 - 1) 0 = σ.getD (u1 - 1) 0 := by
          rw [← hb1_def, e, hu1.2.2]
        have hidx := pred_eq_imp hh1.1 hu1.1 (isPerm7_inj σ hσ (pred_lt7 hh1.1 hh1.2.1) (pred_lt7 hu1.1 hu1.2.1) he')
        exact hne10 (hidx.trans c0.symm)
      have hb1_ne2 : b.getD 1 0 ≠ 2 := by
        intro e
        have he' : σ.getD (h.getD 1 0 - 1) 0 = σ.getD (u2 - 1) 0 := by
          rw [← hb1_def, e, hu2.2.2]
        have hidx := pred_eq_imp hh1.1 hu2.1 (isPerm7_inj σ hσ (pred_lt7 hh1.1 hh1.2.1) (pred_lt7 hu2.1 hu2.2.1) he')
        exact c1 hidx
      refine ⟨eb0, ?_⟩
      rw [ha1, hb1_def]
      rw [hb1_def] at hb1_ne1 hb1_ne2
      exact nat_gt_2 hb1v.1 hb1v.2.1 hb1_ne1 hb1_ne2
  · left
    have hb0_ne1 : b.getD 0 0 ≠ 1 := by
      intro e
      have he' : σ.getD (h.getD 0 0 - 1) 0 = σ.getD (u1 - 1) 0 := by
        rw [← hb0_def, e, hu1.2.2]
      have hidx := pred_eq_imp hh0.1 hu1.1 (isPerm7_inj σ hσ (pred_lt7 hh0.1 hh0.2.1) (pred_lt7 hu1.1 hu1.2.1) he')
      exact c0 hidx
    rw [ha0, hb0_def]
    rw [hb0_def] at hb0_ne1
    exact nat_gt_1 hb0v.1 hb0v.2.1 hb0_ne1

private theorem cosetRep_eq_fast (σ : List Nat) (hσ : isPerm7 σ = true)
    (hidσ : composePerm σ [1,2,3,4,5,6,7] = σ) :
    cosetRep σ = fastCosetRep σ := by
  have ⟨hσLen, hσIdx, hσVal⟩ := isPerm7_props σ hσ
  let u1 := idx1 1 σ
  let u2 := idx1 2 σ
  let u3 := Nat.xor u1 u2
  let c3 := σ.getD (u3 - 1) 0
  let m4 := if c3 == 3 then 4 else 3
  let u4 := idx1 m4 σ
  have hu1 : 1 ≤ u1 ∧ u1 ≤ 7 ∧ σ.getD (u1 - 1) 0 = 1 := hσIdx 1 (by omega) (by omega)
  have hu2 : 1 ≤ u2 ∧ u2 ≤ 7 ∧ σ.getD (u2 - 1) 0 = 2 := hσIdx 2 (by omega) (by omega)
  have h12 : u1 ≠ u2 := fun heq => by
    have hs : σ.getD (u1 - 1) 0 = σ.getD (u2 - 1) 0 := by rw [heq]
    rw [hu1.2.2, hu2.2.2] at hs; omega
  have hu3 : 1 ≤ u3 ∧ u3 ≤ 7 ∧ u3 ≠ u1 ∧ u3 ≠ u2 :=
    xor_bounds hu1.1 hu1.2.1 hu2.1 hu2.2.1 h12
  have hc3b : 1 ≤ c3 ∧ c3 ≤ 7 ∧ idx1 c3 σ = (u3 - 1) + 1 :=
    hσVal (u3 - 1) (by omega)
  have hc3_1 : c3 ≠ 1 := fun e => by
    have := isPerm7_inj σ hσ (by omega) (by omega) (e.trans hu1.2.2.symm); omega
  have hc3_2 : c3 ≠ 2 := fun e => by
    have := isPerm7_inj σ hσ (by omega) (by omega) (e.trans hu2.2.2.symm); omega
  have hm4_1 : 1 ≤ m4 := by dsimp [m4]; split <;> omega
  have hm4_7 : m4 ≤ 7 := by dsimp [m4]; split <;> omega
  have hm4_ne1 : m4 ≠ 1 := by dsimp [m4]; split <;> omega
  have hm4_ne2 : m4 ≠ 2 := by dsimp [m4]; split <;> omega
  have hm4_ne3 : m4 ≠ c3 := by dsimp [m4]; by_cases h3 : c3 = 3 <;> simp [h3] <;> omega
  have hu4 : 1 ≤ u4 ∧ u4 ≤ 7 ∧ σ.getD (u4 - 1) 0 = m4 := hσIdx m4 hm4_1 hm4_7
  have h41 : u4 ≠ u1 := fun e => by have hv := hu4.2.2; rw [e, hu1.2.2] at hv; exact hm4_ne1 hv.symm
  have h42 : u4 ≠ u2 := fun e => by have hv := hu4.2.2; rw [e, hu2.2.2] at hv; exact hm4_ne2 hv.symm
  have h43 : u4 ≠ u3 := fun e => by have hv := hu4.2.2; rw [e] at hv; exact hm4_ne3 hv.symm
  have hstarMem : fastAutOf σ ∈ explicitAuts168 :=
    (fastAut_props ⟨hu1.1, hu1.2.1⟩ ⟨hu2.1, hu2.2.1⟩ ⟨hu4.1, hu4.2.1⟩ h12 h41 h42 h43).1
  have hacc : fastCosetRep σ = σ ∨ fastCosetRep σ < σ := by
    have hle := fastCosetRep_le σ hσ [1,2,3,4,5,6,7] chk_id_mem_explicit
    rwa [hidσ] at hle
  unfold cosetRep
  rw [fanoAuts_eq_explicit]
  exact foldl_min_eq_of_mem (fastCosetRep σ) (composePerm σ) explicitAuts168 (fastAutOf σ) hstarMem rfl
    (fun h hm => fastCosetRep_le σ hσ h hm) σ hacc

-- Structural `dedup` counting lemma
private theorem mem_dedup_iff (x : List Nat) (l : List (List Nat)) :
    x ∈ dedup l ↔ x ∈ l := by
  induction l with
  | nil => simp [dedup]
  | cons y ys ih =>
    simp only [dedup]
    split
    · next h =>
      simp only [List.contains_eq_mem, decide_eq_true_eq] at h
      constructor
      · intro hx; exact List.mem_cons_of_mem y (ih.mp hx)
      · intro hx
        rcases List.mem_cons.mp hx with rfl | hxs
        · exact ih.mpr h
        · exact ih.mpr hxs
    · next h =>
      simp only [List.contains_eq_mem, decide_eq_true_eq] at h
      simp [List.mem_cons, ih]

private theorem dedup_nodup (l : List (List Nat)) : (dedup l).Nodup := by
  induction l with
  | nil => simp [dedup]
  | cons y ys ih =>
    simp only [dedup]
    split
    · exact ih
    · next h =>
      simp only [List.contains_eq_mem, decide_eq_true_eq] at h
      rw [List.nodup_cons]
      exact ⟨fun hm => h ((mem_dedup_iff y ys).mp hm), ih⟩

private theorem list_nodup_length_le {α : Type} [DecidableEq α] (a b : List α)
    (ha : a.Nodup) (hsub : ∀ x ∈ a, x ∈ b) : a.length ≤ b.length := by
  induction a generalizing b with
  | nil => simp
  | cons x xs ih =>
    rw [List.nodup_cons] at ha
    have hxb : x ∈ b := hsub x List.mem_cons_self
    have hlen : b.length = (b.erase x).length + 1 := by
      have h1 := List.length_erase_of_mem hxb
      have h2 := List.length_pos_of_mem hxb
      omega
    have ih' := ih (b.erase x) ha.2 (fun y hy =>
      (List.mem_erase_of_ne (fun hyx => ha.1 (by subst hyx; exact hy))).mpr
        (hsub y (List.mem_cons_of_mem _ hy)))
    simp only [List.length_cons]
    omega

/-- **|S₇ / Aut(Fano)| = 30.** This is the theorem named
    `fano_labelling_orbits_count` referenced in the frozen
    pre-registration §7.1 and satisfying DEVIATIONS entry 0001. -/
theorem fano_labelling_orbits_count : cosetReps.length = 30 := by
  have hsingle := allPerms7_single_pass
  simp only [List.all_eq_true, Bool.and_eq_true,
    List.contains_eq_mem, decide_eq_true_eq] at hsingle
  have hmap : ∀ σ ∈ allPerms7, cosetRep σ ∈ explicitReps30 := by
    intro σ hσ
    have hs := hsingle σ hσ
    have hidσ : composePerm σ [1,2,3,4,5,6,7] = σ :=
      composePerm_id7 σ (isPerm7_props σ hs.1).1
    rw [cosetRep_eq_fast σ hs.1 hidσ]
    exact hs.2
  have hsub1 : ∀ x ∈ cosetReps, x ∈ explicitReps30 := by
    intro x hx
    unfold cosetReps at hx
    rw [mem_dedup_iff] at hx
    simp only [List.mem_map] at hx
    rcases hx with ⟨σ, hσ, rfl⟩
    exact hmap σ hσ
  rcases chk_reps_codes with ⟨hcodes, hbuild, hfix, hnodup30⟩
  simp only [List.all_eq_true, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcodes hfix
  have hsub2 : ∀ r ∈ explicitReps30, r ∈ cosetReps := by
    intro r hr
    unfold cosetReps
    rw [mem_dedup_iff]
    simp only [List.mem_map]
    rw [← hbuild] at hr
    simp only [List.mem_map] at hr
    rcases hr with ⟨c, hc, rfl⟩
    have hcb := hcodes c hc
    have hm7 : buildFromCode c ∈ allPerms7 :=
      buildFromCode_mem_allPerms7 c hcb.1.1.1.1.1 hcb.1.1.1.1.2 hcb.1.1.1.2 hcb.1.1.2 hcb.1.2 hcb.2
    have hsm := hsingle (buildFromCode c) hm7
    have hidr : composePerm (buildFromCode c) [1,2,3,4,5,6,7] = buildFromCode c :=
      composePerm_id7 _ (isPerm7_props _ hsm.1).1
    have hfm : buildFromCode c ∈ explicitReps30 := by rw [← hbuild]; exact List.mem_map.mpr ⟨c, hc, rfl⟩
    refine ⟨buildFromCode c, hm7, ?_⟩
    rw [cosetRep_eq_fast (buildFromCode c) hsm.1 hidr]
    exact hfix (buildFromCode c) hfm
  have hnd : cosetReps.Nodup := dedup_nodup _
  have hle1 : cosetReps.length ≤ explicitReps30.length := list_nodup_length_le _ _ hnd hsub1
  have hle2 : explicitReps30.length ≤ cosetReps.length := list_nodup_length_le _ _ hnodup30 hsub2
  have hex : explicitReps30.length = 30 := by decide
  omega

/-- Sanity: by Lagrange, the coset count is `|S₇| / |Aut(Fano)|`. -/
theorem lagrange_consistency : allPerms7.length = cosetReps.length * fanoAuts.length := by
  rw [s7_card, fano_labelling_orbits_count, fano_automorphism_group_card]

end Sounio.FanoLabellingOrbits
