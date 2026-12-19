import Det.Binary32TwoRules

namespace Det.Binary32

def inWindow : V → Bool
  | .fin _ m e => decide (0 < m ∧ window m e)
  | _ => false

private theorem inWindow_iff (v : V) :
    inWindow v = true ↔ roundV A v ≠ roundV B v := by
  rw [roundV_separates]
  cases v <;> simp [inWindow, exactWindow]

def separates : Prim → List Bits → Bool
  | .mul, [a,b] => inWindow (prodV (decode a) (decode b))
  | .fma, [a,b,c] => inWindow (sumV (prodV (decode a) (decode b)) (decode c))
  | _, _ => false

theorem separates_iff (rest : RefSem) (p : Prim) (xs : List Bits) :
    separates p xs = true ↔ rules A rest p xs ≠ rules B rest p xs := by
  unfold separates
  split
  · exact inWindow_iff _
  · exact inWindow_iff _
  · rename_i h₁ h₂
    by_cases hp : p = .mul ∨ p = .fma
    · rcases hp with rfl | rfl <;>
        cases xs with
        | nil => simp [rules, method]
        | cons a xs =>
          cases xs with
          | nil => simp [rules, method]
          | cons b xs =>
            cases xs with
            | nil => simp_all [rules, method]
            | cons c xs => cases xs <;> simp_all [rules, method]
    · have h := clear_call rest (p,xs) (fun hh => (hp hh).elim)
      simp_all

private abbrev answer (r : RefSem) (c : Call) := r c.1 c.2

def noHits (r : RefSem) : List Step → List Bits → Prop
  | [], _ => True
  | f :: fs, xs => separates (f xs).1 (f xs).2 = false ∧
      noHits r fs (answer r (f xs) :: xs)

private theorem recover (r : RefSem) (fs : List Step) (xs : List Bits) :
    (history r fs xs).drop fs.length = xs := by
  induction fs generalizing xs with
  | nil => rfl
  | cons f fs ih =>
    simp only [history, List.length_cons, List.drop_add_one_eq_tail_drop, ih, List.tail_cons]

theorem history_exact (rest : RefSem) (fs : List Step) (xs : List Bits) :
    history (rules A rest) fs xs = history (rules B rest) fs xs ↔
    noHits (rules A rest) fs xs := by
  induction fs generalizing xs with
  | nil => simp [history, noHits]
  | cons f fs ih =>
    let c := f xs
    have hx := separates_iff rest c.1 c.2
    change (history _ fs (answer _ c :: xs) = history _ fs (answer _ c :: xs)) ↔
      separates c.1 c.2 = false ∧ _
    constructor
    · intro eq
      have hh := congrArg (List.drop fs.length) eq
      rw [recover, recover] at hh
      have he := (List.cons.inj hh).1
      refine ⟨?_, ?_⟩
      · cases h : separates c.1 c.2 <;> simp_all [answer]
      · apply (ih _).1
        rwa [← he] at eq
    · rintro ⟨h, tail⟩
      have he : answer (rules A rest) c = answer (rules B rest) c := by
        apply Classical.byContradiction
        intro ne
        have := hx.mpr ne
        simp_all
      rw [← he]
      exact (ih _).2 tail

/-- A clean prefix may have any length, including zero. -/
theorem first_divergence (rest : RefSem) (pre : List Step) (f : Step) (xs : List Bits)
    (clean : noHits (rules A rest) pre xs)
    (hit : let c := f (history (rules A rest) pre xs); separates c.1 c.2 = true) :
    history (rules A rest) pre xs = history (rules B rest) pre xs ∧
    answer (rules A rest) (f (history (rules A rest) pre xs)) ≠
    answer (rules B rest) (f (history (rules B rest) pre xs)) := by
  have eq := (history_exact rest pre xs).2 clean
  exact ⟨eq, by rw [← eq]; exact (separates_iff rest _ _).1 hit⟩

theorem term_exact (rest : RefSem) (vendor : Nat → List Bits → Bits) (env : Env) (e : Term) :
    let calls := (termTrace (rules A rest) vendor env e).calls
    (eval ⟨rules A rest,vendor⟩ env e = eval ⟨rules B rest,vendor⟩ env e ∧
     ∀ c ∈ calls, answer (rules A rest) c = answer (rules B rest) c) ↔
    ∀ c ∈ calls, separates c.1 c.2 = false := by
  dsimp only
  have localEq (c : Call) : answer (rules A rest) c = answer (rules B rest) c ↔
      separates c.1 c.2 = false := by
    have h := separates_iff rest c.1 c.2
    cases hs : separates c.1 c.2 <;> simp_all [answer]
  constructor
  · exact fun h c hc => (localEq c).1 (h.2 c hc)
  · intro h
    have agree := fun c hc => (localEq c).2 (h c hc)
    exact ⟨(termTrace _ vendor env e).replay _ agree, agree⟩

/-- Replay the recorded calls and compare the ordered response words. -/
theorem term_responses_exact (rest : RefSem) (vendor : Nat → List Bits → Bits)
    (env : Env) (e : Term) :
    let calls := (termTrace (rules A rest) vendor env e).calls
    calls.map (answer (rules A rest)) = calls.map (answer (rules B rest)) ↔
      ∀ c ∈ calls, separates c.1 c.2 = false := by
  dsimp only
  rw [List.map_inj_left]
  constructor
  · intro h c hc
    have he := h c hc
    have hx := separates_iff rest c.1 c.2
    cases hs : separates c.1 c.2 <;> simp_all [answer]
  · intro h
    exact ((term_exact rest vendor env e).2 h).2

#print axioms term_responses_exact

def discarded : Term := .letIn 0 (.prim .mul [.f32Lit 0x00800001,.f32Lit 0x3f7ffffe]) (.f32Lit 0)

theorem discarded_typed (Γ : TyEnv) : HasType Γ discarded Ty.f32Det :=
  .letIn (.prim rfl (.cons .f32Lit (.cons .f32Lit .nil))) .f32Lit

theorem discarded_hit (rest : RefSem) (vendor : Nat → List Bits → Bits) (env : Env) :
    eval ⟨rules A rest,vendor⟩ env discarded = eval ⟨rules B rest,vendor⟩ env discarded ∧
    ∃ c ∈ (termTrace (rules A rest) vendor env discarded).calls, separates c.1 c.2 = true := by
  refine ⟨rfl, ⟨(.mul,[0x00800001,0x3f7ffffe]), ?_, by decide⟩⟩
  change _ ∈ [(_,_)]
  simp

#print axioms separates_iff
#print axioms history_exact
#print axioms first_divergence
#print axioms term_exact
#print axioms discarded_typed
#print axioms discarded_hit

private def minGuard (w : UInt32) := (w &&& 0x7fffffff) == 0x00800000

private theorem min_guard (s : Bool) : minGuard (minBits s) = true := by
  cases s <;> decide

private theorem zero_guard (s : Bool) : minGuard (mkZero s) = false := by
  cases s <;> decide

private def tinyMagnitude : V → Bool
  | .zero _ => true
  | .fin _ m e => decide (m = 0 ∨ (Nat.log2 m : Int) + e < -126)
  | _ => false

private theorem guard_exact (v : V) :
    (minGuard (roundV A v) && tinyMagnitude v) = inWindow v := by
  cases v with
  | zero s => simp [roundV, tinyMagnitude, zero_guard, inWindow]
  | nan | inf => simp [tinyMagnitude, inWindow]
  | fin s m e =>
    cases m with
    | zero => simp [roundV, zero_guard, inWindow]
    | succ n =>
      have hm : 0 < n+1 := by omega
      have rules' := twoRules s (n+1) e hm
      by_cases hw : window (n+1) e
      · rw [if_pos hw] at rules'
        have ht : (Nat.log2 (n+1) : Int) + e < -126 := by have := hw.1; omega
        simp [roundV, tinyMagnitude, inWindow, hw, ht, rules'.1, min_guard]
      · rw [if_neg hw] at rules'
        by_cases ht : (Nat.log2 (n+1) : Int) + e < -126
        · let k := min e (-126)
          have hk : k ≤ e := by dsimp [k]; omega
          have hk' : k ≤ -126 := by dsimp [k]; omega
          have hz := roundFin_before_ftz s _ _ k hm hk hk'
            ((exact_tiny_iff _ _ k hm hk hk').2 ht)
          simp [roundV, tinyMagnitude, inWindow, hw, rules'.trans hz, zero_guard]
        · simp [tinyMagnitude, inWindow, hw, ht]

/-- Conversion to binary64 preserves binary32 subnormals. -/
private def widen (x : UInt32) : V :=
  match decode x with
  | .zero s => .fin s (unpack x).m (-149)
  | v => v

/-- The executed PTX hit, with a rule-A destination. Binary64 represents the
    widened product exactly. The predicate tests its absolute magnitude. -/
def ptxMulHit (a b : UInt32) : Bool :=
  minGuard (mul A a b) && tinyMagnitude (prodV (widen a) (widen b))

private theorem zero_product_guard (s : Bool) (v : V) :
    minGuard (roundV A (prodV (.zero s) v)) = false ∧
    minGuard (roundV A (prodV v (.zero s))) = false := by
  cases v with
  | fin q m e => cases m <;> simp [prodV, V.norm, prodV0, roundV, zero_guard]
  | nan => cases s <;> decide
  | inf q => cases s <;> cases q <;> decide
  | zero => simp [prodV, V.norm, prodV0, roundV, zero_guard]

theorem ptxMulHit_exact (a b : UInt32) : ptxMulHit a b = separates .mul [a,b] := by
  change _ = inWindow (prodV (decode a) (decode b))
  rw [← guard_exact]
  unfold ptxMulHit mul widen
  cases ha : decode a <;> cases hb : decode b <;>
    first | rfl | rw [(zero_product_guard _ _).1]; rfl | rw [(zero_product_guard _ _).2]; rfl

#print axioms ptxMulHit_exact

/-- Finite widened operands have at most 24 significant bits. Even the raw
    subnormal fraction is measured in units of 2^-149. -/
private theorem widened_bounds (x : UInt32) (s : Bool) (m : Nat) (e : Int)
    (h : widen x = .fin s m e) : m < 16777216 ∧ -149 ≤ e ∧ e ≤ 104 := by
  have he : (unpack x).e < 256 := Nat.mod_lt _ (by decide)
  have hm : (unpack x).m < 8388608 := Nat.mod_lt _ (by decide)
  unfold widen decode at h
  by_cases top : (unpack x).e = 255
  · by_cases z : (unpack x).m = 0 <;> simp [top,z] at h
  · by_cases z : (unpack x).e = 0 <;> simp [top,z] at h <;> omega

/-- For nonzero finite factors these bounds put the leading bit between
    -298 and 255. Binary64 admits -1022 through 1023 and 53 significant bits. -/
theorem wide_product_fits (a b : UInt32) (sa sb : Bool) (ma mb : Nat) (ea eb : Int)
    (ha : widen a = .fin sa ma ea) (hb : widen b = .fin sb mb eb) :
    ma * mb < 2^48 ∧ -298 ≤ ea + eb ∧ ea + eb ≤ 208 := by
  obtain ⟨la, ea₁, ea₂⟩ := widened_bounds _ _ _ _ ha
  obtain ⟨lb, eb₁, eb₂⟩ := widened_bounds _ _ _ _ hb
  exact ⟨(show ma * mb < 16777216 * 16777216 from Nat.mul_lt_mul_of_lt_of_lt la lb), by omega, by omega⟩

theorem first_hit_exists (rest : RefSem) (fs : List Step) (xs : List Bits)
    (hit : ¬ noHits (rules A rest) fs xs) :
    ∃ pre f post, fs = pre ++ f :: post ∧ noHits (rules A rest) pre xs ∧
      let c := f (history (rules A rest) pre xs); separates c.1 c.2 = true := by
  induction fs generalizing xs with
  | nil => exact (hit trivial).elim
  | cons g gs ih =>
    cases h : separates (g xs).1 (g xs).2 with
    | true => exact ⟨[],g,gs,rfl,trivial,h⟩
    | false =>
      obtain ⟨pre,f,post,eq,clean,sep⟩ := ih _ (fun tail => hit ⟨h,tail⟩)
      exact ⟨g::pre,f,post,congrArg (g :: ·) eq,⟨h,clean⟩,sep⟩

#print axioms wide_product_fits
#print axioms first_hit_exists
theorem minimum_times_one : separates .mul [0x00800000,0x3f800000] = false := by decide

#print axioms minimum_times_one

/-- A candidate for instrumentation. Check the observed destination first.
    On a hit, align the exact integer product and addend and test the magnitude. -/
def fmaHit (a b c dst : UInt32) : Bool :=
  minGuard dst && tinyMagnitude (sumV (prodV (decode a) (decode b)) (decode c))

theorem fmaHit_exact (a b c : UInt32) :
    fmaHit a b c (fma A a b c) = separates .fma [a,b,c] := guard_exact _

#print axioms fmaHit_exact
end Det.Binary32
