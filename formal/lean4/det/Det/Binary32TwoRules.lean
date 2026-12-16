import Det.Binary32Correct
import Det.Binary32DivSqrtNearest
import Det.Counterexample

namespace Det.Binary32

abbrev A := Tininess.afterRounding
abbrev B := Tininess.beforeRounding
def minBits (s : Bool) : Bits := pack ⟨signBit s, 1, 0⟩

/-- Integer comparison in the binade immediately below minimum normal.
With L = floor(log2 M), E+L = -127 selects [2^-127,2^-126).
In this binade the lower endpoint is (2^25-1) * 2^(L-24) in
units of M. For L < 24 no integer M reaches that endpoint. -/
def window (M : Nat) (E : Int) : Prop :=
  (Nat.log2 M : Int) + E = -127 ∧
  33554431 * 2 ^ (Nat.log2 M + 1 - 24) ≤ 2 * M

instance (M : Nat) (E : Int) : Decidable (window M E) := by unfold window; infer_instance

private theorem carry_iff (M k : Nat) (h : M < 16777216 * 2^k) :
    rne M k = 16777216 ↔ 33554431 * 2^k ≤ 2*M := by
  let P := 2^k
  have hp : 0 < P := Nat.two_pow_pos _
  have hq : M / P < 16777216 := (Nat.div_lt_iff_lt_mul hp).2 h
  by_cases top : M / P = 16777215
  · have hsum := Nat.div_add_mod M P
    rw [top, Nat.mul_comm P] at hsum
    simp only [rne, ← show P = 2^k from rfl, top]
    change (if 2*(M%P) > P then 16777216 else if 2*(M%P) < P then 16777215 else 16777216) = 16777216 ↔ 33554431*P ≤ 2*M
    split <;> (try split) <;> omega
  · have hlow : M < 16777215 * P := (Nat.div_lt_iff_lt_mul hp).1 (by omega)
    have hu := rne_le M k
    change rne M k ≤ M / P + 1 at hu
    change _ ↔ 33554431 * P ≤ 2*M
    omega

private theorem nonTiny (s : Bool) (M : Nat) (E : Int)
    (h : ¬ (Nat.log2 M : Int) + E < -126) :
    roundFin A s M E = roundFin B s M E := by
  simp [roundFin_eq, flushOf, A, B, h]

/-- On the window the two output words are determined, including their sign.
Outside the window the words agree, including overflow. -/
theorem twoRules (s : Bool) (M : Nat) (E : Int) (hm : 0 < M) :
    if window M E then
      roundFin A s M E = minBits s ∧ roundFin B s M E = mkZero s
    else roundFin A s M E = roundFin B s M E := by
  classical
  by_cases tiny : (Nat.log2 M : Int) + E < -126
  · let S := min (E-23) (-151)
    have hs : S ≤ E := by dsimp [S]; omega
    have ht : S ≤ -126 := by dsimp [S]; omega
    have hz := roundFin_before_ftz s M E S hm hs ht ((exact_tiny_iff M E S hm hs ht).2 tiny)
    have zero_of_exp (h : rexp M E + 150 ≤ 0) : roundFin A s M E = mkZero s := by
      obtain ⟨lo,hi⟩ := rsig_bounds M hm
      have hr := rexp_ge M E
      have hs' : S ≤ rexp M E := by dsimp [S]; omega
      exact roundFin_after_ftz s M E S hm hs' ht ((below_min_normal_iff _ _ _ lo hi hs' ht).2 h)
    obtain ⟨_, hi⟩ := log2_bounds M hm
    by_cases small : Nat.log2 M + 1 ≤ 24
    · have hu := Nat.pow_le_pow_right (n := 2) (by decide) small
      have hmax : M < 16777216 := Nat.lt_of_lt_of_le hi hu
      have hw : ¬ window M E := by
        simp only [window, Nat.sub_eq_zero_of_le small, Nat.pow_zero, Nat.mul_one]; omega
      rw [if_neg hw, hz]
      apply zero_of_exp
      simp only [rexp, if_pos small]; omega
    · let k := Nat.log2 M + 1 - 24
      have hk : k + 24 = Nat.log2 M + 1 := by dsimp [k]; omega
      have hu : M < 16777216 * 2^k := by
        rw [show (16777216 : Nat) = 2^24 by decide, ← Nat.pow_add, Nat.add_comm, hk]; exact hi
      have hc := carry_iff M k hu
      by_cases hw : window M E
      · have ⟨he, hmid⟩ := hw
        have carry := hc.2 hmid
        have he' : E + (k : Int) + 1 + 150 = 1 := by omega
        rw [if_pos hw]
        refine ⟨?_, hz⟩
        simp [roundFin, small, ← show k = Nat.log2 M + 1 - 24 from rfl, carry, finish, A, he', minBits]
      · rw [if_neg hw, hz]
        apply zero_of_exp
        simp only [rexp, if_neg small]
        change (if rne M k = 16777216 then _ else _) + 150 ≤ 0
        split
        · rename_i carry
          have hm' := hc.1 carry
          have he : (Nat.log2 M : Int) + E ≠ -127 := fun he => hw ⟨he, hm'⟩
          dsimp [k] at *; omega
        · dsimp [k] at *; omega
  · have hw : ¬ window M E := fun h => tiny (by have := h.1; omega)
    rw [if_neg hw]; exact nonTiny s M E tiny

theorem twoRules_iff (s : Bool) (M : Nat) (E : Int) (hm : 0 < M) :
    roundFin A s M E ≠ roundFin B s M E ↔ window M E := by
  have h := twoRules s M E hm
  by_cases hw : window M E
  · rw [if_pos hw] at h
    simp [hw, h.1, h.2]; cases s <;> decide
  · simpa [hw] using (show ¬ (roundFin A s M E ≠ roundFin B s M E) from
      fun ne => ne (by simpa [hw] using h))

/-- DAZ and exact arithmetic precede this single final rounding in add, sub,
mul and fma. The zero, infinity and NaN branches are common to both rules. -/
def exactWindow : V → Prop
  | .fin _ m e => 0 < m ∧ window m e
  | _ => False

theorem roundV_separates (v : V) : roundV A v ≠ roundV B v ↔ exactWindow v := by
  cases v with
  | fin s m e =>
    cases m with
    | zero => simp [roundV, exactWindow]
    | succ n => simpa [roundV, exactWindow] using twoRules_iff s (n+1) e (by omega)
  | _ => simp [roundV, exactWindow]

theorem boundary_words (s : Bool) :
    minBits s = (if s then 0x80800000 else 0x00800000) ∧
    mkZero s = (if s then 0x80000000 else 0x00000000) := by cases s <;> decide

private theorem finSafe (s : Bool) (M : Nat) (E : Int)
    (safe : ∀ p, roundFin A s M E ≠ minBits p) :
    roundFin A s M E = roundFin B s M E := by
  cases M with
  | zero =>
    by_cases he : E < -126
    · simp [roundFin, A, B, finish, he, show ¬ (255 ≤ E - 23 + 150) by omega, show E - 23 + 150 ≤ 0 by omega]
    · apply nonTiny; simpa using he
  | succ m =>
    have h := twoRules s (m+1) E (by omega)
    split at h
    · exact (safe s h.1).elim
    · exact h

private theorem decodedGrid (a : Bits) (ha : IsFin a) : V.Above (-149) (decode a) := by
  obtain ⟨hn, hi⟩ := ha
  by_cases he : (unpack a).e = 255
  · by_cases hm : (unpack a).m = 0
    · exact (hi ((unpack a).s == 1) (by simp [decode, he, hm])).elim
    · exact (hn (by simp [decode, he, hm])).elim
  · by_cases hz : (unpack a).e = 0
    · simp [decode, hz, V.Above]
    · simp [decode, he, hz, V.Above]; omega

theorem sumGrid (a b : Bits) (ha : IsFin a) (hb : IsFin b) :
    V.Above (-149) (sumV (decode a) (decode b)) :=
  (sumV_exact _ _ _ (decodedGrid a ha) (decodedGrid b hb)).2

/-- At any common scale below the normalized exponent, the unbounded-exponent
rounded magnitude of a tiny grid point equals its exact magnitude. -/
theorem tiny_grid_exact (M : Nat) (E S : Int) (grid : -149 ≤ E)
    (tiny : (Nat.log2 M : Int) + E < -126) (scale : S ≤ rexp M E) :
    rsig M * 2^(rexp M E - S).toNat = M * 2^(E-S).toNat :=
  rval_small M E S (by omega) scale

theorem add_rules (a b : Bits) (ha : IsFin a) (hb : IsFin b) :
    add A a b = add B a b := by
  have h := sumGrid a b ha hb
  unfold add
  cases hv : sumV (decode a) (decode b) with
  | fin s m e =>
    rw [hv] at h
    change -149 ≤ e at h
    simp only [roundV]
    split
    · rfl
    · rename_i hn
      apply Classical.byContradiction
      intro ne
      obtain ⟨he, hl⟩ := (twoRules_iff s m e (by omega)).1 ne
      have hlog : Nat.log2 m + 1 ≤ 23 := by omega
      have hh := (log2_bounds m (by omega)).2
      have hp := Nat.pow_le_pow_right (n := 2) (by decide) hlog
      have : m < 8388608 := Nat.lt_of_lt_of_le hh hp
      rw [Nat.sub_eq_zero_of_le (by omega : Nat.log2 m + 1 ≤ 24)] at hl
      simp at hl; omega
  | _ => rfl

theorem sub_rules (a b : Bits) (ha : IsFin a) (hb : IsFin b) :
    sub A a b = sub B a b := add_rules a (negBits b) ha (isFin_negBits b hb)

private theorem roundSafe (v : V) (h : ∀ s, roundV A v ≠ minBits s) :
    roundV A v = roundV B v := by
  cases v with
  | fin s m e =>
    by_cases hm : m = 0
    · simp [roundV, hm]
    · simp only [roundV, if_neg hm] at *; exact finSafe _ _ _ h
  | _ => rfl

/-- Exact rational gap below minimum normal, with denominators cleared.
For decoded operands use d = ea - eb + 126. Then n / b is the exact
quotient magnitude divided by 2^-126. If n < b, its relative distance
from 1 is at least 2^-24. -/
theorem quotient_gap (ma mb : Nat) (d : Int)
    (ha : 8388608 ≤ ma) (ha' : ma < 16777216)
    (hb : 8388608 ≤ mb) (hb' : mb < 16777216) :
    let n := ma * 2 ^ d.toNat
    let b := mb * 2 ^ (-d).toNat
    n < b → 16777216 * n ≤ 16777215 * b := by
  dsimp only
  by_cases hd : 0 < d
  · have hz : (-d).toNat = 0 := by omega
    have hp : 2 ≤ (2:Nat)^d.toNat :=
      Nat.pow_le_pow_right (n := 2) (i := 1) (by decide) (by omega)
    have h := Nat.mul_le_mul_left ma hp
    simp only [hz, Nat.pow_zero, Nat.mul_one]; omega
  · have hz : d.toNat = 0 := by omega
    simp only [hz, Nat.pow_zero, Nat.mul_one]
    by_cases he : d = 0
    · subst d; simp; omega
    · have hp : 2 ≤ (2:Nat)^(-d).toNat :=
        Nat.pow_le_pow_right (n := 2) (i := 1) (by decide) (by omega)
      have h := Nat.mul_le_mul_left mb hp
      omega

/-- Round-to-odd encodes 2 floor(ma 2^26 / mb) plus at most one.
Even the upper endpoint of this enclosure misses the separating interval
in either possible binade. -/
private theorem divSig_outside (ma mb : Nat) (e : Int)
    (ha : 8388608 ≤ ma) (ha' : ma < 16777216)
    (hb : 8388608 ≤ mb) (hb' : mb < 16777216) : ¬ window (divSig ma mb) e := by
  have pos : 0 < mb := by omega
  obtain ⟨lo, hi⟩ := divSig_window ma mb ha ha' hb hb'
  let q := ma * 67108864 / mb
  have enc : 2*q ≤ divSig ma mb ∧ divSig ma mb ≤ 2*q+1 := by
    unfold divSig
    change _ ≤ 2*q + _ ∧ 2*q + _ ≤ _
    split <;> omega
  intro hw
  have mid := hw.2
  by_cases less : ma < mb
  · have gap : 16777216 * ma ≤ 16777215 * mb := by
      simpa using quotient_gap ma mb 0 ha ha' hb hb' (by simpa using less)
    have hq : q < 67108861 := (Nat.div_lt_iff_lt_mul pos).2 (by omega)
    have hl : Nat.log2 (divSig ma mb) = 26 :=
      (Nat.log2_eq_iff (by omega)).2 ⟨lo, by change divSig ma mb < 134217728; omega⟩
    rw [hl] at mid
    change 268435448 ≤ 2 * divSig ma mb at mid
    omega
  · have gap : 16777216 * ma ≤ 16777215 * (mb * 2) := by
      have h := quotient_gap ma mb (-1) ha ha' hb hb' (by
        change ma * 1 < mb * 2; omega)
      change 16777216 * (ma * 1) ≤ 16777215 * (mb * 2) at h
      simpa only [Nat.mul_one] using h
    have hq : q < 134217721 := (Nat.div_lt_iff_lt_mul pos).2 (by omega)
    have base : 67108864 ≤ q := (Nat.le_div_iff_mul_le pos).2 (by omega)
    have hl : Nat.log2 (divSig ma mb) = 27 :=
      (Nat.log2_eq_iff (by omega)).2 ⟨by change 134217728 ≤ divSig ma mb; omega, hi⟩
    rw [hl] at mid
    change 536870896 ≤ 2 * divSig ma mb at mid
    omega

/-- T4. DAZ and exceptional cases are included in this all-words statement. -/
theorem div_agree (a b : Bits) : div A a b = div B a b := by
  unfold div
  cases ha : decode a <;> cases hb : decode b <;> try rfl
  rename_i sa ma ea sb mb eb
  obtain ⟨la,ua⟩ := decode_fin_bounds _ _ _ _ ha
  obtain ⟨lb,ub⟩ := decode_fin_bounds _ _ _ _ hb
  have lo := (divSig_window ma mb la ua lb ub).1
  apply Classical.byContradiction
  intro ne
  exact divSig_outside ma mb _ la ua lb ub ((twoRules_iff _ _ _ (by omega)).1 ne)

theorem div_rules (a b : Bits) (h : ∀ s, div A a b ≠ minBits s) : div A a b = div B a b := by
  unfold div at *
  cases ha : decode a <;> cases hb : decode b <;> rw [ha, hb] at h <;> first | rfl | exact finSafe _ _ _ h

/-- T5. DAZ bounds the exponent before the root. Both sticky-root branches
are non-tiny, and negative or exceptional inputs follow the same cases. -/
theorem sqrt_rules (a : Bits) : sqrt A a = sqrt B a := by
  unfold sqrt
  cases hd : decode a with
  | fin s m e =>
    have he : -150 ≤ e := by
      have hf : IsFin a := ⟨by simp [hd], by simp [hd]⟩
      have hh := decodedGrid a hf
      rw [hd] at hh; change -149 ≤ e at hh; omega
    cases s
    · simp only
      split <;> apply nonTiny <;> omega
    · rfl
  | inf s => cases s <;> rfl
  | zero _ => rfl
  | nan => rfl

theorem converse_counterexample :
    mul A 0x00800000 0x3f800000 = minBits false ∧
    mul B 0x00800000 0x3f800000 = minBits false := by decide


/-- Malformed calls and remaining operations use the same reference on both
sides. Match before applying the tininess argument so that a call admits one
case analysis for both executions. -/
def method (rest : RefSem) : Prim → List Bits → Tininess → Bits
  | .add, [a,b] => fun t => add t a b
  | .sub, [a,b] => fun t => sub t a b
  | .mul, [a,b] => fun t => mul t a b
  | .fma, [a,b,c] => fun t => fma t a b c
  | .div, [a,b] => fun t => div t a b
  | .sqrt, [a] => fun t => sqrt t a
  | p, xs => fun _ => rest p xs

def rules (t : Tininess) (rest : RefSem) : RefSem := fun p xs => method rest p xs t

abbrev Call := Prim × List Bits
def Clear (r : RefSem) (c : Call) : Prop :=
  c.1 = .mul ∨ c.1 = .fma → ∀ s, r c.1 c.2 ≠ minBits s

private theorem special_right (t : Tininess) (v w : V)
    (h : w = .nan ∨ ∃ s, w = .inf s) :
    roundV t (sumV v w) = roundV A (sumV v w) := by
  rcases h with h | ⟨s,h⟩ <;> subst w <;> cases v with
  | fin _ m _ => cases m <;> rfl
  | inf q => cases q <;> first | rfl | cases s <;> rfl
  | _ => rfl

private theorem special_of (a : Bits) (h : ¬ IsFin a) :
    decode a = .nan ∨ ∃ s, decode a = .inf s := by
  cases hd : decode a <;> simp_all [IsFin]

private theorem add_all (a b : Bits) : add A a b = add B a b := by
  by_cases hb : IsFin b
  · by_cases ha : IsFin a
    · exact add_rules a b ha hb
    · rw [add_comm A, add_comm B]
      exact (special_right B _ _ (special_of _ ha)).symm
  · exact (special_right B _ _ (special_of _ hb)).symm

theorem clear_call (rest : RefSem) (c : Call) (h : Clear (rules A rest) c) :
    rules A rest c.1 c.2 = rules B rest c.1 c.2 := by
  obtain ⟨p,xs⟩ := c
  change method rest p xs A = method rest p xs B
  unfold method
  split
  · exact add_all _ _
  · exact add_all _ _
  · exact roundSafe _ (h (Or.inl rfl))
  · exact roundSafe _ (h (Or.inr rfl))
  · exact div_agree _ _
  · exact sqrt_rules _
  · rfl

/-- Arbitrary data dependencies and scheduling. The operand selector sees
all earlier results (newest first), as well as any captured constants. -/
abbrev Step := List Bits → Call

def history (r : RefSem) : List Step → List Bits → List Bits
  | [], acc => acc
  | f :: fs, acc =>
    let c := f acc
    history r fs (r c.1 c.2 :: acc)

def clearSteps (r : RefSem) : List Step → List Bits → Prop
  | [], _ => True
  | f :: fs, acc =>
    let c := f acc
    Clear r c ∧ clearSteps r fs (r c.1 c.2 :: acc)

theorem list_certificate (rest : RefSem) (fs : List Step) (acc : List Bits)
    (h : clearSteps (rules A rest) fs acc) :
    history (rules A rest) fs acc = history (rules B rest) fs acc := by
  induction fs generalizing acc with
  | nil => rfl
  | cons f fs ih =>
    simp only [history]
    rw [← clear_call rest (f acc) h.1]
    exact ih _ h.2

/-- A trace built from the A execution together with its locality proof.
The bind operation needs the continuation only at the actual A value. -/
structure Trace (r : RefSem) (f : RefSem → α) where
  calls : List Call
  replay : ∀ g, (∀ c ∈ calls, r c.1 c.2 = g c.1 c.2) → f r = f g

private def fixed (r : RefSem) (a : α) : Trace r (fun _ => a) :=
  ⟨[], fun _ _ => rfl⟩

private def query (r : RefSem) (p : Prim) (xs : List Bits) :
    Trace r (fun g => g p xs) :=
  ⟨[(p,xs)], fun _ h => h (p,xs) (by simp)⟩

private def chain {r : RefSem} {f : RefSem → α} (x : Trace r f)
    (k : α → RefSem → β) (y : Trace r (k (f r))) :
    Trace r (fun g => k (f g) g) :=
  ⟨x.calls ++ y.calls, by
    intro g h
    have hx := x.replay g (fun c hc => h c (List.mem_append_left _ hc))
    exact (y.replay g (fun c hc => h c (List.mem_append_right _ hc))).trans (by rw [hx])⟩

private abbrev binary (g : RefSem) (p : Prim) := fun a b => g p [a,b]

private def foldTrace (r : RefSem) (p : Prim) (v : Bits) (xs : List Bits) :
    Trace r (fun g => xs.foldl (binary g p) v) :=
  match xs with
  | [] => fixed r v
  | a::as => chain (query r p [v,a]) (fun b g => as.foldl (binary g p) b)
      (foldTrace r p (r p [v,a]) as)

private def passTrace (r : RefSem) (p : Prim) (xs : List Bits) :
    Trace r (fun g => pairPass (binary g p) xs) :=
  match xs with
  | [] => fixed r []
  | [a] => fixed r [a]
  | a::b::bs => chain (query r p [a,b]) (fun v g => v :: pairPass (binary g p) bs)
      (chain (passTrace r p bs) (fun vs _ => r p [a,b] :: vs) (fixed r _))

private def treeTrace (r : RefSem) (p : Prim) (init : Bits) (xs : List Bits) :
    Trace r (fun g => reduceTree (binary g p) init xs) := by
  match xs with
  | [] => simpa only [reduceTree] using fixed r init
  | [a] => simpa only [reduceTree] using fixed r a
  | a::b::bs =>
    simp only [reduceTree.eq_3]
    exact chain (passTrace r p (a::b::bs)) (fun ys g => reduceTree (binary g p) init ys)
      (treeTrace r p init (pairPass (binary r p) (a::b::bs)))
termination_by xs.length
decreasing_by
  simp only [pairPass, List.length]
  have := pairPass_length_le (binary r p) bs
  omega

private def reduceTrace (r : RefSem) (o : Order) (p : Prim) (i : Bits) (xs : List Bits) :
    Trace r (fun g => reduceWithOrder o (binary g p) i xs) :=
  match o with
  | .seq => foldTrace r p i xs
  | .balancedTree => treeTrace r p i (i::xs)

mutual
  def termTrace (r : RefSem) (v : Nat → List Bits → Bits) (env : Env) (e : Term) :
      Trace r (fun g => eval ⟨g,v⟩ env e) := by
    cases e with
    | f32Lit b => exact fixed r (Val.f32 b)
    | boolLit b => exact fixed r (Val.bool b)
    | var x => exact fixed r (env x)
    | letIn x e body =>
      exact chain (termTrace r v env e) (fun a g => eval ⟨g,v⟩ (env.extend x a) body)
        (termTrace r v _ body)
    | ite cond yes no =>
      refine chain (termTrace r v env cond) (fun c g => match c with
        | .bool true => eval ⟨g,v⟩ env yes
        | .bool false => eval ⟨g,v⟩ env no
        | _ => .err) ?_
      cases eval ⟨r,v⟩ env cond with
      | bool b => cases b <;> exact termTrace r v env _
      | _ => exact fixed r Val.err
    | prim p es =>
      refine chain (termsTrace r v env es) (fun vs g => match extractF32s vs with
        | some bs => match p.retBase with
          | .f32 => Val.f32 (g p bs)
          | .bool => Val.bool (bitsToBool (g p bs))
        | none => .err) ?_
      cases extractF32s (evalList ⟨r,v⟩ env es) with
      | none => exact fixed r Val.err
      | some bs =>
        cases p.retBase with
        | f32 => exact chain (query r p bs) (fun a _ => Val.f32 a) (fixed r _)
        | bool => exact chain (query r p bs) (fun a _ => Val.bool (bitsToBool a)) (fixed r _)
    | vendor tag es =>
      exact chain (termsTrace r v env es) (fun vs _ => match extractF32s vs with
        | some bs => Val.f32 (v tag bs)
        | none => .err) (fixed r _)
    | detReduce o p init xs =>
      let finishReduction := fun (i : Val) (vs : List Val) (g : RefSem) =>
        match i, extractF32s vs with
        | .f32 b, some bs => Val.f32 (reduceWithOrder o (binary g p) b bs)
        | _, _ => .err
      refine chain (termTrace r v env init)
        (fun i g => finishReduction i (evalList ⟨g,v⟩ env xs) g) ?_
      refine chain (termsTrace r v env xs) (finishReduction (eval ⟨r,v⟩ env init)) ?_
      dsimp only [finishReduction]
      cases eval ⟨r,v⟩ env init <;> cases extractF32s (evalList ⟨r,v⟩ env xs) <;>
        first | exact fixed r Val.err | exact chain (reduceTrace r o p _ _) (fun a _ => Val.f32 a) (fixed r _)
  def termsTrace (r : RefSem) (v : Nat → List Bits → Bits) (env : Env) (es : List Term) :
      Trace r (fun g => evalList ⟨g,v⟩ env es) := by
    cases es with
    | nil => exact fixed r []
    | cons e es =>
      exact chain (termTrace r v env e) (fun a g => a :: evalList ⟨g,v⟩ env es)
        (chain (termsTrace r v env es) (fun as _ => eval ⟨r,v⟩ env e :: as) (fixed r _))
end

theorem calculus_certificate (rest : RefSem) (vendor : Nat → List Bits → Bits) (env : Env) (e : Term)
    (h : ∀ c ∈ (termTrace (rules A rest) vendor env e).calls, Clear (rules A rest) c) :
    eval ⟨rules A rest,vendor⟩ env e = eval ⟨rules B rest,vendor⟩ env e ∧
    ∀ c ∈ (termTrace (rules A rest) vendor env e).calls,
      rules A rest c.1 c.2 = rules B rest c.1 c.2 := by
  have agree := fun c hc => clear_call rest c (h c hc)
  exact ⟨(termTrace _ vendor env e).replay _ agree, agree⟩

#print axioms carry_iff
#print axioms nonTiny
#print axioms roundV_separates
#print axioms boundary_words
#print axioms finSafe
#print axioms decodedGrid
#print axioms roundSafe
#print axioms special_right
#print axioms special_of
#print axioms add_all
#print axioms twoRules
#print axioms twoRules_iff
#print axioms sumGrid
#print axioms tiny_grid_exact
#print axioms add_rules
#print axioms sub_rules
#print axioms quotient_gap
#print axioms divSig_outside
#print axioms div_agree
#print axioms div_rules
#print axioms sqrt_rules
#print axioms converse_counterexample
#print axioms clear_call
#print axioms list_certificate
#print axioms calculus_certificate
#print axioms Det.det_agree
#print axioms Det.no_forge
#print axioms Det.implicit_flow_needed
#print axioms Det.implicit_flow_needed_for_ref
#print axioms Det.implicit_flow_witness_rejected
end Det.Binary32
