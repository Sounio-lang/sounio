import Objects
namespace Objects
open MO

-- Encode zero-based (argument,field) coordinates. Key 0 is reserved.
def code (i s : Nat) : Nat := 8*s+i+1
def abstractEnv (w : World) : OP.Env := fun k =>
  (w.heap (w.addr ((k-1)%8)) ((k-1)/8)).toInt

theorem decode (i s : Nat) (hi : i < 8) :
    (code i s - 1)%8 = i ∧ (code i s - 1)/8 = s := by
  unfold code
  omega

theorem readback (w : World) (s : Nat) (hi : i < 8) :
    abstractEnv w (code i s) = (w.heap (w.addr i) s).toInt := by
  simp [abstractEnv,(decode i s hi).1,(decode i s hi).2]

def Matches (u : UnitAST) (w : World) (ρ : OP.Env) : Prop :=
  ∀ i < u.caller.ps.length, ∀ s < u.recd.fields.length,
    w.heap (w.addr i) s = 0 ↔ ρ (code i s) = 0

def Exact (u : UnitAST) (w : World) (ρ : OP.Env) : Prop :=
  ∀ i < u.caller.ps.length, ∀ s < u.recd.fields.length,
    (w.heap (w.addr i) s).toInt = ρ (code i s)

theorem Exact.matches (h : Exact u w ρ) : Matches u w ρ := by
  intro i hi s hs
  rw [← h i hi s hs, ← Int64.toInt_inj (x := w.heap (w.addr i) s) (y := 0),Int64.toInt_zero]

theorem forwardValues (w : World) (bound : u.caller.ps.length ≤ 8) :
    Exact u w (abstractEnv w) :=
  fun _ hi s _ => (readback w s (Nat.lt_of_lt_of_le hi bound)).symm

def Agree (u : UnitAST) (loc : Locations) (ρ : OP.Env) : Prop :=
  ∀ i < u.caller.ps.length, ∀ j < u.caller.ps.length, loc i = loc j →
    ∀ s < u.recd.fields.length, ρ (code i s) = ρ (code j s)

def Compatible (u : UnitAST) (loc : Locations) (ρ : OP.Env) : Prop :=
  ∀ i < u.caller.ps.length, ∀ j < u.caller.ps.length, loc i = loc j →
    ∀ s < u.recd.fields.length, (ρ (code i s) = 0 ↔ ρ (code j s) = 0)

def Bounded (u : UnitAST) (ρ : OP.Env) : Prop :=
  ∀ i < u.caller.ps.length, ∀ s < u.recd.fields.length,
    -2^63 ≤ ρ (code i s) ∧ ρ (code i s) < 2^63

-- For a fixed alias pattern, choose a representative of each occupied address.
noncomputable def rep (n : Nat) (loc : Locations) (a : Nat) : Nat := by
  classical
  exact if h : ∃ j < n, loc j = a then Classical.choose h else 0

theorem rep_spec (loc : Locations) (hi : i < n) :
    rep n loc (loc i) < n ∧ loc (rep n loc (loc i)) = loc i := by
  have h : ∃ j < n, loc j = loc i := ⟨i,hi,rfl⟩
  unfold rep
  rw [dif_pos h]
  exact Classical.choose_spec h

theorem exact_iff (u : UnitAST) (loc : Locations) (ρ : OP.Env) :
    (∃ heap, Exact u ⟨loc,heap⟩ ρ) ↔ Bounded u ρ ∧ Agree u loc ρ := by
  constructor
  · rintro ⟨heap,h⟩
    constructor
    · intro i hi s hs
      rw [← h i hi s hs]
      exact ⟨Int64.le_toInt _,Int64.toInt_lt _⟩
    · intro i hi j hj e s hs
      rw [← h i hi s hs,← h j hj s hs]
      change (heap (loc i) s).toInt = (heap (loc j) s).toInt
      rw [e]
  · rintro ⟨hb,ha⟩
    refine ⟨fun a s => Int64.ofInt (ρ (code (rep u.caller.ps.length loc a) s)),?_⟩
    intro i hi s hs
    obtain ⟨hj,e⟩ := rep_spec loc hi
    dsimp
    rw [ha _ hj i hi e s hs]
    exact Int64.toInt_ofInt_of_le (hb i hi s hs).1 (hb i hi s hs).2

def bit (v : Int) : Int64 := if v = 0 then 0 else 1
theorem bit_zero (v : Int) : bit v = 0 ↔ v = 0 := by simp [bit]

theorem matches_iff (u : UnitAST) (loc : Locations) (ρ : OP.Env) :
    (∃ heap, Matches u ⟨loc,heap⟩ ρ) ↔ Compatible u loc ρ := by
  constructor
  · rintro ⟨heap,h⟩ i hi j hj e s hs
    rw [← h i hi s hs,← h j hj s hs]
    change heap (loc i) s = 0 ↔ heap (loc j) s = 0
    rw [e]
  · intro ha
    refine ⟨fun a s => bit (ρ (code (rep u.caller.ps.length loc a) s)),?_⟩
    intro i hi s hs
    obtain ⟨hj,e⟩ := rep_spec loc hi
    exact (bit_zero _).trans (ha _ hj i hi e s hs)

-- Constructive realization of every zero pattern using pairwise distinct
-- input objects. No solver, choice or range premise is needed here.
def realize (ρ : OP.Env) : World := ⟨id, fun i s => bit (ρ (code i s))⟩

theorem inverse (u : UnitAST) (ρ : OP.Env) : Matches u (realize ρ) ρ :=
  fun _ _ _ _ => bit_zero _

end Objects
