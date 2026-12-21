import SCInformationRecovery

/-! HR11.6. One record for an ordered sequence of wrapping affine
stages sharing a fixed side word. The proof starts at the stage trees. -/
namespace Sounio.SCInformationPipeline
open Sounio.SCInformationAffine
open Sounio.SCInformationRecovery
local notation "W" => BitVec 64

def applyForm (f : Form) (s x : W) := f.a * s + (f.b * x + f.c)

def appendStage (f : Form) (stage : Term) : Form :=
  let g := normalize stage
  ⟨g.a * f.a, g.a * f.b + g.b, g.a * f.c + g.c⟩

theorem append_correct (f : Form) (stage : Term) (s x : W) :
    applyForm (appendStage f stage) s x = eval (applyForm f s x) x stage := by
  rw [normalized]
  simp only [appendStage, applyForm]
  grind

def execute (stages : List Term) (s x : W) :=
  stages.foldl (fun current stage => eval current x stage) s

theorem fold_correct (stages : List Term) (f : Form) (s x : W) :
    applyForm (stages.foldl appendStage f) s x = execute stages (applyForm f s x) x := by
  induction stages generalizing f with
  | nil => rfl
  | cons h t ih =>
    rw [List.foldl_cons, ih, append_correct]
    rfl

def collapse (stages : List Term) : Term :=
  let f := stages.foldl appendStage ⟨1, 0, 0⟩
  .add (.left f.a .state) (.add (.left f.b .side) (.lit f.c))

theorem collapse_correct (stages : List Term) (s x : W) :
    eval s x (collapse stages) = execute stages s x := by
  change applyForm (stages.foldl appendStage ⟨1, 0, 0⟩) s x = _
  rw [fold_correct]
  simp [applyForm]

def GlobalOptimal (stages : List Term) (save undo : Tree) (d : Nat) (givenSide : Bool) : Prop :=
  (∀ s x z : W, let t := run s 0 0 save
    t.toNat < 2^d ∧ run (execute stages s x) (if givenSide then x else z) t undo = s) ∧
  (∀ (x : W) (n : Nat) (enc : W → Fin n) (dec : W → Fin n → W),
    (∀ s, dec (execute stages s x) (enc s) = s) → 2^d ≤ n)

theorem certified_pipeline (stages : List Term) (save undo : Tree) (d : Nat)
    (givenSide : Bool) (k : W) (hd : d ≤ 64)
    (scale : k * (normalize (collapse stages)).a = BitVec.ofNat 64 (2^d))
    (kill : (normalize (collapse stages)).a * BitVec.ofNat 64 (2^(64-d)) = 0)
    (side : givenSide = true ∨ (normalize (collapse stages)).b = 0)
    (hs : save = recorder d)
    (hu : undo = decoder (normalize (collapse stages)) d k givenSide) :
    GlobalOptimal stages save undo d givenSide := by
  have cert := SCInformationRecovery.certified (collapse stages) save undo d givenSide k hd scale kill side hs hu
  simpa only [Optimal, GlobalOptimal, collapse_correct] using cert

theorem minimal_bits (stages : List Term) (save undo : Tree) (d : Nat) (givenSide : Bool)
    (cert : GlobalOptimal stages save undo d givenSide) (x : W) (b : Nat)
    (enc : W → Fin (2^b)) (dec : W → Fin (2^b) → W)
    (ok : ∀ s, dec (execute stages s x) (enc s) = s) : d ≤ b :=
  (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp (cert.2 x _ enc dec ok)

-- A multiplier is a unit times 2^d. This includes zero at d = 64.
def Width (a : W) (d : Nat) : Prop :=
  d ≤ 64 ∧ ∃ u k : W, k * u = 1 ∧ a = u * BitVec.ofNat 64 (2^d)

private theorem cap_power (d : Nat) :
    BitVec.ofNat 64 (2^(min 64 d)) = BitVec.ofNat 64 (2^d) := by
  by_cases h : d ≤ 64
  · rw [Nat.min_eq_right h]
  have hd : d = 64 + (d - 64) := by omega
  rw [Nat.min_eq_left (by omega : 64 ≤ d)]
  conv => rhs; rw [hd, Nat.pow_add, BitVec.ofNat_mul]
  rw [show BitVec.ofNat 64 (2^64) = 0 by decide]
  simp

theorem compose_width {a b : W} {d e : Nat} (ha : Width a d) (hb : Width b e) :
    Width (b * a) (min 64 (d + e)) := by
  obtain ⟨_, u, k, ku, rfl⟩ := ha
  obtain ⟨_, v, l, lv, rfl⟩ := hb
  refine ⟨Nat.min_le_left _ _, v * u, k * l, ?_, ?_⟩
  · rw [BitVec.mul_assoc, ← BitVec.mul_assoc l, lv]
    simpa using ku
  rw [cap_power, Nat.pow_add, BitVec.ofNat_mul]
  grind

theorem width_witness {a : W} {d : Nat} (ha : Width a d) :
    (∃ k : W, k * a = BitVec.ofNat 64 (2^d)) ∧
    a * BitVec.ofNat 64 (2^(64-d)) = 0 := by
  obtain ⟨hd, u, k, ku, rfl⟩ := ha
  constructor
  · exact ⟨k, by simp [← BitVec.mul_assoc, ku]⟩
  rw [BitVec.mul_assoc, ← BitVec.ofNat_mul, ← Nat.pow_add, Nat.add_sub_of_le hd]
  rw [show BitVec.ofNat 64 (2^64) = 0 by decide]
  simp

-- The budget tracks the uncapped sum of the standalone stage widths.
inductive Budget : List Term → Nat → Prop where
  | nil : Budget [] 0
  | cons {h : Term} {t : List Term} {d n : Nat} :
      Width (normalize h).a d → Budget t n → Budget (h :: t) (d + n)

theorem fold_width {stages : List Term} {n : Nat} (budget : Budget stages n)
    (f : Form) (d : Nat) (hf : Width f.a d) :
    Width (stages.foldl appendStage f).a (min 64 (d + n)) := by
  induction budget generalizing f d with
  | nil => simpa [Nat.min_eq_right hf.1] using hf
  | @cons h t e m he _ ih =>
    have step : Width (appendStage f h).a (min 64 (d + e)) := compose_width hf he
    rw [List.foldl_cons, show min 64 (d + (e + m)) = min 64 (min 64 (d + e) + m) by omega]
    exact ih _ _ step

theorem global_width {stages : List Term} {n : Nat} (budget : Budget stages n) :
    Width (stages.foldl appendStage ⟨1, 0, 0⟩).a (min 64 n) := by
  have unit : Width 1 0 := ⟨by decide, 1, 1, rfl, rfl⟩
  simpa using fold_width budget ⟨1, 0, 0⟩ 0 unit

end Sounio.SCInformationPipeline
