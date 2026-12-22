import SCPersistentF32

/-! HR11.0. Indistinguishability is relative to an observation. Commands are
fixed and known. State is mathematical, with no overflow. Apply the laws to
legal inventories via SCPersistentF32.Valid. No heat or gate model is assumed. -/
namespace Sounio.SCServiceInformation
open Sounio.SCPersistentF32 Sounio.SCSpatialReproducibleFpga

def Same {α β : Type} (f : α → β) (a b : α) : Prop := f a = f b

theorem same_equivalence {α β : Type} (f : α → β) : Equivalence (Same f) :=
  ⟨fun _ => rfl, fun h => Eq.symm h, fun h g => Eq.trans h g⟩

theorem singleton_classes {α β : Type} (f : α → β) :
    Function.Injective f ↔ ∀ a b, Same f a b ↔ a = b :=
  ⟨fun inj _ _ => ⟨fun h => inj h, congrArg f⟩, fun h a b => (h a b).mp⟩

theorem insert_class (x : Word) (s t : State) :
    add s x = add t x ↔ s = t := by
  constructor
  · intro h
    simpa only [add_sub] using congrArg (fun a => sub a x) h
  · exact fun h => congrArg (fun a => add a x) h

theorem remove_class (x : Word) (s t : State) :
    sub s x = sub t x ↔ s = t := by
  constructor
  · intro h
    simpa only [sub_add] using congrArg (fun a => add a x) h
  · exact fun h => congrArg (fun a => sub a x) h

theorem query_class (r : Int → Nat) (s t : State) :
    Same (observe r) s t ↔ s = t :=
  ⟨fun h => congrArg Prod.fst h, congrArg (observe r)⟩

theorem step_class (c : Cmd) (s t : State) :
    Same (fun u => step u c) s t ↔ s = t ∨ c = .reset := by
  cases c <;> simp [Same, step, insert_class, remove_class]

-- A trace returning only final state loses all input distinctions at reset.
-- A trace returning snapshots too saves the input if a query precedes reset.
def erased (keep : Bool) : List Cmd → Bool
  | [] => false
  | .reset :: _ => true
  | .query :: cs => if keep then false else erased keep cs
  | _ :: cs => erased keep cs

theorem final_class (r : Int → Nat) (cs : List Cmd) (s t : State) :
    Same (fun u => (run r u cs).1) s t ↔ s = t ∨ erased false cs = true := by
  unfold Same
  induction cs generalizing s t with
  | nil => simp [run, erased]
  | cons c cs ih =>
    cases c <;> simp only [run, step, erased] <;>
      simp [ih, insert_class, remove_class]

theorem history_class (r : Int → Nat) (cs : List Cmd) (s t : State) :
    Same (fun u => run r u cs) s t ↔ s = t ∨ erased true cs = true := by
  unfold Same
  induction cs generalizing s t with
  | nil => simp [run, erased]
  | cons c cs ih =>
    cases c with
    | insert x => simp [run, step, erased, ih, insert_class]
    | remove x => simp [run, step, erased, ih, remove_class]
    | reset => simp [run, step, erased]
    | query =>
      simp only [run, step, erased, if_true, Bool.false_eq_true, or_false]
      constructor
      · intro h
        exact (query_class r s t).mp (List.cons.inj (congrArg Prod.snd h)).1
      · intro h
        rw [h]

theorem valid_history_class {r xs ys cs us vs os ps}
    (a : Valid r xs cs us os) (b : Valid r ys cs vs ps) :
    (rebuild us, os) = (rebuild vs, ps) ↔ rebuild xs = rebuild ys ∨ erased true cs = true := by
  rw [← trace_refines_rebuild a, ← trace_refines_rebuild b]
  exact history_class r cs _ _

-- Even the full snapshot does not reveal the inventory or an unknown input.
theorem forgotten_input (x y : Word) (h : x ≠ y) :
    (rebuild [x], y) ≠ (rebuild [y], x) ∧
    add (rebuild [x]) y = add (rebuild [y]) x := by
  constructor
  · intro e
    exact h (congrArg Prod.snd e.symm)
  · exact rebuild_perm (List.Perm.swap x y [])

-- Positive finite input in units of 2^-149. Normal significand carry is
-- absorbed by addition into the next exponent field. Saturate at infinity.
def rneMagnitude (n : Nat) : Nat :=
  let shift := n.log2 - 23
  let unit := 2 ^ shift
  let q := n / unit
  let twice := 2 * (n % unit)
  let up := if twice > unit ∨ (twice = unit ∧ q % 2 = 1) then 1 else 0
  min 0x7f800000 (shift * 8388608 + q + up)

def rneBits (z : Int) : Nat :=
  (if z < 0 then 0x80000000 else 0) + rneMagnitude z.natAbs

abbrev Index := Fin 256
def tiny (i : Index) : Word := ⟨i.val + 1, by omega⟩
def one : Word := ⟨0x3f800000, by decide⟩
def initial (i : Index) := rebuild [tiny i]
def translated (i : Index) := add (initial i) one
def rounded (s : State) := (observe rneBits s).2

theorem tiny_value (i : Index) : contribution (tiny i) = Int.ofNat (i.val + 1) := by
  have e : exponent (tiny i) = 0 := by
    unfold exponent tiny
    simp [Nat.div_eq_of_lt (show i.val + 1 < 8388608 by omega)]
  simp [contribution, e, f32ScaledInt, f32SignMul, f32Mant, f32Shift, finite,
    show (tiny i).val % 8388608 = i.val + 1 by exact Nat.mod_eq_of_lt (by simp [tiny]; omega)]
  simp [tiny, show ¬ 2147483647 ≤ i.val by omega]

theorem one_value : contribution one = Int.ofNat (2^149) := by decide

theorem initial_value (i : Index) :
    val10 (limbs (initial i)) = Int.ofNat (i.val + 1) := by
  simp [initial, rebuild_exact, tiny_value]

theorem translated_value (i : Index) :
    val10 (limbs (translated i)) = Int.ofNat (2^149 + (i.val + 1)) := by
  change val10 (limbs (rebuild [one, tiny i])) = _
  simp [rebuild_exact, tiny_value, one_value]

theorem tiny_rne (i : Index) : rneMagnitude (i.val + 1) = i.val + 1 := by
  have h : (i.val + 1).log2 < 23 := by
    have a := (Nat.log2_eq_iff (show i.val + 1 ≠ 0 by omega)).mp rfl
    by_cases b : 23 ≤ (i.val + 1).log2
    · have := Nat.pow_le_pow_right (n := 2) (by decide) b
      omega
    · omega
  simp [rneMagnitude, Nat.sub_eq_zero_of_le (Nat.le_of_lt h), Nat.mod_one]
  omega

theorem translated_rne (i : Index) :
    rneMagnitude (2^149 + (i.val + 1)) = 0x3f800000 := by
  have h : (2^149 + (i.val + 1)).log2 = 149 :=
    (Nat.log2_eq_iff (by omega)).mpr (by omega)
  simp only [rneMagnitude, h, show 149 - 23 = 126 by decide]
  have q : (2^149 + (i.val + 1)) / 2^126 = 8388608 := by omega
  have m : (2^149 + (i.val + 1)) % 2^126 = i.val + 1 := by omega
  rw [q, m]
  split <;> omega

theorem tiny_category (i : Index) : category (tiny i) = 14 := by
  unfold category exponent tiny
  simp [Nat.div_eq_of_lt (show i.val + 1 < 8388608 by omega)]
  omega

theorem finite_observation (i : Index) (r : Int → Nat) :
    (observe r (initial i)).2 = r (Int.ofNat (i.val + 1)) ∧
    (observe r (translated i)).2 = r (Int.ofNat (2^149 + (i.val + 1))) := by
  simp only [observe, initial_value, translated_value]
  have hc : category one = 14 := by decide
  simp [translated, initial, rebuild, add, empty, delta, hc, tiny_category,
    show (10 : Fin 15).val = 10 by rfl,
    show (11 : Fin 15).val = 11 by rfl,
    show (12 : Fin 15).val = 12 by rfl,
    show (13 : Fin 15).val = 13 by rfl,
    show (14 : Fin 15).val = 14 by rfl]

theorem initial_bits (i : Index) : rounded (initial i) = i.val + 1 := by
  unfold rounded
  rw [(finite_observation i rneBits).1]
  simp only [rneBits, show ∀ n : Nat, (Int.ofNat n).natAbs = n from fun _ => rfl, tiny_rne]
  simp <;> omega

theorem translated_bits (i : Index) : rounded (translated i) = 0x3f800000 := by
  unfold rounded
  rw [(finite_observation i rneBits).2]
  simp only [rneBits, show ∀ n : Nat, (Int.ofNat n).natAbs = n from fun _ => rfl, translated_rne]
  simp <;> omega

theorem initial_injective : Function.Injective initial := by
  intro i j h
  have e := congrArg rounded h
  rw [initial_bits, initial_bits] at e
  exact Fin.ext (Nat.add_right_cancel e)

theorem translated_injective : Function.Injective translated := by
  intro i j h
  exact initial_injective ((insert_class one _ _).mp h)

theorem restored (i : Index) : sub (translated i) one = initial i :=
  add_sub _ _

theorem rounded_not_injective : ¬ Function.Injective rounded := by
  intro inj
  have e := translated_injective (inj ((translated_bits 0).trans (translated_bits 1).symm))
  exact (by decide : (0 : Index) ≠ 1) e

theorem reset_not_injective : ¬ Function.Injective (fun s => step s .reset) := by
  intro inj
  exact (by decide : (0 : Index) ≠ 1) (initial_injective (inj (reset_erases (initial 0) (initial 1))))

theorem final_injective_iff (r : Int → Nat) (cs : List Cmd) :
    Function.Injective (fun s => (run r s cs).1) ↔ erased false cs = false := by
  constructor
  · intro inj
    cases e : erased false cs with
    | false => rfl
    | true =>
      have h := inj ((final_class r cs (initial 0) (initial 1)).mpr (.inr e))
      exact False.elim ((by decide : (0 : Index) ≠ 1) (initial_injective h))
  · intro h s t eq
    simpa [h] using (final_class r cs s t).mp eq

theorem history_injective_iff (r : Int → Nat) (cs : List Cmd) :
    Function.Injective (fun s => run r s cs) ↔ erased true cs = false := by
  constructor
  · intro inj
    cases e : erased true cs with
    | false => rfl
    | true =>
      have h := inj ((history_class r cs (initial 0) (initial 1)).mpr (.inr e))
      exact False.elim ((by decide : (0 : Index) ≠ 1) (initial_injective h))
  · intro h s t eq
    simpa [h] using (history_class r cs s t).mp eq

-- The exact partition of the HR10.8 ensemble. All indices are inhabited by
-- actual legal one-word inventories, not just arbitrary mathematical states.
theorem ensemble_classes (i j : Index) :
    (Same (fun k => rounded (initial k)) i j ↔ i = j) ∧
    (Same (fun k => observe rneBits (translated k)) i j ↔ i = j) ∧
    Same (fun k => rounded (translated k)) i j ∧
    (Same (fun k => rounded (sub (translated k) one)) i j ↔ i = j) ∧
    Same (fun k => step (initial k) .reset) i j := by
  have eq : i.val = j.val ↔ i = j := ⟨Fin.ext, congrArg Fin.val⟩
  have tr := (singleton_classes translated).mp translated_injective i j
  unfold Same at *
  simp [initial_bits, translated_bits, observe, tr, restored, eq, step]
  rintro rfl
  rfl

theorem ensemble_valid (i : Index) :
    Valid rneBits [tiny i] [.insert one, .query, .remove one, .query, .reset, .query] []
      [observe rneBits (translated i), observe rneBits (initial i), observe rneBits empty] :=
  .put (by simp) (.peek (.take (.refl _) (.peek (.clear (.peek .done)))))

-- Recovering from a confirmed log forgets the unknown device state. The
-- result identifies exactly the rebuild class of the log.
theorem recovery_class (r : Int → Nat) (s t : State) (xs ys : List Word) :
    run r s (.reset :: xs.reverse.map Cmd.insert) =
    run r t (.reset :: ys.reverse.map Cmd.insert) ↔ rebuild xs = rebuild ys := by
  rw [reset_replay, reset_replay]
  simp

theorem inventory_collision :
    rebuild [1, 3] = rebuild [2, 2] ∧
    (1 : Word) ∈ [1, 3] ∧ (1 : Word) ∉ [2, 2] := by
  refine ⟨?_, by decide⟩
  funext i
  have h : ∀ k : Fin 15, rebuild [1, 3] k = rebuild [2, 2] k := by decide
  exact h i

theorem no_membership_decoder :
    ¬ ∃ member : State → Word → Prop, ∀ xs : List Word, xs.length ≤ 4096 →
      ∀ x, member (rebuild xs) x ↔ x ∈ xs := by
  rintro ⟨member, h⟩
  obtain ⟨eq, yes, no⟩ := inventory_collision
  have m := (h [1, 3] (by decide) 1).mpr yes
  rw [eq] at m
  exact no ((h [2, 2] (by decide) 1).mp m)

-- Retaining the old state as a side output makes the reset embedding
-- injective. Replacing a nonblank output would itself lose information.
theorem saved_reset (s t : State) :
    (step s .reset, s) = (step t .reset, t) ↔ s = t := by
  simp [step]

theorem overwrite_class (r : Int → Nat) (s t : State) (old₁ old₂ : Snapshot) :
    Same (fun p : State × Snapshot => (p.1, observe r p.1)) (s, old₁) (t, old₂) ↔ s = t := by
  simp [Same]
  exact fun h => congrArg (observe r) h

-- Keeping the operand removes the ambiguity of forgotten_input.
def tagged (p : State × Word) := (add p.1 p.2, p.2)

theorem tagged_injective : Function.Injective tagged := by
  rintro ⟨s, x⟩ ⟨t, y⟩ h
  obtain ⟨eq, rfl⟩ := Prod.mk.inj h
  rw [(insert_class x s t).mp eq]

-- A blank auxiliary register allows a reversible embedding of reset.
-- The original information remains in the auxiliary register.
theorem swap_reset (s : State) :
    Prod.swap (s, empty) = (step s .reset, s) ∧
    Prod.swap (step s .reset, s) = (s, empty) := by
  exact ⟨rfl, rfl⟩

theorem discard_saved_not_injective :
    ¬ Function.Injective (fun s : State => (Prod.swap (s, empty)).1) :=
  reset_not_injective

end Sounio.SCServiceInformation
