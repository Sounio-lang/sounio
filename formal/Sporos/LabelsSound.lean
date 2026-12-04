/-
Soundness of the provenance labels (`Sporos.Labels.labelsOk`) against the
semantics of Sporos (`Sporos.step`): N-21, decision 21 (labels are lower bounds).

A mask bit `k` on a slot is a claim: the value in that slot carries at least one
origin made by an instruction whose class has bit `k` (`sensor` for
`L_MEASURED`, `getb` for `L_INPUT`, `clock` for `L_CLOCK`, `lit` for
`L_LITERAL`). `labels_sound`: in a program that `checkProg` and `labelsOk`
accept, started on any input, at every step of the run, every slot of every
frame (data stack, auxiliary stack, locals; suspended callers included) holds a
value whose provenance makes the analysis' claim true.

What the theorem is not: it does not say that the value depends on the sensor
reading semantically (`sub x x` with `x` measured is labelled measured and is 0
for every reading); it says the VM's own per-value provenance contains such an
origin. The class of an origin is the class of the instruction it names.

Proof shape: an invariant `LInv` over the whole call stack, preserved by every
step together with `Inv` (the height invariant of `step_safe`). The analysis'
states are trusted only through `Labels.postFix`, the post-fixed-point check
that `wordOk` runs on what `fixpoint` proposes.
-/
import Sporos.Labels
import Sporos.Run

namespace Sporos.Labels

open Sporos

/-! ### What a mask claims -/

/-- The class of an origin: the class of the instruction it names. -/
def originClass (pr : Prog) (o : Origin) : Nat :=
  match fetch pr o.word o.ins with
  | some i => instrClass i
  | none => 0

/-- Mask `m` is true of value `v`: each bit of `m` is the class of some origin of `v`. -/
def Sound (pr : Prog) (m : Nat) (v : Val) : Prop :=
  ∀ k, m.testBit k = true → ∃ o ∈ v.p, (originClass pr o).testBit k = true

/-- Masks (top first) are true of the values at the same positions (top first);
there are at least as many values as masks. -/
def SL (pr : Prog) : List Nat → List Val → Prop
  | [], _ => True
  | m :: ms, v :: vs => Sound pr m v ∧ SL pr ms vs
  | _ :: _, [] => False

variable {pr : Prog}

theorem sound_zero (v : Val) : Sound pr 0 v := by
  intro k h; simp at h

theorem sound_sub {m : Nat} {v v' : Val} (hs : ∀ o ∈ v.p, o ∈ v'.p) (h : Sound pr m v) : Sound pr m v' := by
  intro k hk
  obtain ⟨o, ho, hc⟩ := h k hk
  exact ⟨o, hs o ho, hc⟩

theorem sound_or {a b : Nat} {v : Val} (ha : Sound pr a v) (hb : Sound pr b v) : Sound pr (a ||| b) v := by
  intro k hk
  rw [Nat.testBit_or, Bool.or_eq_true] at hk
  rcases hk with h | h
  · exact ha k h
  · exact hb k h

theorem sound_cls {c : Nat} {v : Val} {o : Origin} (ho : o ∈ v.p) (hc : originClass pr o = c) :
    Sound pr c v := by
  intro k hk; exact ⟨o, ho, hc ▸ hk⟩

/-- Bits of `a` are bits of `b`. -/
theorem sound_le {a b : Nat} {v : Val} (hab : (a &&& b == a) = true) (h : Sound pr b v) : Sound pr a v := by
  intro k hk
  apply h k
  have e : a &&& b = a := by simpa using hab
  have := congrArg (fun x => x.testBit k) e
  simp only [Nat.testBit_and] at this
  rw [hk] at this; simpa using this

theorem sound_tag {m : Nat} {v : Val} (pc : Prov) (o : Origin) (h : Sound pr m v) : Sound pr m (tag pc o v) :=
  sound_sub (fun x hx => by simp [tag, hx]) h

/-! ### Stacks of masks -/

@[simp] theorem SL_nil (vs : List Val) : SL pr [] vs := trivial

@[simp] theorem SL_cons (m : Nat) (ms : List Nat) (v : Val) (vs : List Val) :
    SL pr (m :: ms) (v :: vs) ↔ Sound pr m v ∧ SL pr ms vs := Iff.rfl

theorem SL_length {ms : List Nat} {vs : List Val} (h : SL pr ms vs) : ms.length ≤ vs.length := by
  induction ms generalizing vs with
  | nil => simp
  | cons m ms ih =>
    cases vs with
    | nil => exact h.elim
    | cons v vs => simp only [List.length_cons]; exact Nat.succ_le_succ (ih h.2)

theorem SL_drop {ms : List Nat} {vs : List Val} (n : Nat) (h : SL pr ms vs) : SL pr (ms.drop n) (vs.drop n) := by
  induction n generalizing ms vs with
  | zero => simpa using h
  | succ n ih =>
    cases ms with
    | nil => simp
    | cons m ms =>
      cases vs with
      | nil => exact h.elim
      | cons v vs => simpa using ih h.2

theorem SL_take {ms : List Nat} {vs : List Val} (n : Nat) (h : SL pr ms vs) : SL pr (ms.take n) vs := by
  induction n generalizing ms vs with
  | zero => simp
  | succ n ih =>
    cases ms with
    | nil => simp
    | cons m ms =>
      cases vs with
      | nil => exact h.elim
      | cons v vs => exact ⟨h.1, ih h.2⟩

theorem SL_take_both {ms : List Nat} {vs : List Val} (n : Nat) (h : SL pr ms vs) :
    SL pr (ms.take n) (vs.take n) := by
  induction n generalizing ms vs with
  | zero => simp
  | succ n ih =>
    cases ms with
    | nil => simp
    | cons m ms =>
      cases vs with
      | nil => exact h.elim
      | cons v vs => exact ⟨h.1, ih h.2⟩

/-- A claim on a prefix of the values is a claim on the values. -/
theorem SL_of_take {ms : List Nat} {vs : List Val} {n : Nat} (h : SL pr ms (vs.take n)) : SL pr ms vs := by
  induction ms generalizing vs n with
  | nil => trivial
  | cons m ms ih =>
    cases n with
    | zero => exact h.elim
    | succ n =>
      cases vs with
      | nil => exact h.elim
      | cons v vs => simp only [List.take_succ_cons] at h; exact ⟨h.1, ih h.2⟩

theorem SL_take_drop {ms : List Nat} {vs : List Val} (n : Nat)
    (h1 : SL pr (ms.take n) vs) (h2 : SL pr (ms.drop n) (vs.drop n)) : SL pr ms vs := by
  induction n generalizing ms vs with
  | zero => simpa using h2
  | succ n ih =>
    cases ms with
    | nil => trivial
    | cons m ms =>
      cases vs with
      | nil => exact h1.elim
      | cons v vs => exact ⟨h1.1, ih h1.2 (by simpa using h2)⟩

theorem SL_append {a c : List Nat} {b d : List Val} (h1 : SL pr a b) (hl : a.length = b.length)
    (h2 : SL pr c d) : SL pr (a ++ c) (b ++ d) := by
  induction a generalizing b with
  | nil =>
    cases b with
    | nil => simpa using h2
    | cons _ _ => simp at hl
  | cons m a ih =>
    cases b with
    | nil => exact h1.elim
    | cons v b => exact ⟨h1.1, ih h1.2 (by simpa using hl)⟩

theorem SL_replicate_zero {n : Nat} {vs : List Val} (h : n ≤ vs.length) : SL pr (List.replicate n 0) vs := by
  induction n generalizing vs with
  | zero => trivial
  | succ n ih =>
    cases vs with
    | nil => simp at h
    | cons v vs =>
      exact ⟨sound_zero v, ih (by simp at h; omega)⟩

theorem SL_getElem {ms : List Nat} {vs : List Val} (h : SL pr ms vs) {n : Nat} {m : Nat}
    (hm : ms[n]? = some m) : ∃ v, vs[n]? = some v ∧ Sound pr m v := by
  induction ms generalizing vs n with
  | nil => simp at hm
  | cons x ms ih =>
    cases vs with
    | nil => exact h.elim
    | cons v vs =>
      cases n with
      | zero => simp at hm; subst hm; exact ⟨v, rfl, h.1⟩
      | succ n => simpa using ih h.2 (by simpa using hm)

theorem SL_set {ms : List Nat} {vs : List Val} (h : SL pr ms vs) {i : Nat} {m : Nat} {v : Val}
    (hv : Sound pr m v) : SL pr (ms.set i m) (vs.set i v) := by
  induction ms generalizing vs i with
  | nil => simp
  | cons x ms ih =>
    cases vs with
    | nil => exact h.elim
    | cons w vs =>
      cases i with
      | zero => exact ⟨hv, h.2⟩
      | succ i => exact ⟨h.1, ih h.2⟩

/-- `leL a b`: `a` claims no more than `b`. -/
theorem SL_le {a b : List Nat} {vs : List Val} (hab : leL a b = true) (h : SL pr b vs) : SL pr a vs := by
  induction a generalizing b vs with
  | nil => trivial
  | cons x a ih =>
    cases b with
    | nil => simp [leL] at hab
    | cons y b =>
      cases vs with
      | nil => exact h.elim
      | cons v vs =>
        simp only [leL, Bool.and_eq_true] at hab
        exact ⟨sound_le hab.1 h.1, ih hab.2 h.2⟩

theorem leL_length {a b : List Nat} (h : leL a b = true) : a.length = b.length := by
  induction a generalizing b with
  | nil => cases b <;> simp_all [leL]
  | cons x a ih =>
    cases b with
    | nil => simp [leL] at h
    | cons y b => simp only [leL, Bool.and_eq_true] at h; simp [ih h.2]

theorem leL_append {a b c d : List Nat} (h1 : leL a b = true) (h2 : leL c d = true) :
    leL (a ++ c) (b ++ d) = true := by
  induction a generalizing b with
  | nil => cases b <;> simp_all [leL]
  | cons x a ih =>
    cases b with
    | nil => simp [leL] at h1
    | cons y b =>
      simp only [leL, Bool.and_eq_true] at h1
      simp only [List.cons_append, leL, Bool.and_eq_true]
      exact ⟨h1.1, ih h1.2⟩

theorem leL_reverse {a b : List Nat} (h : leL a b = true) : leL a.reverse b.reverse = true := by
  induction a generalizing b with
  | nil => cases b <;> simp_all [leL]
  | cons x a ih =>
    cases b with
    | nil => simp [leL] at h
    | cons y b =>
      simp only [leL, Bool.and_eq_true] at h
      simp only [List.reverse_cons]
      exact leL_append (ih h.2) (by simp [leL, h.1])

theorem leL_take {a b : List Nat} (n : Nat) (h : leL a b = true) : leL (a.take n) (b.take n) = true := by
  induction n generalizing a b with
  | zero => simp [leL]
  | succ n ih =>
    cases a with
    | nil => cases b <;> simp_all [leL]
    | cons x a =>
      cases b with
      | nil => simp [leL] at h
      | cons y b =>
        simp only [leL, Bool.and_eq_true] at h
        simp only [List.take_succ_cons, leL, Bool.and_eq_true]
        exact ⟨h.1, ih h.2⟩

theorem leL_drop {a b : List Nat} (n : Nat) (h : leL a b = true) : leL (a.drop n) (b.drop n) = true := by
  induction n generalizing a b with
  | zero => simpa using h
  | succ n ih =>
    cases a with
    | nil => cases b <;> simp_all [leL]
    | cons x a =>
      cases b with
      | nil => simp [leL] at h
      | cons y b =>
        simp only [leL, Bool.and_eq_true] at h
        simpa using ih h.2

/-- `meets vs req`: the masks `vs` claim at least what `req` asks. -/
theorem meets_leL {vs req : List Nat} (h : meets vs req = true) : leL req vs = true := by
  induction vs generalizing req with
  | nil => cases req <;> simp_all [meets, leL]
  | cons v vs ih =>
    cases req with
    | nil => simp [meets] at h
    | cons r req =>
      simp only [meets, Bool.and_eq_true, beq_iff_eq, List.length_cons, List.zip_cons_cons,
        List.all_cons] at h
      simp only [leL, Bool.and_eq_true]
      refine ⟨by simpa [Nat.and_comm] using h.2.1, ih ?_⟩
      simp only [meets, Bool.and_eq_true, beq_iff_eq]
      exact ⟨by omega, h.2.2⟩


/-! ### Primitives -/

/-- The primitives whose results are their operands, moved (`primMasks` keeps
their masks, `execPrim` tags them), plus `provget`/`confget`/`demand`, which
also pass an operand through. -/
def passes : Prim → Bool
  | .dup | .drop | .swap | .over | .rot | .nip | .tuck | .provget | .confget | .demand => true
  | _ => false

theorem primMasks_generic {p : Prim} {ms : List Nat} (hp : passes p = false) (hx : p ≠ .exit)
    (hl : ms.length = p.eff.1) :
    primMasks p ms = some (List.replicate p.eff.2 (ms.foldl (· ||| ·) 0 ||| instrClass (.prim p))) := by
  cases p <;> simp [passes] at hp hx <;> simp [primMasks, hl]

/-- Every result of a non-passing primitive carries the provenance of every
operand and an origin of the executing instruction's class. -/
theorem execPrim_generic {ph : Phys} {p : Prim} {args : List Val} {s s' : St} {o : Origin} {res : List Val}
    (hp : passes p = false) (hl : args.length = p.eff.1) (he : execPrim ph p args s o = .ok res s') :
    ∀ r ∈ res, (∀ a ∈ args, ∀ x ∈ a.p, x ∈ r.p) ∧ ∃ o' ∈ r.p, o'.word = o.word ∧ o'.ins = o.ins := by
  cases p <;> simp [passes] at hp <;> simp only [Prim.eff] at hl <;>
    rcases args with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, _ | ⟨e, _⟩⟩⟩⟩⟩ <;> simp at hl <;>
    simp only [execPrim] at he <;> (repeat' split at he) <;> (try cases he) <;>
    simp_all <;>
    (try exact ⟨o, by simp, rfl, rfl⟩) <;>
    (try exact ⟨⟨o, by simp, rfl, rfl⟩, ⟨o, by simp, rfl, rfl⟩⟩)


theorem sound_fold {ms : List Nat} {args : List Val} {acc : Nat} {v : Val}
    (h : SL pr ms args) (hl : ms.length = args.length) (hsub : ∀ a ∈ args, ∀ x ∈ a.p, x ∈ v.p)
    (hacc : Sound pr acc v) : Sound pr (ms.foldl (· ||| ·) acc) v := by
  induction ms generalizing acc args with
  | nil => simpa using hacc
  | cons m ms ih =>
    cases args with
    | nil => simp at hl
    | cons a args =>
      simp only [List.foldl_cons]
      exact ih h.2 (by simpa using hl) (fun b hb => hsub b (by simp [hb]))
        (sound_or hacc (sound_sub (hsub a (by simp)) h.1))

theorem SL_replicate {m : Nat} {vs : List Val} (h : ∀ r ∈ vs, Sound pr m r) :
    SL pr (List.replicate vs.length m) vs := by
  induction vs with
  | nil => trivial
  | cons v vs ih => exact ⟨h v (by simp), ih (fun r hr => h r (by simp [hr]))⟩

theorem originClass_of {o : Origin} {i : Instr} (hf : fetch pr o.word o.ins = some i) :
    originClass pr o = instrClass i := by
  simp [originClass, hf]

/-- One primitive: the masks `primMasks` gives its results are true of the
results `execPrim` produces, when the operands' masks are true of the operands. -/
theorem prim_sound {ph : Phys} {p : Prim} {ms : List Nat} {args : List Val} {s s' : St} {o : Origin}
    {mres : List Nat} {res : List Val}
    (hf : fetch pr o.word o.ins = some (.prim p))
    (h : SL pr ms args) (hl : ms.length = args.length) (hlen : args.length = p.eff.1)
    (hm : primMasks p ms = some mres) (he : execPrim ph p args s o = .ok res s') :
    SL pr mres res ∧ mres.length = res.length := by
  have hres := (execPrim_ok hlen he).1
  have hx : p ≠ .exit := by intro e; subst e; exact execPrim_exit he
  cases hpas : passes p with
  | false =>
    rw [primMasks_generic hpas hx (hl ▸ hlen)] at hm
    cases hm
    have hgen := execPrim_generic hpas hlen he
    refine ⟨?_, by simp [hres]⟩
    have hall : ∀ r ∈ res, Sound pr (ms.foldl (· ||| ·) 0 ||| instrClass (.prim p)) r := by
      intro r hr
      obtain ⟨hs, o', ho', hw, hi⟩ := hgen r hr
      exact sound_or (sound_fold h hl hs (sound_zero r))
        (sound_cls ho' (by simp [originClass, hw, hi, hf]))
    rw [← hres]
    exact SL_replicate hall
  | true =>
    have ho : originClass pr o = instrClass (.prim p) := originClass_of hf
    cases p <;> simp [passes] at hpas <;> simp only [Prim.eff] at hlen <;>
      rcases args with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, _⟩⟩⟩⟩ <;> simp at hlen <;>
      rcases ms with _ | ⟨ma, _ | ⟨mb, _ | ⟨mc, _ | ⟨md, _⟩⟩⟩⟩ <;> simp at hl <;>
      simp only [primMasks] at hm <;> cases hm <;>
      simp only [execPrim] at he <;> (repeat' split at he) <;> (try cases he) <;>
      simp only [SL_cons, SL_nil, and_true, List.length_cons, List.length_nil] at h ⊢
    all_goals first
      | exact ⟨sound_or (sound_fold (ms := [ma]) (args := [a]) (by simpa using h) rfl
            (fun x hx y hy => by simp at hx; subst hx; simp [hy]) (sound_zero _))
          (by simp only [instrClass]; exact sound_zero _), sound_tag _ _ h⟩
      | (repeat' apply And.intro) <;>
          exact sound_tag _ _ (by first | assumption | exact h.1 | exact h.2 | exact h.2.1 | exact h.2.2)


/-! ### What `labelsOk` gives -/

/-- The analysis states of word `w` (empty when the word does not exist or its
analysis fails, which `labelsOk` rules out). -/
def states (sigs : List Sig) (pr : Prog) (w : Nat) : List (Option LS) :=
  match pr.words[w]? with
  | some wd => (wordStates sigs pr.words (sigs.getD w ([], [])) wd).getD []
  | none => []

theorem labelsOk_word {sigs : List Sig} (hl : labelsOk sigs pr = true) {w : Nat} {wd : Word}
    (hw : pr.words[w]? = some wd) :
    postFix sigs pr.words (sigs.getD w ([], [])) wd (states sigs pr w) = true ∧
    ∀ (pc : Nat) (ls : LS) (i : Instr), (states sigs pr w)[pc]? = some (some ls) → wd.code[pc]? = some i →
      obliged sigs (sigs.getD w ([], [])).2 ls i = true := by
  simp only [labelsOk, Bool.and_eq_true, List.all_eq_true] at hl
  have h := hl.2 (wd, w) (List.mk_mem_zipIdx_iff_getElem?.mpr hw)
  simp only [wordOk] at h
  simp only [states, hw]
  split at h
  · cases h
  · rename_i st hst
    rw [hst]; simp only [Option.getD_some]
    simp only [Bool.and_eq_true, List.all_eq_true] at h
    refine ⟨h.1, fun pc ls i hs hc => ?_⟩
    have hlt : pc < wd.code.length := (List.getElem?_eq_some_iff.mp hc).1
    have := h.2 pc (List.mem_range.mpr hlt)
    rw [hs, hc] at this; exact this

theorem postFix_succ {sigs : List Sig} {words : List Word} {sig : Sig} {w : Word} {st : List (Option LS)}
    (h : postFix sigs words sig w st = true) {pc : Nat} {s : LS} {i : Instr}
    (hs : st[pc]? = some (some s)) (hc : w.code[pc]? = some i) :
    ∃ ss, succs sigs words pc s i = some ss ∧
      ∀ t s', (t, s') ∈ ss → ∃ s'', st[t]? = some (some s'') ∧ leS s'' s' = true := by
  simp only [postFix, Bool.and_eq_true, List.all_eq_true] at h
  have hlt : pc < w.code.length := (List.getElem?_eq_some_iff.mp hc).1
  have := h.2 pc (List.mem_range.mpr hlt)
  rw [hs, hc] at this
  dsimp only at this
  split at this
  · cases this
  · rename_i ss hss
    refine ⟨ss, hss, fun t s' hm => ?_⟩
    have := List.all_eq_true.mp this (t, s') hm
    dsimp only at this
    split at this
    · rename_i s'' h''; exact ⟨s'', h'', this⟩
    · cases this

theorem postFix_entry {sigs : List Sig} {words : List Word} {sig : Sig} {w : Word} {st : List (Option LS)}
    (h : postFix sigs words sig w st = true) (hne : 0 < w.code.length) :
    ∃ s0, st[0]? = some (some s0) ∧ leS s0 (entryState sig w) = true := by
  simp only [postFix, Bool.and_eq_true] at h
  have h2 := h.1.2
  split at h2
  · rename_i s0 h0; exact ⟨s0, h0, h2⟩
  · simp only [List.isEmpty_iff] at h2
    rw [h2] at hne; simp at hne

theorem sigOk_word {sigs : List Sig} (hs : sigOk sigs pr = true) {w : Nat} {ps os : List Nat} {wd : Word}
    (hsig : sigs[w]? = some (ps, os)) (hw : pr.words[w]? = some wd) :
    wd.ins = ps.length + 1 ∧ wd.outs = os.length := by
  simp only [sigOk, Bool.and_eq_true, List.all_eq_true] at hs
  have hm : ((ps, os), wd) ∈ sigs.zip pr.words := by
    rw [List.mem_iff_getElem?]
    exact ⟨w, by simp [List.getElem?_zip_eq_some, hsig, hw]⟩
  have := hs.2 ((ps, os), wd) hm
  simp only [beq_iff_eq] at this
  exact ⟨this.1.1, this.1.2⟩

theorem leS_parts {a b : LS} (h : leS a b = true) :
    leL a.ds b.ds = true ∧ leL a.rs b.rs = true ∧ leL a.locs b.locs = true := by
  simp only [leS, Bool.and_eq_true] at h; exact ⟨h.1.1, h.1.2, h.2⟩

/-! ### The invariant -/

/-- Masks a caller's analysis gives a callee's results, top first. -/
def resMasks (sigs : List Sig) (w : Nat) (wd : Word) : List Nat :=
  match sigs[w]? with
  | some (_, os) => os.reverse
  | none => List.replicate wd.outs 0

/-- The values below height `b`: those a frame whose base is `b` never touches. -/
def below (l : List Val) (b : Nat) : List Val := l.drop (l.length - b)

/-- Frame `f`, running, with data stack `D` and auxiliary stack `A`: its state in
the analysis is true of its slots. -/
def FrameL (sigs : List Sig) (pr : Prog) (f : Frame) (D A : List Val) : Prop :=
  ∃ ls, (states sigs pr f.word)[f.pc]? = some (some ls) ∧
    SL pr ls.ds D ∧ SL pr ls.rs A ∧ SL pr ls.locs f.locs

/-- The suspended callers: when callee `u` returns, caller `g` resumes with `u`'s
results on top of the values below `u`'s base; its state in the analysis claims
no more of the results than `u` declares, and is true of the rest. -/
def ChainL (sigs : List Sig) (pr : Prog) (D A : List Val) : Frame → List Frame → Prop
  | _, [] => True
  | u, g :: rest =>
    (g.base ≤ u.base ∧ g.abase ≤ u.abase ∧
      ∃ wu ls, pr.words[u.word]? = some wu ∧ (states sigs pr g.word)[g.pc]? = some (some ls) ∧
        leL (ls.ds.take wu.outs) (resMasks sigs u.word wu) = true ∧
        SL pr (ls.ds.drop wu.outs) (below D u.base) ∧ SL pr ls.rs (below A u.abase) ∧
        SL pr ls.locs g.locs) ∧
    ChainL sigs pr D A g rest

def LInv (sigs : List Sig) (pr : Prog) (s : St) : Prop :=
  match s.rs with
  | [] => False
  | f :: rest => FrameL sigs pr f s.ds s.aux ∧ ChainL sigs pr s.ds s.aux f rest

theorem below_below {l : List Val} {b c : Nat} (hbc : b ≤ c) (hc : c ≤ l.length) :
    below (below l c) b = below l b := by
  simp only [below, List.length_drop, List.drop_drop]
  congr 1; omega

theorem below_length {l : List Val} {b : Nat} (hb : b ≤ l.length) : (below l b).length = b := by
  simp only [below, List.length_drop]; omega

theorem below_congr {l l' : List Val} {c : Nat} (hc : c ≤ l.length) (hc' : c ≤ l'.length)
    (h : below l' c = below l c) {b : Nat} (hb : b ≤ c) : below l' b = below l b := by
  rw [← below_below hb hc, ← below_below hb hc', h]

/-- Pushing on top of what a step popped leaves the values below `b` alone. -/
theorem below_push {l : List Val} (res : List Val) {k b : Nat} (hk : k + b ≤ l.length) :
    below (res ++ l.drop k) b = below l b := by
  simp only [below, List.length_append, List.length_drop]
  rw [show res.length + (l.length - k) - b = res.length + (l.length - k - b) by omega,
    List.drop_append, List.drop_drop]
  rw [List.drop_eq_nil_of_le (by omega), List.nil_append]
  congr 1; omega

theorem chainL_congr {sigs : List Sig} {D A D' A' : List Val} :
    ∀ {u u' : Frame} {rest : List Frame}, u'.word = u.word → u'.base = u.base → u'.abase = u.abase →
    (∀ b ≤ u.base, below D' b = below D b) → (∀ b ≤ u.abase, below A' b = below A b) →
    ChainL sigs pr D A u rest → ChainL sigs pr D' A' u' rest
  | _, _, [], _, _, _, _, _, _ => trivial
  | u, u', g :: rest, hw, hb, ha, hD, hA, h => by
    obtain ⟨⟨hgb, hga, wu, ls, hwu, hls, hle, hd, hr, hloc⟩, hc⟩ := h
    refine ⟨⟨hb ▸ hgb, ha ▸ hga, wu, ls, hw ▸ hwu, hls, hw ▸ hle,
      by rw [hb, hD _ (Nat.le_refl _)]; exact hd, by rw [ha, hA _ (Nat.le_refl _)]; exact hr, hloc⟩, ?_⟩
    exact chainL_congr rfl rfl rfl (fun b hb' => hD b (Nat.le_trans hb' hgb))
      (fun b hb' => hA b (Nat.le_trans hb' hga)) hc


theorem below_cons {l : List Val} (v : Val) {b : Nat} (hb : b ≤ l.length) : below (v :: l) b = below l b := by
  have := below_push [v] (k := 0) (b := b) (by simpa using hb)
  simpa using this

theorem below_tail {l : List Val} {v : Val} {r : List Val} (hl : l = v :: r) {b : Nat} (hb : b ≤ r.length) :
    below r b = below l b := by
  subst hl; exact (below_cons v hb).symm

/-- A step that stays in the current frame keeps the invariant, given that the
analysis state at the new index is true of the new slots and that the values
below the frame are untouched. -/
theorem linv_move {sigs : List Sig} {s s' : St} {f g : Frame} {rest : List Frame}
    (hrs' : s'.rs = g :: rest) (hgw : g.word = f.word) (hgb : g.base = f.base) (hga : g.abase = f.abase)
    {ls' s'' : LS} (h'' : (states sigs pr f.word)[g.pc]? = some (some s'')) (hle : leS s'' ls' = true)
    (hd : SL pr ls'.ds s'.ds) (ha : SL pr ls'.rs s'.aux) (hl : SL pr ls'.locs g.locs)
    (hb1 : f.base ≤ s.ds.length) (hb2 : f.base ≤ s'.ds.length) (hbd : below s'.ds f.base = below s.ds f.base)
    (ha1 : f.abase ≤ s.aux.length) (ha2 : f.abase ≤ s'.aux.length)
    (hba : below s'.aux f.abase = below s.aux f.abase)
    (hc : ChainL sigs pr s.ds s.aux f rest) : LInv sigs pr s' := by
  unfold LInv; rw [hrs']
  obtain ⟨l1, l2, l3⟩ := leS_parts hle
  exact ⟨⟨s'', by rw [hgw]; exact h'', SL_le l1 hd, SL_le l2 ha, SL_le l3 hl⟩,
    chainL_congr hgw hgb hga (fun b hb => below_congr hb1 hb2 hbd hb)
      (fun b hb => below_congr ha1 ha2 hba hb) hc⟩

theorem sound_origin {v : Val} {o : Origin} {i : Instr} (ho : o ∈ v.p) (hf : fetch pr o.word o.ins = some i) :
    Sound pr (instrClass i) v :=
  sound_cls ho (originClass_of hf)

theorem resMasks_length {sigs : List Sig} (hsig : sigOk sigs pr = true) {w : Nat} {c : Word}
    (hw : pr.words[w]? = some c) : (resMasks sigs w c).length = c.outs := by
  unfold resMasks
  split
  · rename_i ps os hs
    simp [(sigOk_word hsig hs hw).2]
  · simp

/-! ### One step -/

theorem step_labels {sigs : List Sig} (ph : Phys) (hp : checkProg pr = true) (hl : labelsOk sigs pr = true)
    {s s' : St} (hi : Inv pr s) (hL : LInv sigs pr s) (hst : step pr ph s = .next s') :
    LInv sigs pr s' := by
  have hsig : sigOk sigs pr = true := by
    simp only [labelsOk, Bool.and_eq_true] at hl; exact hl.1
  unfold Inv at hi
  unfold LInv at hL
  cases hrs : s.rs with
  | nil => rw [hrs] at hi; exact hi.elim
  | cons f rest =>
    rw [hrs] at hi hL
    obtain ⟨⟨wd, h, hw, hh, hpc, hd, ha, hloc⟩, hch⟩ := hi
    obtain ⟨⟨ls, hls, hsd, hsa, hsl⟩, hcl⟩ := hL
    have hcw := checkProg_word hp hw
    have hc : wd.code[f.pc]? = some wd.code[f.pc] := List.getElem?_eq_getElem hpc
    have hfetch : fetch pr f.word f.pc = some wd.code[f.pc] := by simp [fetch, hw, hc]
    obtain ⟨r, hr, hnext⟩ := checkWord_at hcw hc hh
    obtain ⟨hpf, hob⟩ := labelsOk_word hl hw
    obtain ⟨ss, hss, hpost⟩ := postFix_succ hpf hls hc
    have hobl := hob f.pc ls _ hls hc
    unfold step at hst
    rw [hrs] at hst; dsimp only at hst
    rw [hfetch] at hst; dsimp only at hst
    generalize wd.code[f.pc] = ins at hr hc hfetch hss hobl hst
    have hb1 : f.base ≤ s.ds.length := by omega
    have ha1 : f.abase ≤ s.aux.length := by omega
    -- a step that lands on index `t` of the current word with abstract state `ls'`
    have mv : ∀ {s' : St} (g : Frame) (ls' : LS), (g.pc, ls') ∈ ss → s'.rs = g :: rest →
        g.word = f.word → g.base = f.base → g.abase = f.abase →
        SL pr ls'.ds s'.ds → SL pr ls'.rs s'.aux → SL pr ls'.locs g.locs →
        f.base ≤ s'.ds.length → below s'.ds f.base = below s.ds f.base →
        f.abase ≤ s'.aux.length → below s'.aux f.abase = below s.aux f.abase → LInv sigs pr s' := by
      intro s' g ls' hm hrs' hgw hgb hga hd' ha' hl' hb2 hbd ha2 hba
      obtain ⟨s'', h'', hle⟩ := hpost g.pc ls' hm
      exact linv_move hrs' hgw hgb hga h'' hle hd' ha' hl' hb1 hb2 hbd ha1 ha2 hba hcl
    cases ins with
    | prim p =>
      simp only [Sporos.hstep] at hr
      have hk : p.eff.1 ≤ h.d := by
        by_cases hk : p.eff.1 ≤ h.d
        · exact hk
        · rw [if_neg hk] at hr; cases hr
      simp only [succs] at hss
      split at hss
      · cases hss
      rename_i hlk
      cases hm : primMasks p (ls.ds.take p.eff.1) with
      | none => rw [hm] at hss; cases hss
      | some mres =>
        rw [hm] at hss
        dsimp only at hst
        rw [if_neg (by omega)] at hst
        split at hst
        · rename_i res s2 he
          injection hst with hst; subst hst
          have hlen : (s.ds.take p.eff.1).length = p.eff.1 := by simp; omega
          obtain ⟨hres, hrs2, hax2, _⟩ := execPrim_ok hlen he
          have hx : p ≠ .exit := by intro e; subst e; exact execPrim_exit he
          simp only [Option.bind_eq_bind, Option.bind_some, if_neg hx] at hss
          cases hss
          obtain ⟨hsr, hlr⟩ := prim_sound (o := ⟨none, f.word, f.pc, ph.core s.step⟩) hfetch
            (SL_take_both p.eff.1 hsd) (by simp; omega) hlen hm he
          have hrsx : s2.rs = f :: rest := hrs2
          simp only [St.setTop, hrsx]
          refine mv { f with pc := f.pc + 1 } { ls with ds := mres ++ ls.ds.drop p.eff.1 } (by simp) rfl rfl rfl rfl
            (SL_append hsr hlr (SL_drop _ hsd)) (by simp only [hax2]; exact hsa) hsl (by simp [hres]; omega)
            (below_push res (by omega)) (by simp only [hax2]; omega) (by simp only [hax2])
        · cases hst
        · cases hst
    | lit n =>
      dsimp only at hst
      simp only [succs] at hss; cases hss
      injection hst with hst; subst hst
      simp only [St.setTop]
      exact mv { f with pc := f.pc + 1 } { ls with ds := L_LITERAL :: ls.ds } (by simp) rfl rfl rfl rfl
        ⟨sound_origin (o := ⟨none, f.word, f.pc, ph.core s.step⟩) (by simp) hfetch, hsd⟩ hsa hsl
        (by simp; omega) (below_cons _ hb1) ha1 rfl
    | str i =>
      dsimp only at hst
      simp only [succs] at hss; cases hss
      split at hst
      · cases hst
      · injection hst with hst; subst hst
        simp only [St.setTop]
        refine mv { f with pc := f.pc + 1 } { ls with ds := 0 :: 0 :: ls.ds } (by simp) rfl rfl rfl rfl
          ⟨sound_zero _, sound_zero _, hsd⟩ hsa hsl (by simp; omega) ?_ ha1 rfl
        rw [below_cons _ (by simp; omega), below_cons _ hb1]
    | pick n =>
      dsimp only at hst
      simp only [succs] at hss
      cases hm : ls.ds[n]? with
      | none => rw [hm] at hss; cases hss
      | some m =>
        rw [hm] at hss; simp at hss; subst hss
        obtain ⟨v, hv, hsv⟩ := SL_getElem hsd hm
        rw [hv] at hst; dsimp only at hst
        injection hst with hst; subst hst
        simp only [St.setTop]
        exact mv { f with pc := f.pc + 1 } { ls with ds := m :: ls.ds } (by simp) rfl rfl rfl rfl
          ⟨sound_tag _ _ hsv, hsd⟩ hsa hsl (by simp; omega) (below_cons _ hb1) ha1 rfl
    | tor =>
      dsimp only at hst
      simp only [Sporos.hstep] at hr
      have h1 : 1 ≤ h.d := by
        by_cases e : 1 ≤ h.d
        · exact e
        · rw [if_neg e] at hr; cases hr
      simp only [succs] at hss
      cases hlsd : ls.ds with
      | nil => rw [hlsd] at hss; simp at hss
      | cons m lr =>
        rw [hlsd] at hss hsd; simp at hss; subst hss
        cases hds : s.ds with
        | nil => rw [hds] at hsd; exact hsd.elim
        | cons v rr =>
          rw [hds] at hsd hst; dsimp only at hst
          injection hst with hst; subst hst
          simp only [St.setTop]
          refine mv { f with pc := f.pc + 1 } { ls with ds := lr, rs := m :: ls.rs } (by simp) rfl rfl rfl rfl
            hsd.2 ⟨sound_tag _ _ hsd.1, hsa⟩ hsl ?_ ?_ (by simp; omega) (below_cons _ ha1)
          · show f.base ≤ rr.length
            rw [hds] at hd; simp at hd; omega
          · show below rr f.base = below s.ds f.base
            rw [hds] at hd ⊢; simp at hd; exact below_tail rfl (by omega)
    | fromr =>
      dsimp only at hst
      simp only [Sporos.hstep] at hr
      have h1 : 1 ≤ h.a := by
        by_cases e : 1 ≤ h.a
        · exact e
        · rw [if_neg e] at hr; cases hr
      simp only [succs] at hss
      cases hlsr : ls.rs with
      | nil => rw [hlsr] at hss; simp at hss
      | cons m lr =>
        rw [hlsr] at hss hsa; simp at hss; subst hss
        cases hax : s.aux with
        | nil => rw [hax] at hsa; exact hsa.elim
        | cons v rr =>
          rw [hax] at hsa hst; dsimp only at hst
          injection hst with hst; subst hst
          simp only [St.setTop]
          refine mv { f with pc := f.pc + 1 } { ls with ds := m :: ls.ds, rs := lr } (by simp) rfl rfl rfl rfl
            ⟨sound_tag _ _ hsa.1, hsd⟩ hsa.2 hsl (by simp; omega) (below_cons _ hb1) ?_ ?_
          · show f.abase ≤ rr.length
            rw [hax] at ha; simp at ha; omega
          · show below rr f.abase = below s.aux f.abase
            rw [hax] at ha ⊢; simp at ha; exact below_tail rfl (by omega)
    | rfetch =>
      dsimp only at hst
      simp only [succs] at hss
      cases hlsr : ls.rs with
      | nil => rw [hlsr] at hss; simp at hss
      | cons m lr =>
        rw [hlsr] at hss hsa; simp at hss; subst hss
        cases hax : s.aux with
        | nil => rw [hax] at hsa; exact hsa.elim
        | cons v rr =>
          rw [hax] at hsa hst; dsimp only at hst
          injection hst with hst; subst hst
          simp only [St.setTop]
          refine mv { f with pc := f.pc + 1 } { ls with ds := m :: ls.ds } (by simp [hlsr]) rfl rfl rfl rfl
            ⟨sound_tag _ _ hsa.1, hsd⟩ (by rw [hlsr]; exact hsa) hsl (by simp; omega) (below_cons _ hb1)
            (by rw [hax] at ha1; exact ha1) (by rw [hax])
    | locget i =>
      dsimp only at hst
      simp only [succs] at hss
      cases hm : ls.locs[i]? with
      | none => rw [hm] at hss; cases hss
      | some m =>
        rw [hm] at hss; simp at hss; subst hss
        obtain ⟨v, hv, hsv⟩ := SL_getElem hsl hm
        rw [hv] at hst; dsimp only at hst
        injection hst with hst; subst hst
        simp only [St.setTop]
        exact mv { f with pc := f.pc + 1 } { ls with ds := m :: ls.ds } (by simp) rfl rfl rfl rfl
          ⟨sound_tag _ _ hsv, hsd⟩ hsa hsl (by simp; omega) (below_cons _ hb1) ha1 rfl
    | locset i =>
      dsimp only at hst
      simp only [Sporos.hstep] at hr
      have h1 : 1 ≤ h.d := by
        by_cases e : 1 ≤ h.d ∧ i < wd.locals
        · exact e.1
        · rw [if_neg e] at hr; cases hr
      simp only [succs] at hss
      cases hlsd : ls.ds with
      | nil => rw [hlsd] at hss; simp at hss
      | cons m lr =>
        rw [hlsd] at hss hsd; simp only [List.head?_cons, Option.bind_eq_bind, Option.bind_some] at hss
        split at hss
        · cases hss
          cases hds : s.ds with
          | nil => rw [hds] at hsd; exact hsd.elim
          | cons v rr =>
            rw [hds] at hsd hst; dsimp only at hst
            split at hst
            · injection hst with hst; subst hst
              simp only [St.setTop]
              refine mv { f with pc := f.pc + 1, locs := f.locs.set i (tag s.pc ⟨none, f.word, f.pc, ph.core s.step⟩ v) }
                { ls with ds := (m :: lr).drop 1, locs := ls.locs.set i m } (by simp) rfl rfl rfl rfl
                (by simpa using hsd.2) hsa (SL_set hsl (sound_tag _ _ hsd.1)) ?_ ?_ ha1 rfl
              · show f.base ≤ rr.length
                rw [hds] at hd; simp at hd; omega
              · show below rr f.base = below s.ds f.base
                rw [hds] at hd ⊢; simp at hd; exact below_tail rfl (by omega)
            · cases hst
        · cases hss
    | jmp t =>
      dsimp only at hst
      simp only [succs] at hss; cases hss
      injection hst with hst; subst hst
      simp only [St.setTop]
      exact mv { f with pc := t } ls (by simp) rfl rfl rfl rfl hsd hsa hsl hb1 rfl ha1 rfl
    | jz t =>
      dsimp only at hst
      simp only [Sporos.hstep] at hr
      have h1 : 1 ≤ h.d := by
        by_cases e : 1 ≤ h.d ∧ wd.ann.lookup t = some ⟨h.d - 1, h.a⟩
        · exact e.1
        · rw [if_neg e] at hr; cases hr
      simp only [succs] at hss
      cases hlsd : ls.ds with
      | nil => rw [hlsd] at hss; simp at hss
      | cons m lr =>
        rw [hlsd] at hss hsd; simp at hss; subst hss
        cases hds : s.ds with
        | nil => rw [hds] at hsd; exact hsd.elim
        | cons c rr =>
          rw [hds] at hsd hst; dsimp only at hst
          injection hst with hst; subst hst
          simp only [St.setTop]
          have hbr : f.base ≤ rr.length := by rw [hds] at hd; simp at hd; omega
          have hbe : below rr f.base = below s.ds f.base := by rw [hds]; exact below_tail rfl hbr
          split
          · exact mv { f with pc := t } { ls with ds := lr } (by simp) rfl rfl rfl rfl hsd.2 hsa hsl hbr hbe ha1 rfl
          · exact mv { f with pc := f.pc + 1 } { ls with ds := lr } (by simp) rfl rfl rfl rfl hsd.2 hsa hsl hbr hbe ha1 rfl
    | jnz t =>
      dsimp only at hst
      simp only [Sporos.hstep] at hr
      have h1 : 1 ≤ h.d := by
        by_cases e : 1 ≤ h.d ∧ wd.ann.lookup t = some ⟨h.d - 1, h.a⟩
        · exact e.1
        · rw [if_neg e] at hr; cases hr
      simp only [succs] at hss
      cases hlsd : ls.ds with
      | nil => rw [hlsd] at hss; simp at hss
      | cons m lr =>
        rw [hlsd] at hss hsd; simp at hss; subst hss
        cases hds : s.ds with
        | nil => rw [hds] at hsd; exact hsd.elim
        | cons c rr =>
          rw [hds] at hsd hst; dsimp only at hst
          injection hst with hst; subst hst
          simp only [St.setTop]
          have hbr : f.base ≤ rr.length := by rw [hds] at hd; simp at hd; omega
          have hbe : below rr f.base = below s.ds f.base := by rw [hds]; exact below_tail rfl hbr
          split
          · exact mv { f with pc := f.pc + 1 } { ls with ds := lr } (by simp) rfl rfl rfl rfl hsd.2 hsa hsl hbr hbe ha1 rfl
          · exact mv { f with pc := t } { ls with ds := lr } (by simp) rfl rfl rfl rfl hsd.2 hsa hsl hbr hbe ha1 rfl
    | call w =>
      dsimp only at hst
      simp only [Sporos.hstep] at hr
      cases hcwd : pr.words[w]? with
      | none => rw [hcwd] at hst; cases hst
      | some c =>
        rw [hcwd] at hr hst; dsimp only at hr hst
        have hin : c.ins ≤ h.d := by
          by_cases e : c.ins ≤ h.d
          · exact e
          · rw [if_neg e] at hr; cases hr
        have hlenD : c.ins ≤ s.ds.length := by omega
        rw [if_neg (by omega)] at hst
        injection hst with hst; subst hst
        simp only [succs, hcwd, Option.bind_eq_bind, Option.bind_some] at hss
        split at hss
        · cases hss
        injection hss with hss; subst hss
        have hmem : (f.pc + 1, ({ ls with ds := resMasks sigs w c ++ ls.ds.drop c.ins } : LS)) ∈
            [(f.pc + 1, { ls with ds := (match sigs[w]? with
                | some (_, os) => os.reverse
                | none => List.replicate c.outs 0) ++ ls.ds.drop c.ins })] := List.mem_singleton.mpr rfl
        obtain ⟨s'', h'', hle⟩ := hpost _ _ hmem
        obtain ⟨l1, l2, l3⟩ := leS_parts hle
        obtain ⟨hpfc, _⟩ := labelsOk_word hl hcwd
        obtain ⟨hposc, _⟩ := checkWord_entry (checkProg_word hp hcwd)
        obtain ⟨s0, h0, hle0⟩ := postFix_entry hpfc hposc
        obtain ⟨e1, e2, e3⟩ := leS_parts hle0
        have hent : SL pr (entryState (sigs.getD w ([], [])) c).ds s.ds := by
          cases hsw : sigs[w]? with
          | none =>
            have hg : sigs.getD w ([], []) = ([], []) := by simp [hsw]
            rw [hg]; simp only [entryState]
            split
            · rename_i e1'
              have : ([0] : List Nat) = List.replicate 1 0 := rfl
              simp only [List.reverse_nil]; rw [this]
              exact SL_replicate_zero (by simp at e1'; omega)
            · exact SL_replicate_zero hlenD
          | some sg =>
            obtain ⟨ps, os⟩ := sg
            have hg : sigs.getD w ([], []) = (ps, os) := by simp [hsw]
            obtain ⟨hi1, _⟩ := sigOk_word hsig hsw hcwd
            rw [hg]; simp only [entryState, hi1, if_true]
            have hob' := hobl
            simp only [obliged, hsw] at hob'
            have hle' := leL_reverse (meets_leL hob')
            rw [List.reverse_reverse] at hle'
            have hX := SL_le hle' (SL_take ps.length (SL_drop 1 hsd))
            cases hds : s.ds with
            | nil => rw [hds] at hlenD; simp at hlenD; omega
            | cons v0 rr => rw [hds] at hX; exact ⟨sound_zero _, by simpa using hX⟩
        have hrl := resMasks_length hsig hcwd
        have hc2 : ChainL sigs pr s.ds s.aux { f with pc := f.pc + 1 } rest :=
          chainL_congr (u := f) rfl rfl rfl (fun _ _ => rfl) (fun _ _ => rfl) hcl
        unfold LInv
        refine ⟨⟨s0, h0, SL_le e1 hent, SL_le e2 (by simp [entryState]),
          SL_le e3 (by simp only [entryState]; exact SL_replicate_zero (by simp))⟩, ?_⟩
        refine ⟨⟨by simp; omega, by simp; omega, c, s'', hcwd, h'', ?_, ?_, ?_, SL_le l3 hsl⟩,
          hc2⟩
        · have := leL_take c.outs l1
          rwa [List.take_left' hrl] at this
        · have := leL_drop c.outs l1
          rw [List.drop_left' hrl] at this
          have hb : below s.ds (s.ds.length - c.ins) = s.ds.drop c.ins := by
            simp only [below]; congr 1; omega
          simp only [hb]
          exact SL_le this (SL_drop _ hsd)
        · simp only [below, Nat.sub_self, List.drop_zero]
          exact SL_le l2 hsa
    | ret =>
      dsimp only at hst
      simp only [Sporos.hstep] at hr
      have hh0 : h = ⟨wd.outs, 0⟩ := by
        by_cases e : h = ⟨wd.outs, 0⟩
        · exact e
        · rw [if_neg e] at hr; cases hr
      cases rest with
      | nil => cases hst
      | cons g r' =>
        dsimp only at hst
        injection hst with hst; subst hst
        obtain ⟨⟨hgb, hga, wu, lsg, hwu, hlsg, hle, hdrop, hrsg, hlocg⟩, hc'⟩ := hcl
        rw [hw] at hwu; cases hwu
        rw [hh0] at hd ha; simp at hd ha
        unfold LInv
        refine ⟨⟨lsg, hlsg, ?_, ?_, hlocg⟩, hc'⟩
        · have hbd : below s.ds f.base = s.ds.drop wd.outs := by
            simp only [below]; congr 1; omega
          rw [hbd] at hdrop
          refine SL_take_drop wd.outs (SL_le hle ?_) hdrop
          cases hsw : sigs[f.word]? with
          | none =>
            simp only [resMasks, hsw]; exact SL_replicate_zero (by omega)
          | some sg =>
            obtain ⟨ps, os⟩ := sg
            simp only [resMasks, hsw]
            have hg : sigs.getD f.word ([], []) = (ps, os) := by simp [hsw]
            rw [hg] at hobl
            simp only [obliged] at hobl
            have hle' := leL_reverse (meets_leL hobl)
            rw [List.reverse_reverse] at hle'
            exact SL_le hle' (SL_take _ hsd)
        · have : below s.aux f.abase = s.aux := by simp [below, ha]
          rw [this] at hrsg; exact hrsg


/-! ### Whole runs -/

theorem init_linv {sigs : List Sig} (hp : checkProg pr = true) (hl : labelsOk sigs pr = true)
    (msize : Nat) (inp : List Nat) : LInv sigs pr (init pr msize inp) := by
  have hp' := hp
  simp only [checkProg, Bool.and_eq_true] at hp'
  cases hm : pr.words[pr.main]? with
  | none => rw [hm] at hp'; simp at hp'
  | some m =>
    rw [hm] at hp'
    have h0 : m.ins = 0 := by simpa using hp'.2
    obtain ⟨hpos, _⟩ := checkWord_entry (checkProg_word hp hm)
    obtain ⟨hpf, _⟩ := labelsOk_word hl hm
    obtain ⟨s0, hs0, hle⟩ := postFix_entry hpf hpos
    obtain ⟨e1, e2, e3⟩ := leS_parts hle
    unfold LInv init
    simp only [hm]
    refine ⟨⟨s0, hs0, ?_, ?_, ?_⟩, trivial⟩
    · have := leL_length e1
      simp [entryState, h0] at this
      rw [this]; trivial
    · have := leL_length e2
      simp [entryState] at this
      rw [this]; trivial
    · exact SL_le e3 (by simp only [entryState]; exact SL_replicate_zero (by simp))

theorem run_labels_from {sigs : List Sig} (ph : Phys) (hp : checkProg pr = true) (hl : labelsOk sigs pr = true) :
    ∀ (n : Nat) (s : St), Inv pr s → LInv sigs pr s →
      ∀ s', run pr ph n s = .next s' → LInv sigs pr s' := by
  intro n
  induction n with
  | zero => intro s _ hL s' h; simp only [run] at h; injection h with h; subst h; exact hL
  | succ n ih =>
    intro s hi hL s' h
    simp only [run] at h
    have hs := step_safe pr ph hp s hi
    cases hstp : step pr ph s with
    | next t =>
      rw [hstp] at h hs
      exact ih t hs (step_labels ph hp hl hi hL hstp) s' h
    | halt c o => rw [hstp] at h; cases h
    | fail e => rw [hstp] at h; cases h

/-- **Soundness of the labels.** In a program that `checkProg` and `labelsOk`
accept, started on any input with any physical world, every state the run
reaches satisfies `LInv`: at every frame of the call stack, every bit of every
mask the analysis gives a slot is the class of some origin in that slot's
dynamic provenance. -/
theorem labels_sound (pr : Prog) (ph : Phys) (sigs : List Sig) (hp : checkProg pr = true)
    (hl : labelsOk sigs pr = true) (msize : Nat) (inp : List Nat) (n : Nat) (s : St)
    (h : run pr ph n (init pr msize inp) = .next s) : LInv sigs pr s :=
  run_labels_from ph hp hl n _ (init_inv pr hp msize inp) (init_linv hp hl msize inp) s h

theorem instrClass_bit0 {i : Instr} (h : (instrClass i).testBit 0 = true) : i = .prim .sensor := by
  cases i with
  | prim p => cases p <;> simp_all [instrClass, L_MEASURED, L_INPUT, L_CLOCK]
  | lit n => simp [instrClass, L_LITERAL] at h
  | _ => simp [instrClass] at h

/-- The headline case: a data-stack slot of the running word whose mask says
`measured` holds a value whose provenance names a `sensor` instruction of the
program. -/
theorem measured_sound (pr : Prog) (ph : Phys) (sigs : List Sig) (hp : checkProg pr = true)
    (hl : labelsOk sigs pr = true) (msize : Nat) (inp : List Nat) (n : Nat) (s : St)
    (h : run pr ph n (init pr msize inp) = .next s) {f : Frame} {rest : List Frame} (hrs : s.rs = f :: rest) :
    ∃ ls, (states sigs pr f.word)[f.pc]? = some (some ls) ∧
      ∀ (i m : Nat), ls.ds[i]? = some m → m &&& L_MEASURED = L_MEASURED →
        ∃ v : Val, s.ds[i]? = some v ∧ ∃ o : Origin, o ∈ v.p ∧ fetch pr o.word o.ins = some (.prim .sensor) := by
  have hL := labels_sound pr ph sigs hp hl msize inp n s h
  unfold LInv at hL; rw [hrs] at hL
  obtain ⟨⟨ls, hls, hsd, _, _⟩, _⟩ := hL
  refine ⟨ls, hls, fun i m hm hbit => ?_⟩
  obtain ⟨v, hv, hsv⟩ := SL_getElem hsd hm
  have hb0 : m.testBit 0 = true := by
    have := congrArg (fun x => x.testBit 0) hbit
    simp [L_MEASURED] at this; simp [Nat.testBit_zero, this]
  obtain ⟨o, ho, hc⟩ := hsv 0 hb0
  refine ⟨v, hv, o, ho, ?_⟩
  unfold originClass at hc
  split at hc
  · rename_i i' hf; rw [hf, instrClass_bit0 hc]
  · simp at hc

end Sporos.Labels
