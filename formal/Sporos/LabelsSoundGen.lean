/-
N-21 v3, step 2: `labels_sound`, generalised (founder decision 2026-12-07).

## The provenance discipline `labels_sound` uses (step 1)

Read off `Sporos/LabelsSound.lean` (main @ 5a113f018). The proof of
`step_labels` touches a value only through its provenance `v.p`, and only
through these facts about one `step`:

* D1 (`execPrim_generic`, LabelsSound.lean:304): a result of a non-passing
  primitive contains every origin of every operand, and an origin naming the
  executing instruction (same `word`, `ins`).
* D2 (`prim_sound`, `true` branch, LabelsSound.lean:340-375; `sound_tag`,
  LabelsSound.lean:79): a result of a passing primitive (`dup` ... `tuck`,
  `provget`, `confget`, `demand`) contains the origins of the operand it moves.
* D3 (`lit` case, LabelsSound.lean:627): `lit` pushes a value with an origin
  naming the `lit` instruction.
* D4 (`pick`, `tor`, `fromr`, `rfetch`, `locget`, `locset` cases,
  LabelsSound.lean:645-765; `locset` at 735): the moved value contains the origins of its source.
* D5 (`str`, `call`, entry: LabelsSound.lean:635, 817, 926): no claim (mask 0),
  so nothing is required of the values pushed or of a callee's locals.
* D6 (`below_push`, `below_cons`, `below_tail`, `chainL_congr`,
  LabelsSound.lean:498-527): slots below the running frame are untouched.
* D7 (`execPrim_ok`, Safe.lean:68): a primitive leaves `rs` and `aux` alone and
  pushes `p.eff.2` results; heights (`Inv`) are the frame skeleton.

D1-D7 are all statements about what *one* call of `Sporos.step` does to the
provenances it is given; none reads `St.pc` as such (the context label is only
ever a superset contributor). So the discipline used here is the one-step
*skeleton simulation into `step`*: a lifted machine meets it when every lifted
step is mirrored by a `step` (under some physical world) of its view, landing on
a state with the same provenance skeleton (`pskel`: the provenances of the data
and auxiliary stacks and, per frame, word, pc, bases and the provenances of the
locals) as the view of the lifted successor. `LInv` and `Inv` depend on nothing
else (`linv_skel`, `inv_skel`), so D1-D7 transfer to every such machine.
-/
import Sporos.LabelsSound

namespace Sporos.Labels

open Sporos

variable {pr : Prog}

/-! ### What `LInv` and `Inv` read of a state -/

def frameKey (f : Frame) : Nat × Nat × Nat × Nat × List Prov :=
  (f.word, f.pc, f.base, f.abase, f.locs.map Val.p)

/-- The provenance skeleton of a state. -/
def pskel (s : St) : List Prov × List Prov × List (Nat × Nat × Nat × Nat × List Prov) :=
  (s.ds.map Val.p, s.aux.map Val.p, s.rs.map frameKey)

theorem SL_congr {ms : List Nat} {vs vs' : List Val} (he : vs.map Val.p = vs'.map Val.p)
    (h : SL pr ms vs) : SL pr ms vs' := by
  induction ms generalizing vs vs' with
  | nil => trivial
  | cons m ms ih =>
    cases vs with
    | nil => exact h.elim
    | cons v vr =>
      cases vs' with
      | nil => simp at he
      | cons v' vr' =>
        simp only [List.map_cons, List.cons.injEq] at he
        exact ⟨sound_sub (fun x hx => by rw [← he.1]; exact hx) h.1, ih he.2 h.2⟩

theorem below_map {vs vs' : List Val} (he : vs.map Val.p = vs'.map Val.p) (b : Nat) :
    (below vs b).map Val.p = (below vs' b).map Val.p := by
  have hl : vs.length = vs'.length := by simpa using congrArg List.length he
  simp only [below, List.map_drop, he, hl]

theorem chainL_skel {sigs : List Sig} {D A D' A' : List Val} (hD : D.map Val.p = D'.map Val.p)
    (hA : A.map Val.p = A'.map Val.p) {rest : List Frame} :
    ∀ {u u' : Frame} {rest' : List Frame}, frameKey u = frameKey u' →
      rest.map frameKey = rest'.map frameKey →
      ChainL sigs pr D A u rest → ChainL sigs pr D' A' u' rest' := by
  induction rest with
  | nil =>
    intro u u' rest' _ hr _
    cases rest' with
    | nil => trivial
    | cons _ _ => simp at hr
  | cons g rest ih =>
    intro u u' rest' hu hr h
    cases rest' with
    | nil => simp at hr
    | cons g' rest' =>
      simp only [List.map_cons, List.cons.injEq] at hr
      obtain ⟨hg0, hr⟩ := hr
      obtain ⟨⟨hgb, hga, wu, ls, hwu, hls, hle, hd, hrr, hloc⟩, hc⟩ := h
      have hu' := hu
      have hg := hg0
      simp only [frameKey, Prod.mk.injEq] at hu' hg
      obtain ⟨hu1, _, hu3, hu4, _⟩ := hu'
      obtain ⟨hg1, hg2, hg3, hg4, hg5⟩ := hg
      refine ⟨⟨?_, ?_, wu, ls, ?_, ?_, ?_, ?_, ?_, SL_congr hg5 hloc⟩, ih hg0 hr hc⟩
      · rw [← hg3, ← hu3]; exact hgb
      · rw [← hg4, ← hu4]; exact hga
      · rw [← hu1]; exact hwu
      · rw [← hg1, ← hg2]; exact hls
      · rw [← hu1]; exact hle
      · rw [← hu3]; exact SL_congr (below_map hD _) hd
      · rw [← hu4]; exact SL_congr (below_map hA _) hrr

/-- `LInv` reads only the provenance skeleton. -/
theorem linv_skel {sigs : List Sig} {X Y : St} (he : pskel X = pskel Y) (h : LInv sigs pr X) :
    LInv sigs pr Y := by
  simp only [pskel, Prod.mk.injEq] at he
  obtain ⟨hd, ha, hr⟩ := he
  unfold LInv at h ⊢
  cases hx : X.rs with
  | nil => rw [hx] at h; exact h.elim
  | cons f rest =>
    rw [hx] at h hr
    cases hy : Y.rs with
    | nil => rw [hy] at hr; simp at hr
    | cons f' rest' =>
      rw [hy] at hr
      simp only [List.map_cons, List.cons.injEq] at hr
      obtain ⟨hf0, hr⟩ := hr
      obtain ⟨⟨ls, hls, hsd, hsa, hsl⟩, hc⟩ := h
      have hf := hf0
      simp only [frameKey, Prod.mk.injEq] at hf
      obtain ⟨h1, h2, _, _, h5⟩ := hf
      exact ⟨⟨ls, by rw [← h1, ← h2]; exact hls, SL_congr hd hsd, SL_congr ha hsa, SL_congr h5 hsl⟩,
        chainL_skel hd ha hf0 hr hc⟩

theorem frameOK_skel {f f' : Frame} {d a : Nat} (hk : frameKey f = frameKey f') (h : FrameOK pr f d a) :
    FrameOK pr f' d a := by
  simp only [frameKey, Prod.mk.injEq] at hk
  obtain ⟨h1, h2, h3, h4, h5⟩ := hk
  obtain ⟨wd, hh, hw, ht, hpc, hd, ha, hl⟩ := h
  have hl' : f'.locs.length = f.locs.length := by simpa using (congrArg List.length h5).symm
  refine ⟨wd, hh, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [← h1]; exact hw
  · rw [← h1, ← h2]; exact ht
  · rw [← h2]; exact hpc
  · rw [← h3]; exact hd
  · rw [← h4]; exact ha
  · rw [hl']; exact hl

theorem chain_skel {rest : List Frame} :
    ∀ {u u' : Frame} {rest' : List Frame}, frameKey u = frameKey u' →
      rest.map frameKey = rest'.map frameKey → Chain pr u rest → Chain pr u' rest' := by
  induction rest with
  | nil =>
    intro u u' rest' _ hr _
    cases rest' with
    | nil => trivial
    | cons _ _ => simp at hr
  | cons g rest ih =>
    intro u u' rest' hu hr h
    cases rest' with
    | nil => simp at hr
    | cons g' rest' =>
      simp only [List.map_cons, List.cons.injEq] at hr
      obtain ⟨hg0, hr⟩ := hr
      obtain ⟨⟨wu, hwu, hok⟩, hc⟩ := h
      have hu' := hu
      simp only [frameKey, Prod.mk.injEq] at hu'
      obtain ⟨h1, _, h3, h4, _⟩ := hu'
      refine ⟨⟨wu, by rw [← h1]; exact hwu, ?_⟩, ih hg0 hr hc⟩
      rw [← h3, ← h4]; exact frameOK_skel hg0 hok

/-- `Inv` reads only the provenance skeleton (in fact only its lengths). -/
theorem inv_skel {X Y : St} (he : pskel X = pskel Y) (h : Inv pr X) : Inv pr Y := by
  simp only [pskel, Prod.mk.injEq] at he
  obtain ⟨hd, ha, hr⟩ := he
  have hdl : X.ds.length = Y.ds.length := by simpa using congrArg List.length hd
  have hal : X.aux.length = Y.aux.length := by simpa using congrArg List.length ha
  unfold Inv at h ⊢
  cases hx : X.rs with
  | nil => rw [hx] at h; exact h.elim
  | cons f rest =>
    rw [hx] at h hr
    cases hy : Y.rs with
    | nil => rw [hy] at hr; simp at hr
    | cons f' rest' =>
      rw [hy] at hr
      simp only [List.map_cons, List.cons.injEq] at hr
      obtain ⟨hf0, hr⟩ := hr
      obtain ⟨hok, hc⟩ := h
      exact ⟨by rw [← hdl, ← hal]; exact frameOK_skel hf0 hok, chain_skel hf0 hr hc⟩

/-! ### The generic theorem (step 2) -/

/-- `n` steps of a relation. -/
def Iter {A : Type} (R : A → A → Prop) : Nat → A → A → Prop
  | 0, a, b => b = a
  | n + 1, a, b => ∃ c, R a c ∧ Iter R n c b

/-- **`labels_sound`, generalised.** Any lifted machine (states `A`, steps `R`,
a side invariant `I`) whose steps meet the discipline — each lifted step is
mirrored by a `Sporos.step` of the view, under some physical world, onto a state
with the provenance skeleton of the view of the lifted successor — keeps the
labels sound along every run from a state where they hold. -/
theorem labels_sound_gen {A : Type} {sigs : List Sig} (hp : checkProg pr = true)
    (hl : labelsOk sigs pr = true) (view : A → St) (R : A → A → Prop) (I : A → Prop)
    (hdisc : ∀ a b, R a b → I a → Inv pr (view a) →
      I b ∧ ∃ (ph' : Phys) (v : St), step pr ph' (view a) = .next v ∧ pskel v = pskel (view b)) :
    ∀ (n : Nat) (a b : A), I a → Inv pr (view a) → LInv sigs pr (view a) → Iter R n a b →
      I b ∧ Inv pr (view b) ∧ LInv sigs pr (view b) := by
  intro n
  induction n with
  | zero =>
    intro a b hI hi hL h
    simp only [Iter] at h; subst h; exact ⟨hI, hi, hL⟩
  | succ n ih =>
    intro a b hI hi hL h
    obtain ⟨c, hac, hcb⟩ := h
    obtain ⟨hIc, ph', v, hst, hsk⟩ := hdisc a c hac hI hi
    have hiv : Inv pr v := by
      have := step_safe pr ph' hp _ hi
      rw [hst] at this; exact this
    exact ih c b hIc (inv_skel hsk hiv) (linv_skel hsk (step_labels ph' hp hl hi hL hst)) hcb

theorem run_iter (ph : Phys) :
    ∀ (n : Nat) (s s' : St), run pr ph n s = .next s' → Iter (fun a b => step pr ph a = .next b) n s s' := by
  intro n
  induction n with
  | zero =>
    intro s s' h
    simp only [run] at h; injection h with h
    simp only [Iter]; exact h.symm
  | succ n ih =>
    intro s s' h
    simp only [run] at h
    cases hs : step pr ph s with
    | next t => rw [hs] at h; exact ⟨t, hs, ih t s' h⟩
    | halt c o => rw [hs] at h; cases h
    | fail e => rw [hs] at h; cases h

/-! ### Instance `p` (step 3): the current statement, re-derived -/

/-- Regression: `labels_sound` (LabelsSound.lean) reproduced from
`labels_sound_gen` with the view the identity. -/
theorem labels_sound_viaGen (pr : Prog) (ph : Phys) (sigs : List Sig) (hp : checkProg pr = true)
    (hl : labelsOk sigs pr = true) (msize : Nat) (inp : List Nat) (n : Nat) (s : St)
    (h : run pr ph n (init pr msize inp) = .next s) : LInv sigs pr s :=
  (labels_sound_gen (A := St) hp hl id (fun a b => step pr ph a = .next b) (fun _ => True)
    (fun _ b hab _ _ => ⟨trivial, ph, b, hab, rfl⟩) n _ s trivial (init_inv pr hp msize inp)
    (init_linv hp hl msize inp) (run_iter ph n _ s h)).2.2

/-- The two statements are the same proposition. -/
example : (∀ (pr : Prog) (ph : Phys) (sigs : List Sig) (_ : checkProg pr = true)
    (_ : labelsOk sigs pr = true) (msize : Nat) (inp : List Nat) (n : Nat) (s : St)
    (_ : run pr ph n (init pr msize inp) = .next s), LInv sigs pr s) := labels_sound

#print axioms linv_skel
#print axioms inv_skel
#print axioms labels_sound_gen
#print axioms run_iter
#print axioms labels_sound_viaGen

end Sporos.Labels
