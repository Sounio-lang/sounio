/-
N-21 v3, step 5: the labels are sound for the data lineage.

Instance `d` of `labels_sound_gen`: the lifted machine is `stepL` on
`St × Shadow`, its view is `view s sh` (the real words, the lineage as
provenance), its side invariant is `Shape`. The discipline holds because the
view takes the step `dStep` reads its shadow from (`dStep_eq`), and re-projecting
that step onto the next real state keeps its provenance skeleton
(`pskel_view_shadowOf`). Slot alignment comes from the shape lemma.

`labels_sound_lineage`: in a program that `checkProg` and `labelsOk` accept,
started on any input with any physical world, at every step every mask bit the
analysis gives a slot (data stack, auxiliary stack, locals, suspended callers
included) is the class of some origin in that slot's LINEAGE. This is not a
corollary of `labels_sound`, since the lineage is contained in the provenance.
-/
import Sporos.ShadowAlign

namespace Sporos.Shadow

open Sporos Sporos.Labels

theorem viewFrames_frameKey : ∀ {rs vs : List Frame}, rs.map key0 = vs.map key0 →
    (viewFrames rs (vs.map fun f => f.locs.map Val.p)).map frameKey = vs.map frameKey
  | [], [], _ => rfl
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h
  | f :: rs, g :: vs, h => by
    simp only [List.map_cons, List.cons.injEq] at h
    obtain ⟨h1, h2⟩ := h
    simp only [List.map_cons, viewFrames]
    rw [viewFrames_frameKey h2]
    simp only [key0, Prod.mk.injEq] at h1
    obtain ⟨e1, e2, e3, e4, e5⟩ := h1
    simp only [frameKey, e1, e2, e3, e4, zipP_map e5.symm]

/-- Re-projecting an aligned step onto the real state keeps its skeleton. -/
theorem pskel_view_shadowOf {s' v : St} (ha : Aligned s' v) : pskel (view s' (shadowOf v)) = pskel v := by
  obtain ⟨h1, h2, h3, _⟩ := ha
  simp only [pskel, Prod.mk.injEq]
  refine ⟨?_, ?_, ?_⟩
  · show (zipP s'.ds (v.ds.map Val.p)).map Val.p = v.ds.map Val.p
    exact zipP_map h1.symm
  · show (zipP s'.aux (v.aux.map Val.p)).map Val.p = v.aux.map Val.p
    exact zipP_map h2.symm
  · show (viewFrames s'.rs (v.rs.map fun f => f.locs.map Val.p)).map frameKey = v.rs.map frameKey
    exact viewFrames_frameKey h3

theorem aligned_refl (s : St) : Aligned s s := ⟨rfl, rfl, rfl, rfl⟩

/-- The lifted step relation. -/
def RL (pr : Prog) (ph : Phys) (a b : St × Shadow) : Prop := stepL pr ph a.1 a.2 = .next b.1 b.2

theorem runL_iter (pr : Prog) (ph : Phys) :
    ∀ (n : Nat) (s : St) (sh : Shadow) (s' : St) (sh' : Shadow), runL pr ph n s sh = .next s' sh' →
      Iter (RL pr ph) n (s, sh) (s', sh') := by
  intro n
  induction n with
  | zero =>
    intro s sh s' sh' h
    simp only [runL] at h; injection h with h1 h2; subst h1; subst h2
    simp only [Iter]
  | succ n ih =>
    intro s sh s' sh' h
    simp only [runL] at h
    cases hs : stepL pr ph s sh with
    | next t th => rw [hs] at h; exact ⟨(t, th), hs, ih t th s' sh' h⟩
    | halt c o d => rw [hs] at h; cases h
    | fail e => rw [hs] at h; cases h

/-- The discipline of `labels_sound_gen`, for the lineage. -/
theorem disc_lineage (pr : Prog) (ph : Phys) :
    ∀ a b : St × Shadow, RL pr ph a b → Shape a.1 a.2 → Inv pr (view a.1 a.2) →
      Shape b.1 b.2 ∧ ∃ (ph' : Phys) (v : St), step pr ph' (view a.1 a.2) = .next v ∧
        pskel v = pskel (view b.1 b.2) := by
  intro a b hab hS _
  obtain ⟨hst, hsh⟩ := stepL_next hab
  obtain ⟨v, hv, ha, hd⟩ := dStep_eq hS hst
  rw [hsh, hd]
  exact ⟨shape_of_aligned ha, physD ph a.1, v, hv, (pskel_view_shadowOf ha).symm⟩

/-- **Soundness of the labels for the data lineage** (step 5). -/
theorem labels_sound_lineage (pr : Prog) (ph : Phys) (sigs : List Sig) (hp : checkProg pr = true)
    (hl : labelsOk sigs pr = true) (msize : Nat) (inp : List Nat) (n : Nat) (s : St) (sh : Shadow)
    (h : runL pr ph n (init pr msize inp) (shInit pr msize inp) = .next s sh) :
    Shape s sh ∧ LInv sigs pr (view s sh) := by
  have h0 : pskel (view (init pr msize inp) (shInit pr msize inp)) = pskel (init pr msize inp) :=
    pskel_view_shadowOf (aligned_refl _)
  have := labels_sound_gen (A := St × Shadow) hp hl (fun a => view a.1 a.2) (RL pr ph)
    (fun a => Shape a.1 a.2) (disc_lineage pr ph) n (init pr msize inp, shInit pr msize inp) (s, sh)
    (shape_shadowOf _) (inv_skel h0.symm (init_inv pr hp msize inp))
    (linv_skel h0.symm (init_linv hp hl msize inp)) (runL_iter pr ph n _ _ s sh h)
  exact ⟨this.1, this.2.2⟩

/-- The headline case for the lineage: a data-stack slot of the running word
whose mask says `measured` holds a value whose LINEAGE names a `sensor`
instruction of the program. -/
theorem measured_sound_lineage (pr : Prog) (ph : Phys) (sigs : List Sig) (hp : checkProg pr = true)
    (hl : labelsOk sigs pr = true) (msize : Nat) (inp : List Nat) (n : Nat) (s : St) (sh : Shadow)
    (h : runL pr ph n (init pr msize inp) (shInit pr msize inp) = .next s sh) {f : Frame}
    {rest : List Frame} (hrs : s.rs = f :: rest) :
    ∃ ls, (states sigs pr f.word)[f.pc]? = some (some ls) ∧
      ∀ (i m : Nat), ls.ds[i]? = some m → m &&& L_MEASURED = L_MEASURED →
        ∃ d : Prov, sh.ds[i]? = some d ∧ ∃ o : Origin, o ∈ d ∧ fetch pr o.word o.ins = some (.prim .sensor) := by
  obtain ⟨hS, hL⟩ := labels_sound_lineage pr ph sigs hp hl msize inp n s sh h
  obtain ⟨hds, _, hlocs, _⟩ := hS
  cases hl' : sh.locs with
  | nil => rw [hl', hrs] at hlocs; simp at hlocs
  | cons l ls' =>
    have hV : (view s sh).rs = { f with locs := zipP f.locs l } :: viewFrames rest ls' := by
      show viewFrames s.rs sh.locs = _
      rw [hrs, hl']; rfl
    unfold LInv at hL; rw [hV] at hL
    obtain ⟨⟨ls, hls, hsd, _, _⟩, _⟩ := hL
    refine ⟨ls, hls, fun i m hm hbit => ?_⟩
    obtain ⟨v, hv, hsv⟩ := SL_getElem hsd hm
    have hb0 : m.testBit 0 = true := by
      have := congrArg (fun x => x.testBit 0) hbit
      simp [L_MEASURED] at this; simp [Nat.testBit_zero, this]
    obtain ⟨o, ho, hc⟩ := hsv 0 hb0
    -- the slot of the view is the lineage of the slot
    have hvd : ∀ {a : List Val} {b : List Prov} {i : Nat} {v : Val}, (zipP a b)[i]? = some v →
        b[i]? = some v.p := by
      intro a b i v hv
      induction a generalizing b i with
      | nil => simp [zipP] at hv
      | cons x a ih =>
        cases b with
        | nil => simp [zipP] at hv
        | cons q b =>
          cases i with
          | zero => simp [zipP] at hv; subst hv; rfl
          | succ i => simp only [zipP, List.getElem?_cons_succ] at hv ⊢; exact ih hv
    refine ⟨v.p, hvd hv, o, ho, ?_⟩
    unfold originClass at hc
    split at hc
    · rename_i i' hf; rw [hf, instrClass_bit0 hc]
    · simp at hc

#print axioms viewFrames_frameKey
#print axioms pskel_view_shadowOf
#print axioms runL_iter
#print axioms disc_lineage
#print axioms labels_sound_lineage
#print axioms measured_sound_lineage

end Sporos.Shadow
