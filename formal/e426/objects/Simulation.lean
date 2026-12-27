import Layout
namespace Objects
open MO

theorem same_key (slot k : Nat) : key slot k = code (k-1) (slot-1) := by
  unfold key code
  omega

theorem test_correct (ok : Ready u bs) (hm : Matches u w ρ)
    (h : testOf u bs t = some (g,words)) :
    condition u w t = some (g == 0 || ρ g == 0) := by
  unfold testOf at h
  split at h
  · rename_i empty
    simp only [bind,Option.bind_eq_some_iff,pure,Option.some.injEq,Prod.mk.injEq] at h
    obtain ⟨_,_,rfl,_⟩ := h
    simp [condition,empty]
  · rename_i nonempty
    simp only [fieldRef,bind,Option.bind_eq_some_iff,pure,Option.some.injEq,
      Prod.mk.injEq] at h
    obtain ⟨⟨_,k,_,_⟩,⟨i,hi,_,hk,⟨s,ty⟩,hf,_,_,rfl,rfl,rfl,rfl⟩,rfl,_⟩ := h
    obtain ⟨ho,ht,hn⟩ := binding ok hi hk w
    have rd : load u w (locate w k) (s-1) = some (w.heap (w.addr (k-1)) (s-1)) := by
      by_cases e : k = 0
      · subst k; exact copied ok.copy (ht rfl) hf w
      · simp [locate,e,load]
    have eq := hm _ hn _ (field_slot hf).2.1
    have nz : key s k ≠ 0 := by unfold key; omega
    simp [condition,nonempty,ho,hf,rd,show (key s k == 0) = false by simp [nz]]
    apply Bool.eq_iff_iff.mpr
    simpa [same_key] using eq

-- A Root.borrowed index is a symbolic position. Its concrete address
-- may coincide with that of another position.
def decodeRef (w : World) (f : OP.Id) : Root → Ref
  | .absent => .absent
  | .fixed n => .global n
  | .stack => .member .frame f
  | .borrowed j => .member (.external (w.addr (j-1))) f

theorem ref_lifetime (w : World) (f : OP.Id) (r : Root) :
    dangling (decodeRef w f r) = true ↔ r = .stack := by
  cases r <;> simp [dangling,decodeRef]

theorem address_correct (ok : Ready u bs) (w : World)
    (h : payload u bs a = some (src,words)) :
    address u w a = some (decodeRef w a.field (owner bs src)) := by
  unfold payload at h
  split at h
  · rename_i he
    simp only [bind,Option.bind_eq_some_iff,pure,Option.some.injEq,Prod.mk.injEq] at h
    obtain ⟨_,_,rfl,_⟩ := h
    simp [address,he,decodeRef,owner]
  · rename_i hb
    split at h
    · rename_i hf
      simp only [bind,Option.bind_eq_some_iff,pure,Option.some.injEq,Prod.mk.injEq] at h
      obtain ⟨_,_,g,hg,_,okg,rfl,_⟩ := h
      simp only [address,hb,hf,↓reduceIte,hg,bind,Option.bind,okg,pure]
      rfl
    · rename_i hf
      simp only [fieldRef,bind,Option.bind_eq_some_iff,pure,Option.some.injEq,Prod.mk.injEq] at h
      obtain ⟨⟨_,_,_,_⟩,⟨i,hi,k,hk,⟨s,ty⟩,fs,_,_,rfl,rfl,rfl,rfl⟩,rfl,_⟩ := h
      obtain ⟨ho,_⟩ := binding ok hi hk w
      simp [address,hb,hf,ho,fs,transport hk,locate]
      split <;> rfl

theorem step (ok : Ready u bs) (hm : Matches u w ρ)
    (h : lower u bs a = some r) :
    condition u w a.test = some (r.guardSlot == 0 || ρ r.guardSlot == 0) ∧
    address u w a = some (decodeRef w a.field (owner bs r.src)) := by
  simp only [lower,bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at h
  obtain ⟨⟨g,t⟩,hg,⟨src,p⟩,hp,rfl⟩ := h
  exact ⟨test_correct ok hm hg,address_correct ok w hp⟩

-- Same first exit in lockstep, including the original address and source field.
def Correspond (u : UnitAST) (w : World) (bs : List Nat) :
    Option (Exit × Ref) → Option Row → Prop
  | none, none => True
  | some (a,p), some r =>
      lower u bs a = some r ∧ p = decodeRef w a.field (owner bs r.src)
  | _, _ => False

theorem scan_correct (ok : Ready u bs) (hm : Matches u w ρ)
    (h : xs.mapM (lower u bs) = some rows) :
    Correspond u w bs (scan u w xs) (run ρ rows) := by
  induction xs generalizing rows with
  | nil => simp at h; subst rows; trivial
  | cons a rest ih =>
    simp only [List.mapM_cons,bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at h
    obtain ⟨r,hr,rs,hs,rfl⟩ := h
    obtain ⟨hc,hp⟩ := step ok hm hr
    cases e : (r.guardSlot == 0 || ρ r.guardSlot == 0) with
    | false =>
      simp only [scan,hc,e,run,bind,Option.bind,Bool.false_eq_true,↓reduceIte]
      exact ih hs
    | true =>
      simp only [scan,hc,e,run,bind,Option.bind,↓reduceIte,hp,pure]
      exact ⟨hr,rfl⟩

theorem run_total (ρ : OP.Env) {xs : List Row}
    (h : xs.getLast?.map Row.guardSlot = some 0) : ∃ r, run ρ xs = some r := by
  induction xs with
  | nil => simp at h
  | cons x xs ih =>
    cases xs with
    | nil => simp at h; exact ⟨x,by simp [run,h]⟩
    | cons y ys =>
      simp only [List.getLast?_cons_cons] at h
      unfold run
      split
      · exact ⟨x,rfl⟩
      · exact ih h

theorem simulate (hr : resolve u = some b) (hm : Matches u w ρ) :
    ∃ a p r, execute u w = some (a,p) ∧ run ρ b.rows = some r ∧
      lower u b.bs a = some r ∧ p = decodeRef w a.field (owner b.bs r.src) ∧
      (dangling p = true ↔ owner b.bs r.src = .stack) := by
  obtain ⟨ok,rows,last⟩ := prepared hr
  obtain ⟨r,e⟩ := run_total ρ last
  have corr := scan_correct ok hm rows
  rw [e] at corr
  cases c : scan u w u.arms with
  | none => rw [c] at corr; contradiction
  | some pair =>
    obtain ⟨a,p⟩ := pair
    rw [c] at corr
    obtain ⟨h,rfl⟩ := corr
    exact ⟨a,_,r,c,e,h,rfl,ref_lifetime ..⟩
end Objects
