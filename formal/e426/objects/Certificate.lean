import Simulation

namespace Objects
open MO

def alarm (b : Res) (ρ : OP.Env) : Prop :=
  ∃ r, run ρ b.rows = some r ∧ owner b.bs r.src = Root.stack

theorem per_world (hr : resolve u = some b) (hm : Matches u w ρ) :
    escapes u w ↔ alarm b ρ := by
  obtain ⟨a,p,r,hc,ha,_,_,iff⟩ := simulate hr hm
  simp [escapes,alarm,hc,ha,and_assoc,iff]

-- No hidden injectivity hypothesis. Distinct argument positions can share
-- physical storage, in which case abstractEnv gives equal field values.
theorem forward (hr : resolve u = some b) (w : World) :
    escapes u w ↔ alarm b (abstractEnv w) :=
  per_world hr (forwardValues w (prepared hr).1.bound).matches

theorem backward (hr : resolve u = some b) (ρ : OP.Env) :
    escapes u (realize ρ) ↔ alarm b ρ :=
  per_world hr (inverse u ρ)

theorem total (hr : resolve u = some b) (w : World) :
    ∃ a p, execute u w = some (a,p) := by
  obtain ⟨a,p,_,e,_⟩ := simulate hr (forwardValues w (prepared hr).1.bound).matches
  exact ⟨a,p,e⟩

-- Exactly the compatible abstract valuations are possible if the incoming
-- alias pattern is fixed. If a caller adds more facts this must be restricted.
theorem fixed_alias (hr : resolve u = some b) (loc : Locations) :
    (∃ heap, escapes u ⟨loc,heap⟩) ↔
    ∃ ρ, Compatible u loc ρ ∧ alarm b ρ := by
  constructor
  · rintro ⟨heap,h⟩
    have m := (forwardValues (u := u) (⟨loc,heap⟩ : World) (prepared hr).1.bound).matches
    exact ⟨_,(matches_iff u loc _).mp ⟨_,m⟩,(per_world hr m).mp h⟩
  · rintro ⟨ρ,hc,ha⟩
    obtain ⟨heap,m⟩ := (matches_iff u loc ρ).mpr hc
    exact ⟨heap,(per_world hr m).mpr ha⟩

theorem alarm_iff (hr : resolve u = some b) :
    (∃ ρ, alarm b ρ) ↔ ∃ w, escapes u w := by
  constructor
  · rintro ⟨ρ,h⟩
    exact ⟨realize ρ,(backward hr ρ).mpr h⟩
  · rintro ⟨w,h⟩
    exact ⟨abstractEnv w,(forward hr w).mp h⟩

-- Top-level certificate with no extra premise about the agreement between
-- object execution and resolution, the arity, or the syntax of the copy.
theorem certified (h : check u packet bad = true) :
    bad = true ↔ ∃ w, escapes u w := by
  obtain ⟨b,e,_,_,_,hb⟩ := certificate h
  exact hb.trans (alarm_iff e)

theorem safe_iff (h : check u packet bad = true) :
    bad = false ↔ ∀ w, ∃ a p, execute u w = some (a,p) ∧ dangling p = false := by
  obtain ⟨b,e,_⟩ := certificate h
  constructor
  · intro good w
    obtain ⟨a,p,hp⟩ := total e w
    refine ⟨a,p,hp,?_⟩
    cases he : dangling p with
    | false => rfl
    | true =>
      have bad' := (certified h).mpr ⟨w,a,p,hp,he⟩
      simp [good] at bad'
  · intro all
    cases hbad : bad with
    | false => rfl
    | true =>
      obtain ⟨w,a,p,hp,hd⟩ := (certified h).mp hbad
      obtain ⟨a',p',hp',hd'⟩ := all w
      rw [hp] at hp'
      cases Option.some.inj hp'
      simp [hd] at hd'

-- The single rejection witness can always be chosen with distinct input
-- addresses and with every object field an actual machine integer 0 or 1.
theorem binary_witness (h : check u packet bad = true) :
    bad = true ↔ ∃ heap : Store,
      (∀ a s, heap a s = 0 ∨ heap a s = 1) ∧ escapes u ⟨id,heap⟩ := by
  constructor
  · intro yes
    obtain ⟨b,e,_,_,_,hb⟩ := certificate h
    obtain ⟨ρ,hr⟩ := show ∃ ρ, alarm b ρ from hb.mp yes
    exact ⟨(realize ρ).heap,fun _ _ => by dsimp [realize,bit]; split <;> simp,
      (backward e ρ).mpr hr⟩
  · rintro ⟨heap,_,he⟩
    exact (certified h).mpr ⟨⟨id,heap⟩,he⟩

end Objects
