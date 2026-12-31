import Certificate
namespace Objects
open MO

-- Finite realization. Only the declared input rectangle needs storage.
abbrev Matrix := Array (Array Int64)
def materialize (u : UnitAST) (ρ : OP.Env) : Matrix :=
  Array.ofFn fun i : Fin u.caller.ps.length =>
    Array.ofFn fun s : Fin u.recd.fields.length => bit (ρ (code i.val s.val))

def unpack (m : Matrix) : World :=
  ⟨id, fun a s => ((m[a]?).getD #[])[s]?.getD 0⟩

theorem matrix_bounds (u : UnitAST) (ρ : OP.Env) :
    (materialize u ρ).size = u.caller.ps.length ∧
    ∀ i < u.caller.ps.length, ∃ row,
      (materialize u ρ)[i]? = some row ∧ row.size = u.recd.fields.length ∧
      ∀ s < row.size, row[s]? = some 0 ∨ row[s]? = some 1 := by
  refine ⟨by simp [materialize],?_⟩
  intro i hi
  simp only [materialize,Array.getElem?_ofFn,hi,↓reduceDIte,Option.some.injEq]
  refine ⟨_,rfl,by simp,?_⟩
  simp only [Array.size_ofFn]
  intro s hs
  simp [hs,bit]
  exact Classical.em _

theorem materialized (u : UnitAST) (ρ : OP.Env) :
    Matches u (unpack (materialize u ρ)) ρ := by
  intro i hi s hs
  simp [unpack,materialize,Array.getElem?_ofFn,hi,hs,bit_zero]

-- Choose the first feasible local arm. Its key alone needs the value zero.
-- Key 0 means the default, in which case every input field gets 1.
def selectKey (bs : List Nat) (past : List Nat) : List Row → Nat
  | [] => 0
  | r::rs =>
    if OP.reachable past r.guardSlot && leak bs r then r.guardSlot
    else selectKey bs (r.guardSlot::past) rs

def target (g : Nat) : OP.Env := fun k => if k = g then 0 else 1

theorem selection (bs past : List Nat) (rows : List Row)
    (yes : (report bs past rows).2 = true) :
    let ρ := target (selectKey bs past rows)
    OP.skips ρ past ∧ ∃ r, run ρ rows = some r ∧ owner bs r.src = .stack := by
  induction rows generalizing past with
  | nil => simp [report] at yes
  | cons r rs ih =>
    by_cases h : (OP.reachable past r.guardSlot && leak bs r) = true
    · simp only [selectKey,h,↓reduceIte]
      simp only [Bool.and_eq_true,OP.reachable,leak,decide_eq_true_eq] at h
      refine ⟨?_,r,by simp [run,target],h.2⟩
      intro g mem
      have nz : g ≠ 0 := by rintro rfl; exact h.1.1 mem
      have ne : g ≠ r.guardSlot := by rintro rfl; exact h.1.2 mem
      simp [OP.enabled,target,nz,ne]
    · simp only [report,Bool.or_eq_true] at yes
      obtain ⟨skip,x,hx,hbad⟩ := ih _ (yes.resolve_left h)
      have miss := skip _ List.mem_cons_self
      simp only [selectKey,h]
      refine ⟨fun g hg => skip g (List.mem_cons_of_mem _ hg),x,?_,hbad⟩
      simp [OP.enabled] at miss
      simp [run,miss,hx]

-- The executable generator takes only the unit and consults no labels.
def counterexample (u : UnitAST) : Option Matrix := do
  let b ← resolve u
  guard (report b.bs [] b.rows).2
  pure (materialize u (target (selectKey b.bs [] b.rows)))

theorem counterexample_correct (h : check u packet bad = true) :
    (counterexample u).isSome = bad ∧
    ∀ m, counterexample u = some m → escapes u (unpack m) := by
  unfold check at h
  cases hr : resolve u with
  | none => simp [hr] at h
  | some b =>
    simp only [hr,Bool.and_eq_true,beq_iff_eq] at h
    rw [h.2]
    cases yes : (report b.bs [] b.rows).2 with
    | false => simp [counterexample,hr,yes,guard,failure]
    | true =>
      simp [counterexample,hr,yes,guard]
      exact (per_world hr (materialized u _)).mpr (selection b.bs [] b.rows yes).2

end Objects
