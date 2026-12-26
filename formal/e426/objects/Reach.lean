import Certificate
namespace Objects
open MO

-- Follow the original Exit list up to an index, checking all earlier misses.
def fires (u : UnitAST) (w : World) : List Exit → Nat → Prop
  | [], _ => False
  | a::_, 0 => condition u w a.test = some true
  | a::as, j+1 => condition u w a.test = some false ∧ fires u w as j

def atArm (u : UnitAST) (i : Nat) := ∃ w, fires u w u.arms i

def marks (bs : List Nat) (past : List Nat) : List Row → List (Root × Bool)
  | [] => []
  | r::rs => (owner bs r.src,OP.reachable past r.guardSlot) ::
      marks bs (r.guardSlot::past) rs

theorem marks_eq (b : Res) (past : List Nat) (rs : List Row) :
    marks b.bs past rs = observations.collect b past rs := by
  induction rs generalizing past with
  | nil => rfl
  | cons r rs ih => simp [marks,observations.collect,ih]

theorem marks_correct (ok : Ready u bs) (hl : xs.mapM (lower u bs) = some rs)
    (hi : (marks bs past rs)[i]? = some (root,hit)) :
    hit = true ↔ ∃ ρ, OP.skips ρ past ∧ fires u (realize ρ) xs i := by
  induction xs generalizing rs past i with
  | nil => simp at hl; subst rs; simp [marks] at hi
  | cons a xs ih =>
    simp only [List.mapM_cons,bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at hl
    obtain ⟨r,hr,z,hz,rfl⟩ := hl
    have test (ρ : OP.Env) := (step ok (inverse u ρ) hr).1
    cases i with
    | zero =>
      simp [marks] at hi
      rw [← hi.2, OP.first_exact]
      simp [fires,test,OP.enabled]
    | succ i =>
      simp only [marks,List.getElem?_cons_succ] at hi
      rw [ih hz hi]
      simp [fires,test,OP.skips,OP.enabled,and_comm,and_assoc]

theorem fires_agree (ok : Ready u bs) (hl : xs.mapM (lower u bs) = some rs)
    (h : Matches u w ρ) (i : Nat) :
    fires u w xs i ↔ fires u (realize ρ) xs i := by
  induction xs generalizing rs i with
  | nil => simp [fires]
  | cons a xs ih =>
    simp only [List.mapM_cons,bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at hl
    obtain ⟨r,hr,z,hz,rfl⟩ := hl
    have eq := (step ok h hr).1.trans (step ok (inverse u ρ) hr).1.symm
    cases i <;> simp [fires,eq,ih hz]

theorem observation_exact (h : observations u = some flags)
    (hi : flags[i]? = some (root,hit)) :
    hit = true ↔ atArm u i := by
  cases hr : resolve u with
  | none => simp [observations,hr] at h
  | some b =>
    obtain ⟨ok,rows,_⟩ := prepared hr
    simp [observations,hr] at h
    subst flags
    rw [← marks_eq] at hi
    rw [marks_correct ok rows hi]
    constructor
    · rintro ⟨ρ,_,e⟩
      exact ⟨_,e⟩
    · rintro ⟨w,e⟩
      exact ⟨abstractEnv w,by simp [OP.skips],
        (fires_agree ok rows (forwardValues w ok.bound).matches i).mp e⟩

end Objects
