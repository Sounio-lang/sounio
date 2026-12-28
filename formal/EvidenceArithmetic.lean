namespace EvidenceArithmetic

def top : Int := 9223372036854775807
def fits (x : Int) := -top ≤ x ∧ x ≤ top
def mag (x : Int) := if x < 0 then -x else x

theorem magnitude {x : Int} (h : fits x) : 0 ≤ mag x ∧ mag x ≤ top := by
  unfold fits mag at *
  split <;> omega

theorem sum_guard {x y : Int} (hx : fits x) (hy : fits y) :
    ((x < 0 ↔ y < 0) → mag x ≤ top - mag y) ↔ fits (x+y) := by
  unfold fits mag at *
  split <;> split <;> omega

theorem difference_guard {x y : Int} (hx : fits x) (hy : fits y) :
    (¬ (x < 0 ↔ y < 0) → mag x ≤ top - mag y) ↔ fits (x-y) := by
  unfold fits mag at *
  split <;> split <;> omega

theorem abs_product (x y : Int) : mag (x*y) = mag x * mag y := by
  have eq (z : Int) : mag z = (z.natAbs : Int) := by
    unfold mag
    split <;> omega
  simp only [eq, Int.natAbs_mul, Int.natCast_mul]

theorem product_guard (x y : Int) :
    (y ≠ 0 → mag x ≤ top / mag y) ↔ fits (x*y) := by
  by_cases h : y = 0
  · subst y
    simp [fits,top]
  have pos : 0 < mag y := by unfold mag; split <;> omega
  rw [imp_iff_right h, Int.le_ediv_iff_mul_le pos, ← abs_product]
  unfold fits mag
  split <;> omega

-- Fresh slots are represented by prepending a result. An operand index
-- is relative to the current head. Both evaluators reject invalid reads.
inductive Op | plus | minus | times
structure Instruction where
  op : Op
  left : Nat
  right : Nat

def applyOp : Op → Int → Int → Int
  | .plus => Int.add
  | .minus => Int.sub
  | .times => Int.mul

def guard : Op → Int → Int → Prop
  | .plus, x, y => (x < 0 ↔ y < 0) → mag x ≤ top - mag y
  | .minus, x, y => ¬ (x < 0 ↔ y < 0) → mag x ≤ top - mag y
  | .times, x, y => y ≠ 0 → mag x ≤ top / mag y

theorem local_equivalence (op : Op) {x y : Int} (hx : fits x) (hy : fits y) :
    guard op x y ↔ fits (applyOp op x y) := by
  cases op with
  | plus => exact sum_guard hx hy
  | minus => exact difference_guard hx hy
  | times => exact product_guard x y

def admissible (check : Op → Int → Int → Prop) : List Instruction → List Int → Prop
  | [], _ => True
  | i :: rest, env =>
    ∃ x y, env[i.left]? = some x ∧ env[i.right]? = some y ∧
      check i.op x y ∧ admissible check rest (applyOp i.op x y :: env)

theorem program_equivalence (code : List Instruction) (env : List Int)
    (safe : ∀ x ∈ env, fits x) :
    admissible guard code env ↔
    admissible (fun op x y => fits (applyOp op x y)) code env := by
  induction code generalizing env with
  | nil => simp [admissible]
  | cons i rest ih =>
    simp only [admissible]
    constructor
    · rintro ⟨x,y,hx,hy,hg,tail⟩
      have ok := (local_equivalence i.op (safe x (List.mem_of_getElem? hx))
        (safe y (List.mem_of_getElem? hy))).mp hg
      refine ⟨x,y,hx,hy,ok,(ih _ ?_).mp tail⟩
      intro v hv
      rcases List.mem_cons.mp hv with rfl | h
      · exact ok
      · exact safe _ h
    · rintro ⟨x,y,hx,hy,ok,tail⟩
      have hg := (local_equivalence i.op (safe x (List.mem_of_getElem? hx))
        (safe y (List.mem_of_getElem? hy))).mpr ok
      refine ⟨x,y,hx,hy,hg,(ih _ ?_).mpr tail⟩
      intro v hv
      rcases List.mem_cons.mp hv with rfl | h
      · exact ok
      · exact safe _ h

-- Independent unbounded integer evaluations. Each row gives the model,
-- actual operands and either an expected word or the first failed check.
def emit (k : Nat) (args : List Int) (intermediates : List Int) (value : Int)
    (premise : Bool := true) : IO Unit := do
  let inRange := (args ++ intermediates ++ [value]).all (fun x => -top ≤ x && x ≤ top)
  let answer := if !inRange then "domain" else if !premise then "premise" else toString value
  IO.println s!"{k} {String.intercalate "," (args.map toString)} {answer}"

def rows : IO Unit := do
  emit 92 [top] [] top
  emit 52 [top-2,2] [] top
  emit 52 [top-1,2] [] (top+1)
  emit 44 [top,top,0] [] 0
  emit 44 [top,top,1] [] top
  emit 44 [top,top,2] [2*top] (2*top)
  emit 44 [10,3,4] [] 12 false
  emit 60 [0,top,1,0] [] (-top)
  emit 60 [top,top,1,0] [] 0
  emit 60 [top,1,0,1] [] (top+1)
  emit 67 [top,0] [] (-top)
  emit 70 [top,0,1,0] [-top-1] ((-top-1)/2)
  emit 70 [top,0,0,1] [] ((1-top)/2)
  emit 70 [0,top,2,1] [top+1] ((top-1)/2)
  for x in [3037000498,3037000500] do
    emit 65 [0,x] [x*x] (x*x/4)
    emit 65 [x,0] [x*x] (x*x/4)
  emit 73 [top,0,1,0] [] top
  emit 73 [top,top,1,1] [2*top] top
  emit 73 [0,0,top,1] [top+1] 0
  emit 73 [1,1,0,0] [] 0 false

end EvidenceArithmetic
#print axioms EvidenceArithmetic.magnitude
#print axioms EvidenceArithmetic.sum_guard
#print axioms EvidenceArithmetic.difference_guard
#print axioms EvidenceArithmetic.abs_product
#print axioms EvidenceArithmetic.product_guard
#print axioms EvidenceArithmetic.local_equivalence
#print axioms EvidenceArithmetic.program_equivalence
