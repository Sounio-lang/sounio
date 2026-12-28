namespace SourceModels

-- Ordered evaluation of guards and a final scalar. The source
-- judgement stops on the first failed guard. A compiled list instead
-- branches on every individual comparison before executing the suffix.
inductive Failure | domain | premise deriving DecidableEq, Repr
abbrev Outcome := Except Failure Int

inductive Guard
  | test (result : Except Failure Bool)
  | both (left right : Guard)

def holds : Guard → Except Failure Bool
  | .test b => b
  | .both l r => do
    if ← holds l then holds r else return false

def accept (b : Except Failure Bool) (tail : Outcome) : Outcome :=
  match b with
  | .error f => .error f
  | .ok true => tail
  | .ok false => .error .premise

def emit : Guard → List (Except Failure Bool)
  | .test b => [b]
  | .both l r => emit l ++ emit r

def execute (code : List (Except Failure Bool)) (tail : Outcome) :=
  code.foldr accept tail

theorem branch_order (g : Guard) (tail : Outcome) :
    execute (emit g) tail = accept (holds g) tail := by
  induction g generalizing tail with
  | test b => rfl
  | both l r ih jh =>
    rw [emit, execute, List.foldr_append]
    change execute (emit l) (execute (emit r) tail) = _
    rw [ih,jh,holds]
    cases holds l with
    | error e => rfl
    | ok b => cases b <;> rfl

theorem short_circuit (g : Guard) (tail : Outcome) :
    execute (emit (.both (.test (.ok false)) g)) tail = .error .premise := by
  rw [branch_order]
  rfl

def validate (limit : Int) (xs : List Int) (body : Outcome) : Outcome :=
  if xs.all (fun x => 0 ≤ x && x ≤ limit) then body else .error .domain

theorem range_first (limit x : Int) (xs : List Int) (body : Outcome)
    (mem : x ∈ xs) (bad : x < 0 ∨ limit < x) :
    validate limit xs body = .error .domain := by
  unfold validate
  split
  · rename_i h
    have v := List.all_eq_true.mp h x mem
    simp at v
    omega
  · rfl

-- k is the internal family code, including the 96 reserved families.
def tag (s k : Nat) : Nat :=
  if k ≤ 96 then s*256+k else (k-96)*4294967296+s

def study (v : Nat) : Nat :=
  if v < 4294967296 then v / 256 else v % 4294967296

def family (v : Nat) : Nat :=
  if v < 4294967296 then v % 256 else 96 + v / 4294967296

theorem unpack (s k : Nat) (hs : s < 16777216) :
    study (tag s k) = s ∧ family (tag s k) = k := by
  unfold study family tag
  split <;> split <;> omega

theorem distinct_study_model {s t k m : Nat} (hs : s < 16777216) (ht : t < 16777216)
    (same : tag s k = tag t m) : s = t ∧ k = m := by
  have a := unpack s k hs
  have b := unpack t m ht
  rw [same] at a
  exact ⟨a.1.symm.trans b.1, a.2.symm.trans b.2⟩

theorem fits_signed (s k : Nat) (hs : s < 16777216) (hk : k ≤ 2147483743)
    (positive : 0 < s) : 0 < tag s k ∧ tag s k ≤ 9223372036854775807 := by
  unfold tag
  split <;> omega

theorem disjoint_ranges (s t k m : Nat) (hs : s < 16777216)
    (builtin : k ≤ 96) (source : 96 < m) :
    tag s k < 4294967296 ∧ 4294967296 ≤ tag t m := by
  simp only [tag, if_pos builtin, if_neg (Nat.not_le.mpr source)]
  omega

theorem substitute_study (s t k : Nat) (hs : s < 16777216) :
    tag t (family (tag s k)) = tag t k := by rw [(unpack s k hs).2]

theorem slots_disjoint (i n j : Nat) (h : i < n) :
    10 + i ≠ 10 + n + j := by omega

#print axioms branch_order
#print axioms short_circuit
#print axioms range_first
#print axioms unpack
#print axioms distinct_study_model
#print axioms fits_signed
#print axioms disjoint_ranges
#print axioms substitute_study
#print axioms slots_disjoint

end SourceModels

namespace SourceModels

-- Independent nonnegative count oracles. -1 denotes domain failure
-- and -2 denotes a rejected premise in the test client's handlers.
def missingRate (x y : Nat) : Int :=
  if x > 15 || y > 15 then -1
  else if x > y || y == 0 then -2
  else Int.ofNat (1000*x/y)

def completeBatches (x y : Nat) : Int :=
  if x > 15 || y > 15 then -1
  else if y == 0 || (x/y)*y != x then -2
  else Int.ofNat (x/y)

def pooled (counts : List (Nat × Nat)) : Int :=
  let total := (counts.map Prod.snd).sum
  let missed := (counts.map Prod.fst).sum
  if counts.any (fun (m,n) => m > 3 || n > 3) then -1
  else if total == 0 || counts.any (fun (m,n) => m > n) then -2
  else Int.ofNat (1000*missed/total)

def generate : IO Unit := do
  let identities ← IO.FS.Handle.mk "identity.expected" .write
  for k in [1:258] do
    identities.putStrLn (toString (k + 1))
  let out ← IO.FS.Handle.mk "expected" .write
  for x in [:18] do
    for y in [:18] do
      out.putStrLn s!"{missingRate x y} {completeBatches x y}"
  for i in [:15625] do
    let digit := fun (k : Nat) => i / (5^k) % 5
    let counts := [(digit 0,digit 1),(digit 2,digit 3),(digit 4,digit 5)]
    out.putStrLn (toString (pooled counts))

end SourceModels
