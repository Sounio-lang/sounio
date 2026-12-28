import SourceModels

namespace ModelComposition
open SourceModels (Failure Outcome)

def bit (b : Bool) : Int := if b then 1 else 0

theorem split_gate (g b : Bool) :
    bit g - bit (g && b) = bit (g && !b) := by
  cases g <;> cases b <;> decide

theorem disjunction (g a b : Bool) :
    bit (g && a) + bit ((g && !a) && b) = bit (g && (a || b)) := by
  cases g <;> cases a <;> cases b <;> decide

inductive Op | add | sub | mul | div | rem deriving DecidableEq

def checked (x : Int) : Outcome :=
  if -9223372036854775807 ≤ x ∧ x ≤ 9223372036854775807 then
    .ok x
  else .error .domain

def runOp (g : Bool) (op : Op) (x y : Int) : Outcome :=
  let d := y + (1 - bit g)
  match op with
  | .add => checked (x+y)
  | .sub => checked (x-y)
  | .mul => checked (x*y)
  | .div => if d = 0 then .error .premise else checked (x.tdiv d)
  | .rem => if d = 0 then .error .premise else checked (x.tmod d)

theorem inactive_op (op : Op) : runOp false op 0 0 = .ok 0 := by
  cases op <;> rfl

-- Unfolded helper bodies and eager arguments. The continuation models
-- a call-by-value binding. Negative helper results remain ordinary integers.
inductive Term where
  | leaf (x : Int)
  | binary (op : Op) (a b : Term)
  | choose (p : Int → Bool) (test yes no : Term)
  | bind (arg : Term) (body : Int → Term)

def eval : Term → Outcome
  | .leaf x => .ok x
  | .binary op a b => do runOp true op (← eval a) (← eval b)
  | .choose p t a b => do if p (← eval t) then eval a else eval b
  | .bind a k => do eval (k (← eval a))

def execute (g : Bool) : Term → Outcome
  | .leaf x => .ok (bit g * x)
  | .binary op a b => do runOp g op (← execute g a) (← execute g b)
  | .choose p t a b => do
    let c := p (← execute g t)
    let x ← execute (g && c) a
    let y ← execute (g && !c) b
    return x+y
  | .bind a k => do execute g (k (← execute g a))

theorem disabled (e : Term) : execute false e = .ok 0 := by
  induction e with
  | leaf x => simp [execute, bit]
  | binary op a b ha hb =>
    rw [execute,ha,hb]
    exact inactive_op op
  | choose p t a b ht ha hb =>
    rw [execute,ht]
    change (do
      let x ← execute false a
      let y ← execute false b
      pure (x+y)) = _
    rw [ha,hb]
    rfl
  | bind a k ha hk =>
    rw [execute,ha]
    exact hk 0

theorem selected (e : Term) : execute true e = eval e := by
  induction e with
  | leaf x => simp [execute,eval,bit]
  | binary op a b ha hb => rw [execute,eval,ha,hb]
  | bind a k ha hk =>
    rw [execute,eval,ha]
    cases eval a with
    | error f => rfl
    | ok x => exact hk x
  | choose p t a b ht ha hb =>
    rw [execute,eval,ht]
    cases eval t with
    | error f => rfl
    | ok x =>
      simp only [Bind.bind, Except.bind, Bool.true_and]
      cases p x <;> simp [disabled, ha, hb, Pure.pure, Except.pure]
      all_goals first | (cases eval a <;> rfl) | (cases eval b <;> rfl)

theorem eager_failure (arg : Term) (k : Int → Term) (f : Failure)
    (h : eval arg = .error f) : execute true (.bind arg k) = .error f := by
  rw [selected,eval,h]
  rfl

-- A summary names slots in one append-only SSA program. A successful
-- prefix may be extended without changing any already defined operand.
structure Call where
  target : Nat
  gate : Nat
  args : List Nat

abbrev Store := Nat → Int
abbrev Body := Nat → Bool → List Int → Outcome

def invoke (body : Body) (s : Store) (c : Call) : Outcome :=
  body c.target (s c.gate != 0) (c.args.map s)

theorem reuse (body : Body) (s t : Store) (c : Call) (r : Nat)
    (prior : invoke body s c = .ok (s r))
    (stable : ∀ i ∈ r :: c.gate :: c.args, s i = t i) :
    invoke body t c = .ok (t r) := by
  have args : c.args.map s = c.args.map t :=
    List.map_congr_left fun i h => stable i (by simp [h])
  unfold invoke at *
  rw [← args, ← stable c.gate (by simp), ← stable r (by simp)]
  exact prior

-- Even an earlier failing invocation can be shared in straight-line
-- code. In that case execution never reaches the use of the shared slot.
def twice (x : Outcome) : Outcome := do
  let a ← x
  let b ← x
  checked (a+b)

def doubled (x : Outcome) : Outcome := do
  let a ← x
  checked (a+a)

theorem share_twice (x : Outcome) : twice x = doubled x := by
  cases x <;> rfl

def tree : Nat → Outcome → Outcome
  | 0, x => x
  | n+1, x => twice (tree n x)

def chain : Nat → Outcome → Outcome
  | 0, x => x
  | n+1, x => doubled (chain n x)

theorem share_layers (n : Nat) (x : Outcome) : tree n x = chain n x := by
  induction n with
  | zero => rfl
  | succ n ih => rw [tree, chain, ih, share_twice]

-- A value number is assigned only to checked pure instructions.
-- Premises and domain checks have no constructor in this key.
inductive Comparison | eq | ne | lt | le | gt | ge deriving DecidableEq

def compareWord (op : Comparison) (x y : Int) : Int :=
  bit (match op with
    | .eq => x == y
    | .ne => x != y
    | .lt => decide (x < y)
    | .le => decide (x ≤ y)
    | .gt => decide (x > y)
    | .ge => decide (x ≥ y))

inductive Key where
  | literal (n : Int)
  | binary (op : Op) (lhs rhs : Nat)
  | test (op : Comparison) (lhs rhs : Nat)
  deriving DecidableEq

def readKey (s : Store) : Key → Outcome
  | .literal n => .ok n
  | .test op x y => .ok (compareWord op (s x) (s y))
  | .binary op x y => runOp true op (s x) (s y)

def below (k : Key) (n : Nat) : Prop :=
  match k with
  | .literal _ => True
  | .binary _ x y | .test _ x y => x < n ∧ y < n

def Valid (s : Store) (n : Nat) (entries : List (Key × Nat)) : Prop :=
  ∀ k r, (k,r) ∈ entries → below k n ∧ r < n ∧ readKey s k = .ok (s r)

theorem extend_values (s t : Store) (n : Nat) (entries : List (Key × Nat))
    (h : Valid s n entries) (keep : ∀ i < n, t i = s i)
    (k : Key) (inputs : below k n) (ok : readKey s k = .ok (t n)) :
    Valid t (n+1) ((k,n) :: entries) := by
  have step : ∀ q, below q n → below q (n+1) ∧ readKey t q = readKey s q := by
    intro q hq
    cases q with
    | literal _ => exact ⟨trivial, rfl⟩
    | binary _ x y | test _ x y =>
      change x < n ∧ y < n at hq
      refine ⟨⟨Nat.lt_succ_of_lt hq.1, Nat.lt_succ_of_lt hq.2⟩, ?_⟩
      simp only [readKey,keep x hq.1,keep y hq.2]
  intro q r mem
  rcases List.mem_cons.mp mem with eq | prev
  · cases eq
    exact ⟨(step _ inputs).1, Nat.lt_succ_self _, (step _ inputs).2.trans ok⟩
  · obtain ⟨args,lt,value⟩ := h q r prev
    exact ⟨(step _ args).1, Nat.lt_succ_of_lt lt, by rw [(step _ args).2,value,keep r lt]⟩

def findValue (k : Key) : List (Key × Nat) → Option Nat
  | [] => none
  | (q,r)::rest => if q = k then some r else findValue k rest

theorem hit_value (s : Store) (n : Nat) (entries : List (Key × Nat))
    (h : Valid s n entries) (k : Key) (r : Nat)
    (hit : findValue k entries = some r) : readKey s k = .ok (s r) := by
  induction entries with
  | nil => contradiction
  | cons pair rest ih =>
    obtain ⟨q,i⟩ := pair
    rw [findValue] at hit
    split at hit
    · rename_i eq
      cases eq
      cases hit
      exact (h _ _ (List.mem_cons_self ..)).2.2
    · exact ih (fun a b mem => h a b (List.mem_cons_of_mem _ mem)) hit

-- Each bucket can contain several keys with the same hash. The
-- executable lookup checks the complete key before accepting a hit.
def bucket (address : Key → Nat) (k : Key) (entries : List (Key × Nat)) :=
  entries.filter (fun p => address p.1 == address k)

theorem bucket_lookup (address : Key → Nat) (k : Key) (entries : List (Key × Nat)) :
    findValue k (bucket address k entries) = findValue k entries := by
  induction entries with
  | nil => rfl
  | cons pair tail ih =>
    obtain ⟨q,r⟩ := pair
    unfold bucket at *
    by_cases h : q = k
    · subst q
      simp [findValue]
    · by_cases same : address q = address k <;> simp [findValue, h, same, ih]

-- Redistribution may reverse chains. Any permutation of the table
-- preserves the result of a successful lookup under the SSA invariant.
theorem rehash_hit (s : Store) (n : Nat) (before after : List (Key × Nat))
    (h : Valid s n before) (perm : after.Perm before)
    (address : Key → Nat) (k : Key) (r : Nat)
    (hit : findValue k (bucket address k after) = some r) :
    readKey s k = .ok (s r) := by
  rw [bucket_lookup] at hit
  exact hit_value s n after (fun q i mem => h q i (perm.mem_iff.mp mem)) k r hit

-- The compact pass grants one unit per pair (first visit, target).
-- The seed is independent of the traversal and only repeats spend it.
def budget (seed nodes targets : Nat) := seed + nodes * targets

theorem first_credit (seed nodes targets : Nat) :
    budget seed (nodes+1) targets = budget seed nodes targets + targets := by
  simp [budget,Nat.succ_mul,Nat.add_assoc]

theorem target_credit (seed nodes targets : Nat) :
    budget seed nodes (targets+1) = budget seed nodes targets + nodes := by
  simp [budget,Nat.mul_succ,Nat.add_assoc]

-- Mathematical reference for the split-argument test. This identity
-- concerns unbounded integers. The compiled model checks every shift.
def splitTree : Nat → Int → Int → Int
  | 0, x, y => x-y
  | n+1, x, y => splitTree n (x+1) y + splitTree n x (y+1)

theorem split_tree (n : Nat) (x y : Int) : splitTree n x y = 2^n * (x-y) := by
  induction n generalizing x y with
  | zero => simp [splitTree]
  | succ n ih =>
    rw [splitTree, ih, ih, ← Int.mul_add, Int.pow_succ, Int.mul_assoc]
    congr 1
    omega

def score (x y : Int) : Int :=
  let result : Outcome := do
    let a ← chain 24 (checked (x-y))
    let b ← chain 24 (checked (y-x))
    checked ((← checked (a-b)) + 9)
  match result with
  | .ok z => if z < 0 then -2 else z
  | .error .domain => -1
  | .error .premise => -2

-- Compute each level with checked arguments before the shared call.
-- Equal operands do not make an overflowing shift admissible.
def shifted : Nat → Int → Int → Outcome
  | 0, x, y => checked (x-y)
  | n+1, x, y => do
    let u ← checked (x+1)
    let v ← checked (y+1)
    doubled (shifted n u v)

def shiftedScore (x y : Int) : Int :=
  let result : Outcome := do
    let a ← shifted 24 x y
    let b ← shifted 24 y x
    checked ((← checked (a-b)) + 9)
  match result with
  | .ok z => if z < 0 then -2 else z
  | .error .domain => -1
  | .error .premise => -2

def generate : IO Unit := do
  let split ← IO.FS.Handle.mk "split.expected" .write
  let wide ← IO.FS.Handle.mk "long_split.expected" .write
  for x in [:32] do
    for y in [:32] do
      let score : Int := 2^25 * ((x : Int) - y) + 9
      split.putStrLn s!"{if score < 0 then (-2 : Int) else score}"
      let big : Int := 2^45 * ((x : Int) - y) + 9
      wide.putStrLn s!"{if big < 0 then (-2 : Int) else big}"
  split.putStrLn "9 -1 -1"
  wide.putStrLn "-1 -1 -1"
  let edge : Int := 9223372036854775807 - 24
  IO.FS.writeFile "computed.expected"
    s!"{shiftedScore edge edge} {shiftedScore (edge+1) (edge+1)}\n{shiftedScore 0 0} {shiftedScore 9 5} {shiftedScore 1 2} {shiftedScore 9223372036854775807 9223372036854775807}\n"
  IO.FS.writeFile "diamond.expected"
    s!"{score 0 0} {score 9 5} {score 1 2} {score 9223372036854775807 0}\n"
  let out ← IO.FS.Handle.mk "composed.expected" .write
  for x in [:32] do
    for y in [:32] do
      let result : Int := if y = 0 then x
        else if x % y = 1 then -1
        else if x / y > 2 ∧ x % y = 0 then x / y
        else x + 2*y
      out.putStrLn s!"{result} {if result < 0 then (-2 : Int) else result}"
  let top : Int := 9223372036854775807
  out.putStrLn s!"{top} {top} -1 -1"

end ModelComposition
#print axioms ModelComposition.split_gate
#print axioms ModelComposition.disjunction
#print axioms ModelComposition.inactive_op
#print axioms ModelComposition.disabled
#print axioms ModelComposition.selected
#print axioms ModelComposition.eager_failure
#print axioms ModelComposition.reuse
#print axioms ModelComposition.share_twice
#print axioms ModelComposition.share_layers
#print axioms ModelComposition.extend_values
#print axioms ModelComposition.hit_value
#print axioms ModelComposition.bucket_lookup
#print axioms ModelComposition.rehash_hit
#print axioms ModelComposition.first_credit
#print axioms ModelComposition.target_credit
#print axioms ModelComposition.split_tree
