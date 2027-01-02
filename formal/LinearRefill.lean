/- Linear slot checks on explicit loop edges. The slot order is lexical.
   The model assumes a stable prefix of slots and a complete local suffix. -/
namespace LinearRefill

structure Slot where
  before : Bool
  after : Bool
  affine : Bool

def check (s : Slot) : Nat :=
  if s.before && !s.after then 39
  else if !s.before && s.after && !s.affine then 40
  else 0

def safe (s : Slot) : Prop :=
  (s.before = true → s.after = true) ∧
  (s.affine = false → s.before = s.after)

theorem slot_exact (s : Slot) : check s = 0 ↔ safe s := by
  obtain ⟨b, a, f⟩ := s
  cases b <;> cases a <;> cases f <;> simp [check, safe]

def scan : List Slot → Nat
  | [] => 0
  | s :: ss => if check s = 0 then scan ss else check s

theorem scan_exact (ss : List Slot) : scan ss = 0 ↔ ∀ s ∈ ss, safe s := by
  induction ss with
  | nil => simp [scan]
  | cons s ss ih =>
    by_cases h : check s = 0
    · simp [scan, h, ih, (slot_exact s).mp h]
    · simp [scan, h, mt (slot_exact s).mpr h]

def edge (outer locals : List Slot) (valueExit : Bool) : Nat :=
  let rc := if valueExit then 0 else scan outer
  if rc = 0 then (if locals.any (fun s => s.after && !s.affine) then 40 else 0)
  else rc

theorem edge_exact (outer locals : List Slot) (valueExit : Bool) :
    edge outer locals valueExit = 0 ↔
      (valueExit = false → ∀ s ∈ outer, safe s) ∧
      (∀ s ∈ locals, s.after = true → s.affine = true) := by
  cases valueExit <;> by_cases h : scan outer = 0 <;>
    simp [edge, h, ← scan_exact]

def digit (n : Nat) (affine : Bool) : Slot :=
  ⟨n % 2 == 1, n % 4 ≥ 2, affine⟩

def row (n : Nat) : Nat :=
  edge [digit n false, digit (n / 4) (n / 16 % 2 == 1)]
    [digit (n / 32) (n / 32 % 2 == 1)] (n ≥ 128)

-- Each slot is projected onto the list of paths reaching the same join.
-- True means consumed. The first strict observation fixes the requirement.
def consistent (affine : Bool) (xs : List Bool) : Prop :=
  affine = true ∨ ∀ x ∈ xs, ∀ y ∈ xs, x = y

theorem strict_exit_agreement (x : Bool) (xs : List Bool) :
    consistent false (x :: xs) ↔ ∀ y ∈ xs, y = x := by
  constructor
  · intro h y hy
    rcases h with h | h
    · contradiction
    · exact h y (by simp [hy]) x (by simp)
  · intro h
    right
    have all : ∀ y ∈ x :: xs, y = x := by simpa using h
    exact fun a ha b hb => (all a ha).trans (all b hb).symm

-- The compiler keeps its first strict bit unchanged and accumulates conflict.
def mismatch (first : Bool) (prior : Bool) (xs : List Bool) : Bool :=
  xs.foldl (fun bad x => bad || (x != first)) prior

theorem strict_fold_exact (first prior : Bool) (xs : List Bool) :
    mismatch first prior xs = false ↔ prior = false ∧ consistent false (first :: xs) := by
  rw [strict_exit_agreement]
  unfold mismatch
  induction xs generalizing prior with
  | nil => simp
  | cons x xs ih => simp [ih, and_assoc]

theorem affine_exit_available (xs : List Bool) :
    xs.foldl (· || ·) false = false ↔ ∀ x ∈ xs, x = false := by
  have aux (ys : List Bool) (init : Bool) :
      ys.foldl (· || ·) init = false ↔ init = false ∧ ∀ y ∈ ys, y = false := by
    induction ys generalizing init with
    | nil => simp
    | cons y ys ih => simp [ih, and_assoc]
  simp [aux]

def exitRow (n : Nat) : Nat :=
  let steps := (List.range 3).filter (fun i => n / 2^i % 2 == 1)
  let strict := steps.map (fun i => n / 2^(i+3) % 2 == 1)
  let affine := steps.map (fun i => n / 2^(i+6) % 2 == 1)
  if steps.isEmpty then 8
  else if strict.contains true && strict.contains false then 40
  else (if strict.contains true then 1 else 0) + (if affine.contains true then 2 else 0)

-- Only an unconditional arm covers a scalar regardless of guards. A pair
-- of Boolean patterns also covers the two-element domain.
structure Arm where
  guarded : Bool
  anyValue : Bool
  yes : Bool
  no : Bool

def covers (a : Arm) (b : Bool) : Bool :=
  !a.guarded && (a.anyValue || (if b then a.yes else a.no))

def complete (arms : List Arm) (boolean : Bool) : Bool :=
  arms.any (fun a => !a.guarded && a.anyValue) ||
  (boolean && arms.any (fun a => !a.guarded && a.yes) &&
              arms.any (fun a => !a.guarded && a.no))

theorem boolean_covered (arms : List Arm) :
    complete arms true = true ↔ ∀ b : Bool, ∃ a ∈ arms, covers a b = true := by
  simp [complete, covers, Bool.forall_bool, and_or_left, exists_or]
  <;> grind

theorem open_covered (arms : List Arm) :
    complete arms false = true ↔ ∃ a ∈ arms, a.guarded = false ∧ a.anyValue = true := by
  simp [complete]

def armDigit (n : Nat) : Arm :=
  ⟨n % 8 ≥ 4, n % 4 == 1, n % 4 == 2, n % 4 == 3⟩

def matchRow (n : Nat) : Nat :=
  let arms := [armDigit n, armDigit (n / 8), armDigit (n / 64)]
  if complete arms (n ≥ 512) then 0 else 1

-- Product modes 0, 1 and 2 mean unrestricted, affine and strict.
def productMode (xs : List Nat) : Nat := xs.foldr max 0

theorem strict_component (xs : List Nat) :
    2 ≤ productMode xs ↔ ∃ x ∈ xs, 2 ≤ x := by
  induction xs with
  | nil => simp [productMode]
  | cons x xs ih =>
    change 2 ≤ max x (productMode xs) ↔ _
    simp
    rw [← ih]
    omega

theorem product_order (xs ys : List Nat) (h : xs.Perm ys) :
    productMode xs = productMode ys := by
  induction h with
  | nil => rfl
  | cons x h ih => exact congrArg (max x) ih
  | swap x y xs =>
    change max y (max x (productMode xs)) = max x (max y (productMode xs))
    omega
  | trans _ _ ih jh => exact ih.trans jh

def projection (m copies : Nat) : Nat :=
  if m = 2 then (if copies = 0 then 40 else if copies = 1 then 0 else 39)
  else if m = 1 ∧ 1 < copies then 268 else 0

theorem transfer_exact (m copies : Nat) (hm : m ≤ 2) :
    projection m copies = 0 ↔ (m = 2 → copies = 1) ∧ (m = 1 → copies ≤ 1) := by
  unfold projection
  split <;> split <;> try split
  all_goals omega

def productRow (n : Nat) : Nat :=
  projection (productMode [n % 3, n / 3 % 3, n / 9 % 3]) (n / 27)

-- A concrete variant must never have a stronger usage requirement
-- than the opaque sum. The maximum is the least such upper bound.
def sumMode (variants : List (List Nat)) : Nat :=
  productMode (variants.map productMode)

theorem bounded_components (xs : List Nat) (limit : Nat) :
    productMode xs ≤ limit ↔ ∀ x ∈ xs, x ≤ limit := by
  induction xs with
  | nil => simp [productMode]
  | cons x xs ih =>
    change max x (productMode xs) ≤ limit ↔ _
    simp
    rw [← ih]
    omega

theorem sum_least_bound (variants : List (List Nat)) (limit : Nat) :
    sumMode variants ≤ limit ↔ ∀ fields ∈ variants, ∀ x ∈ fields, x ≤ limit := by
  simp [sumMode, bounded_components]

def encodeResult (ok err : Nat) : Nat :=
  if ok ≥ 1048576 ∨ err ≥ 1048576 then 0
  else if ok < 8 ∧ err < 8 then 65536 + ok + 8 * err
  else 1099511627776 + ok + 1048576 * err

def decodeResult (n : Nat) : Nat × Nat :=
  if n ≥ 1099511627776 ∧ n < 2199023255552 then
    ((n - 1099511627776) % 1048576, (n - 1099511627776) / 1048576)
  else if n ≥ 65536 ∧ n < 65600 then
    ((n - 65536) % 8, (n - 65536) / 8)
  else (0, 0)

theorem result_roundtrip (ok err : Nat) (h : ok < 1048576) (k : err < 1048576) :
    decodeResult (encodeResult ok err) = (ok, err) := by
  unfold encodeResult
  split <;> try omega
  split <;> unfold decodeResult
  all_goals split <;> try omega
  all_goals try split
  all_goals simp only [Prod.mk.injEq] <;> omega

theorem result_fits_i64 (ok err : Nat) : encodeResult ok err < 2^63 := by
  unfold encodeResult
  split <;> try omega
  split <;> omega

def descriptor (i : Nat) : Nat :=
  ([0, 1, 2, 3, 7, 8, 1024, 1025, 65535, 65536, 263168, 1048575, 1048576] : List Nat)[i]!

def resultRows : IO Unit := do
  for i in List.range 13 do
    for j in List.range 13 do
      let packed := encodeResult (descriptor i) (descriptor j)
      let pair := decodeResult packed
      IO.println s!"{packed} {pair.1} {pair.2}"

def derefAction (borrowed : Bool) (mode depth : Nat) (projection : Int) : Nat :=
  if borrowed && mode != 0 then (if projection = depth then 1 else 38) else 0

theorem view_exact (b : Bool) (m d : Nat) (p : Int) :
    derefAction b m d p = 1 ↔ b = true ∧ m ≠ 0 ∧ p = d := by
  unfold derefAction
  split <;> simp_all
  all_goals grind

theorem nested_move_denied (m d offset : Nat) (hm : m ≠ 0) (h : 0 < offset) :
    derefAction true m (d + offset) d = 38 := by
  simp [derefAction, hm]
  omega

def viewRow (i : Nat) : Nat :=
  derefAction (decide (i ≥ 60)) (i / 20 % 3) (i / 5 % 4) ((i % 5 : Nat) - (1 : Int))

-- The implementation checks the quotient before forming the product.
-- The oracle below forms the unbounded integer first.
theorem decimal_step_exact (n digit : Nat) (hd : digit < 10) :
    n ≤ (9223372036854775807 - digit) / 10 ↔
      n * 10 + digit ≤ 9223372036854775807 := by
  omega

def tupleRow (i : Nat) : Int :=
  let n : Int := 922337203685477578 + ↑(i / 12)
  let digit : Int := ↑(i % 12) - 1
  let value := n * 10 + digit
  if 0 ≤ digit ∧ digit < 10 ∧ value ≤ 9223372036854775807 then value else -1

def projectSlot {α : Type} (view : α → α) : List α → Nat → Option α
  | [], _ => none
  | a :: _, 0 => some (view a)
  | _ :: rest, i+1 => projectSlot view rest i

theorem projection_exact {α : Type} (view : α → α) (xs : List α) (i : Nat) :
    projectSlot view xs i = xs[i]?.map view := by
  induction xs generalizing i with
  | nil => simp [projectSlot]
  | cons a xs ih => cases i <;> simp [projectSlot, ih]

-- Method dispatch is classified after evaluating a non-identifier receiver.
inductive Passing where
  | absent | take | read | write

inductive Source where
  | owner | shared | exclusive

inductive Action where
  | evaluated | move | share | reserve | temporary | conflict | drop
  deriving DecidableEq

def dispatch (mode : Nat) (self : Passing) (src : Source) (named : Bool) : Action :=
  if mode = 0 then .evaluated else
  match self, src with
  | .absent, _ => .evaluated
  | .take, .owner => if named then .move else .evaluated
  | .take, _ => .conflict
  | .write, .shared => .conflict
  | .read, .owner => if named then .share else if mode = 2 then .drop else .evaluated
  | .write, .owner => if named then .reserve else if mode = 2 then .drop else .evaluated
  | _, _ => if named then .evaluated else .temporary

theorem move_exact (mode : Nat) (self : Passing) (src : Source) (named : Bool) :
    dispatch mode self src named = .move ↔
    mode ≠ 0 ∧ self = .take ∧ src = .owner ∧ named = true := by
  cases self <;> cases src <;> cases named <;> simp [dispatch] <;> grind

theorem no_upgrade (mode : Nat) (h : mode ≠ 0) (named : Bool) :
    dispatch mode .write .shared named = .conflict := by
  simp [dispatch, h]

theorem strict_temporary (self : Passing) (h : self = .read ∨ self = .write) :
    dispatch 2 self .owner false = .drop := by
  rcases h with rfl | rfl <;> rfl

def receiverRow (i : Nat) : Nat :=
  let self : Passing := match i / 3 % 4 with
    | 0 => .absent | 1 => .take | 2 => .read | _ => .write
  let source : Source := match i / 12 % 3 with
    | 0 => .owner | 1 => .shared | _ => .exclusive
  match dispatch (i % 3) self source (decide (i ≥ 36)) with
  | .evaluated => 0 | .move => 1 | .share => 2 | .reserve => 3
  | .temporary => 4 | .conflict => 38 | .drop => 40

-- A transparent body passes precisely the ordered parameter list to the
-- first parameter. An explicit return does not change that list.
def forwards {α : Type} [DecidableEq α] (typed target single : Bool)
    (params args : List α) : Bool :=
  typed && target && single && decide (params = args)

theorem forward_exact {α : Type} [DecidableEq α] (t c s : Bool) (p a : List α) :
    forwards t c s p a = true ↔ t = true ∧ c = true ∧ s = true ∧ p = a := by
  simp [forwards, and_assoc]

theorem forward_arity {α : Type} [DecidableEq α] (t c s : Bool) (p a : List α)
    (h : forwards t c s p a = true) : p.length = a.length :=
  congrArg List.length ((forward_exact t c s p a).mp h).2.2.2

def forwardRow (i : Nat) : Nat :=
  let flags := i / 9
  let p := List.range (i % 3)
  let a := (List.range (i / 3 % 3)).map fun j => if flags / 4 % 2 = 1 then 1 - j else j
  if forwards (decide (flags % 2 = 0)) (decide (flags / 2 % 2 = 0))
      (decide (flags / 16 % 2 = 0)) p a then 1 else 0

structure Observation where
  present : Bool
  same : Bool
  consumed : Bool
  affine : Bool
  state : Nat
  exclusive : Bool

def validRead (o : Observation) : Prop :=
  o.present = true ∧ o.same = true ∧ o.consumed = false ∧
  o.state ≠ 2 ∧ (o.exclusive = true → o.state = 0)

def readCode (o : Observation) : Nat :=
  if !o.present || !o.same || o.consumed then (if o.affine then 268 else 39)
  else if o.exclusive && o.state != 0 then 38
  else if o.state = 2 then 37
  else 0

theorem read_exact (o : Observation) : readCode o = 0 ↔ validRead o := by
  unfold readCode validRead
  grind

def validateReads : List Observation → Nat
  | [] => 0
  | h :: t => if readCode h = 0 then validateReads t else readCode h

theorem reads_exact (xs : List Observation) :
    validateReads xs = 0 ↔ ∀ x ∈ xs, validRead x := by
  induction xs with
  | nil => simp [validateReads]
  | cons h t ih =>
    by_cases ok : readCode h = 0
    · simp [validateReads, ok, ih, (read_exact h).mp ok]
    · simp [validateReads, ok, mt (read_exact h).mpr ok]

theorem refill_invalidates (o : Observation) (epoch replacements : Nat) (pos : 0 < replacements) :
    readCode { o with present := true, consumed := false, same := decide (epoch = epoch + replacements) } ≠ 0 := by
  intro h
  have eq := ((read_exact _).mp h).2.1
  simp at eq
  omega

def readRow (i : Nat) : Nat :=
  readCode ⟨decide (i % 2 = 1), decide (i / 2 % 2 = 1), decide (i / 4 % 2 = 1),
    decide (i / 8 % 2 = 1), i / 16 % 3, decide (i ≥ 48)⟩

-- The generation at a join is the maximum across its reachable exits.
def latestGeneration : List Nat → Nat
  | [] => 0
  | g :: gs => max g (latestGeneration gs)

theorem generation_bound (xs : List Nat) (g : Nat) :
    latestGeneration xs ≤ g ↔ ∀ x ∈ xs, x ≤ g := by
  induction xs with
  | nil => simp [latestGeneration]
  | cons h t ih =>
    simp [latestGeneration, ← ih]
    omega

def replayed (created entered called captured back : Nat) : Bool :=
  decide (created ≤ entered ∧ entered < called ∧ captured < back)

theorem replay_exact (born loopStart callAt g : Nat) (edges : List Nat) :
    replayed born loopStart callAt g (latestGeneration edges) = true ↔
      born ≤ loopStart ∧ loopStart < callAt ∧ ∃ x ∈ edges, g < x := by
  have h : g < latestGeneration edges ↔ ∃ x ∈ edges, g < x := by
    rw [← Nat.not_le, generation_bound]
    simp
  simp [replayed, h]

theorem fresh_per_iteration (born start called g last : Nat) (h : start < born) :
    replayed born start called g last = false := by
  simp [replayed, Nat.not_le.mpr h]

def replayRow (i : Nat) : Nat :=
  if replayed (i % 3) (i / 3 % 3) (i / 9 % 3) (i / 27 % 3) (i / 81 % 3) then 1 else 0

structure CaptureKey where
  created : Nat
  slot : Nat
  generation : Nat
  exclusive : Bool
  deriving DecidableEq

def joinReads (acc : List CaptureKey) : List CaptureKey → List CaptureKey
  | [] => acc
  | k :: ks => joinReads (if k ∈ acc then acc else k :: acc) ks

theorem join_members (k : CaptureKey) (xs ys : List CaptureKey) :
    k ∈ joinReads xs ys ↔ k ∈ xs ∨ k ∈ ys := by
  induction ys generalizing xs with
  | nil => simp [joinReads]
  | cons h t ih =>
    rw [joinReads, ih]
    by_cases has : h ∈ xs
    · simp [has]
      grind
    · simp [has, or_assoc, or_left_comm]

theorem joint_validation (observe : CaptureKey → Observation) (xs ys : List CaptureKey) :
    validateReads ((joinReads xs ys).map observe) = 0 ↔
    validateReads (xs.map observe) = 0 ∧ validateReads (ys.map observe) = 0 := by
  simp only [reads_exact, List.forall_mem_map, join_members]
  grind

-- Integer calling convention used for Linux AArch64 closure descriptors.
-- The environment consumes x0 and shifts each argument by one position.
inductive WordLocation where
  | reg (index : Nat)
  | stack (byteOffset : Nat)
  deriving DecidableEq

def argumentAt (descriptor : Bool) (i : Nat) : WordLocation :=
  let pos := i + descriptor.toNat
  if pos < 8 then .reg pos else .stack ((pos - 8) * 8)

def outgoingBytes (descriptor : Bool) (argc : Nat) : Nat :=
  ((argc + descriptor.toNat - 8 + 1) / 2) * 16

theorem independent_arguments (d : Bool) (i j : Nat) :
    argumentAt d i = argumentAt d j ↔ i = j := by
  unfold argumentAt
  dsimp
  split <;> split <;> simp <;> omega

theorem reserved_environment (i : Nat) : argumentAt true i ≠ .reg 0 := by
  simp [argumentAt, Bool.toNat]
  split <;> simp

theorem spill_in_frame (d : Bool) (i argc offset : Nat) (h : i < argc)
    (loc : argumentAt d i = .stack offset) : offset + 8 ≤ outgoingBytes d argc := by
  simp only [argumentAt] at loc
  split at loc
  · contradiction
  · simp only [WordLocation.stack.injEq] at loc
    unfold outgoingBytes
    omega

theorem aligned_frame (d : Bool) (argc : Nat) : outgoingBytes d argc % 16 = 0 := by
  simp [outgoingBytes]

-- A mutable callback has a separate obligation set at each lexical slot.
-- A store replaces that set. Only reachable alternatives are joined.
abbrev CallbackState := Nat → List CaptureKey

def install (s : CallbackState) (dst : Nat) (rhs : List CaptureKey) : CallbackState :=
  fun k => if k = dst then rhs else s k

def mergeCallbacks (a b : CallbackState) : CallbackState :=
  fun k => joinReads (a k) (b k)

theorem store_replaces (s : CallbackState) (dst : Nat) (rhs : List CaptureKey) :
    install s dst rhs dst = rhs := by simp [install]

theorem store_preserves_alias (s : CallbackState) (dst other : Nat)
    (h : other ≠ dst) (rhs : List CaptureKey) :
    install s dst rhs other = s other := by simp [install, h]

theorem conditional_store (observe : CaptureKey → Observation) (s : CallbackState)
    (dst : Nat) (rhs : List CaptureKey) :
    validateReads ((mergeCallbacks s (install s dst rhs) dst).map observe) = 0 ↔
      validateReads ((s dst).map observe) = 0 ∧ validateReads (rhs.map observe) = 0 := by
  simp only [mergeCallbacks, store_replaces, joint_validation]

theorem both_store (observe : CaptureKey → Observation) (s : CallbackState)
    (dst : Nat) (lhs rhs : List CaptureKey) :
    validateReads ((mergeCallbacks (install s dst lhs) (install s dst rhs) dst).map observe) = 0 ↔
      validateReads (lhs.map observe) = 0 ∧ validateReads (rhs.map observe) = 0 := by
  simp only [mergeCallbacks, store_replaces, joint_validation]

-- The oldest last-write time among the reachable arms is the point
-- guaranteed by all arms. The clock cut is taken before the loop guard.
theorem definite_store (cut a b : Nat) :
    cut < min a b ↔ cut < a ∧ cut < b := by omega

def coversBack (checked carried : List CaptureKey) (latest : Nat → Nat) : Prop :=
  ∀ k ∈ carried, k ∈ checked ∧ latest k.slot ≤ k.generation

theorem covered_replay (observe : CaptureKey → Observation)
    (checked carried : List CaptureKey) (latest : Nat → Nat)
    (cover : coversBack checked carried latest)
    (ok : validateReads (checked.map observe) = 0) :
    validateReads (carried.map observe) = 0 := by
  simp only [reads_exact, List.forall_mem_map] at ok ⊢
  intro k hk
  exact ok k (cover k hk).1

theorem stale_replay_refused (checked carried : List CaptureKey)
    (latest : Nat → Nat) (k : CaptureKey) (hk : k ∈ carried)
    (stale : k.generation < latest k.slot) : ¬ coversBack checked carried latest := by
  intro cover
  exact Nat.not_le.mpr stale (cover k hk).2

theorem all_back_edges (checked a b : List CaptureKey) (latest : Nat → Nat) :
    coversBack checked (joinReads a b) latest ↔
      coversBack checked a latest ∧ coversBack checked b latest := by
  simp only [coversBack, join_members]
  grind

def atLoopExit (cut written : Nat) (exits carried : List CaptureKey) : List CaptureKey :=
  if written ≤ cut then joinReads exits carried else exits

theorem loop_exit_validation (observe : CaptureKey → Observation)
    (cut written : Nat) (exits carried : List CaptureKey) :
    validateReads ((atLoopExit cut written exits carried).map observe) = 0 ↔
    validateReads (exits.map observe) = 0 ∧
      (written ≤ cut → validateReads (carried.map observe) = 0) := by
  by_cases h : written ≤ cut <;> simp [atLoopExit, h, joint_validation]

-- Exhaust all subsets of two observed slots, on the read path and the
-- carried path, independently varying generation changes and dominance.
def probeKey (i : Nat) : CaptureKey := ⟨1, i, 1, false⟩

def probeSet (mask : Nat) : List CaptureKey :=
  (if mask % 2 = 1 then [probeKey 0] else []) ++
  (if mask / 2 % 2 = 1 then [probeKey 1] else [])

def callbackRow (i : Nat) : Nat :=
  let checked := probeSet (i % 4)
  let carried := probeSet (i / 4 % 4)
  let moved := probeSet (i / 16 % 4)
  let written := i / 64 % 2
  let read := i / 128 % 2
  let covered := carried.all fun k => checked.contains k && !(moved.contains k)
  let result := atLoopExit 0 written checked carried
  if read == 1 && written == 0 && !covered then 39 else
    (if result.contains (probeKey 0) then 1 else 0) +
    (if result.contains (probeKey 1) then 2 else 0)

-- Exact keys remain distinct at a join. For replay, an exclusive check
-- includes the shared requirement on the very same owner incarnation.
def readCovers (known wanted : CaptureKey) : Bool :=
  known.slot == wanted.slot && known.generation == wanted.generation &&
    (known.exclusive || !wanted.exclusive)

def coverClock (wanted : CaptureKey) : List CaptureKey → Option Nat
  | [] => none
  | h :: t =>
    let rest := coverClock wanted t
    if readCovers h wanted then
      some (min h.created (rest.getD h.created))
    else rest

theorem clock_witness (wanted : CaptureKey) (xs : List CaptureKey) (cut : Nat) :
    (∃ n, coverClock wanted xs = some n ∧ n ≤ cut) ↔
      ∃ k ∈ xs, readCovers k wanted = true ∧ k.created ≤ cut := by
  induction xs with
  | nil => simp [coverClock]
  | cons h t ih =>
    cases e : coverClock wanted t <;> cases hcov : readCovers h wanted <;>
      simp [coverClock, e, hcov] at * <;> grind

def readsCovered (checked carried : List CaptureKey) : Prop :=
  ∀ k ∈ carried, ∃ h ∈ checked, readCovers h k = true

-- Availability and borrowing state belong to a slot and generation.
-- Only the requested access mode comes from the particular closure.
def viewAt (env : Nat → Nat → Observation) (k : CaptureKey) : Observation :=
  { env k.slot k.generation with exclusive := k.exclusive }

theorem access_subsumption (env : Nat → Nat → Observation) (a b : CaptureKey)
    (h : readCovers a b = true) (ok : validRead (viewAt env a)) :
    validRead (viewAt env b) := by
  simp [readCovers, viewAt, validRead] at *
  grind

theorem replay_validation (env : Nat → Nat → Observation) (checked carried : List CaptureKey)
    (cover : readsCovered checked carried)
    (ok : validateReads (checked.map (viewAt env)) = 0) :
    validateReads (carried.map (viewAt env)) = 0 := by
  simp only [reads_exact, List.forall_mem_map] at ok ⊢
  intro k hk
  obtain ⟨h, hh, covers⟩ := cover k hk
  exact access_subsumption env h k covers (ok h hh)

-- All reads in the inner loop are after the enclosing cut. A carried
-- clock need only be added when it precedes the checked witness.
theorem outer_replay_exact (known wanted cut callAt gen back : Nat) :
    (replayed known cut callAt gen back ||
      (decide (wanted < known) && replayed wanted cut callAt gen back)) =
      replayed (min known wanted) cut callAt gen back := by
  apply Bool.eq_iff_iff.mpr
  simp [replayed]
  omega

-- The exact-key coversBack rule is sufficient, but a later callback can
-- also rely on a stronger check from a different creation clock.
def replayEligible (checked carried : List CaptureKey) (latest : Nat → Nat) : Prop :=
  ∀ k ∈ carried, (coverClock k checked).isSome = true ∧ latest k.slot ≤ k.generation

theorem clock_exists (k : CaptureKey) (xs : List CaptureKey) :
    (coverClock k xs).isSome = true ↔ ∃ h ∈ xs, readCovers h k = true := by
  constructor
  · intro ok
    obtain ⟨n, hn⟩ := Option.isSome_iff_exists.mp ok
    obtain ⟨h, hh, hc, _⟩ := (clock_witness k xs n).mp ⟨n, hn, Nat.le_refl _⟩
    exact ⟨h, hh, hc⟩
  · rintro ⟨h, hh, hc⟩
    obtain ⟨n, hn, _⟩ := (clock_witness k xs h.created).mpr ⟨h, hh, hc, Nat.le_refl _⟩
    exact Option.isSome_iff_exists.mpr ⟨n, hn⟩

theorem eligible_preserves (env : Nat → Nat → Observation) (checked carried : List CaptureKey)
    (latest : Nat → Nat) (safe : replayEligible checked carried latest)
    (ok : validateReads (checked.map (viewAt env)) = 0) :
    validateReads (carried.map (viewAt env)) = 0 ∧
      ∀ k ∈ carried, latest k.slot ≤ k.generation := by
  exact ⟨replay_validation env checked carried
    (fun k h => (clock_exists k checked).mp (safe k h).1) ok,
    fun k h => (safe k h).2⟩

theorem eligible_union (checked a b : List CaptureKey) (latest : Nat → Nat) :
    replayEligible checked (joinReads a b) latest ↔
      replayEligible checked a latest ∧ replayEligible checked b latest := by
  simp only [replayEligible, join_members]
  grind

theorem exact_implies_eligible (checked carried : List CaptureKey) (latest : Nat → Nat)
    (strong : coversBack checked carried latest) : replayEligible checked carried latest := by
  intro k hk
  exact ⟨(clock_exists k checked).mpr ⟨k, (strong k hk).1, by simp [readCovers]⟩,
    (strong k hk).2⟩

def birthRow (i : Nat) : Nat :=
  let left : CaptureKey := ⟨i % 3 + 1, 0, 1, decide (i / 9 % 2 = 1)⟩
  let right : CaptureKey := ⟨i / 3 % 3 + 1, i / 36 % 2, i / 72 % 2 + 1, decide (i / 18 % 2 = 1)⟩
  let cut := i / 144 % 3 + 1
  let back := i / 432 % 2 + 1
  if !readCovers left right then 1 else
    if replayed (min left.created right.created) cut 5 1 back then 2 else 0

-- One word per slot. A nonzero word addresses the payload cell.
def readOption (mem : Nat → Nat) (word : Nat) : Option Nat :=
  if word = 0 then none else some (mem word)

def represents (mem : Nat → Nat) (slot : Nat) : Option Nat → Prop
  | none => mem slot = 0
  | some v => mem slot ≠ 0 ∧ mem (mem slot) = v

theorem borrowed_option_exact (mem : Nat → Nat) (slot : Nat) (v : Option Nat) :
    readOption mem (mem slot) = v ↔ represents mem slot v := by
  cases v <;> unfold readOption represents <;> split <;> simp_all

theorem borrowed_option_frame (mem next : Nat → Nat) (slot : Nat) (v : Option Nat)
    (valid : represents mem slot v) (word : next slot = mem slot)
    (cell : mem slot ≠ 0 → next (mem slot) = mem (mem slot)) :
    readOption next (next slot) = v := by
  apply (borrowed_option_exact ..).mpr
  cases v with
  | none => exact word.trans valid
  | some x =>
    obtain ⟨nz, val⟩ := valid
    exact ⟨by rwa [word], by rw [word, cell nz, val]⟩

-- Use addresses distinct from all test payloads. Index zero is None.
def optionRow (i : Nat) : String :=
  let mem := fun addr => if addr = 100 then (if i = 0 then 0 else 101)
                         else if addr = 101 then i - 1 else 0
  let n := (readOption mem (mem 100)).getD 99
  s!"{n} {n} {n} {n}"

-- A whole binding retains the slot. Tags and payloads inspect its contents.
def matchWords (mem : Nat → Nat) (slot : Nat) := (mem slot, slot)

theorem whole_binding (mem : Nat → Nat) (slot : Nat) (v : Option Nat)
    (valid : represents mem slot v) :
    readOption mem (matchWords mem slot).1 = v ∧
    represents mem (matchWords mem slot).2 v :=
  ⟨(borrowed_option_exact ..).mpr valid, valid⟩

def invoke (used : Bool) (own older cut callAt gen back : Nat) : Bool :=
  used && replayed (min own older) cut callAt gen back

theorem dormant (own older cut callAt gen back : Nat) :
    invoke false own older cut callAt gen back = false := rfl

theorem invoked (own older cut callAt gen back : Nat) :
    invoke true own older cut callAt gen back =
      (replayed own cut callAt gen back || replayed older cut callAt gen back) := by
  apply Bool.eq_iff_iff.mpr
  simp [invoke, replayed]
  omega

end LinearRefill

#print axioms LinearRefill.borrowed_option_exact
#print axioms LinearRefill.borrowed_option_frame

#print axioms LinearRefill.generation_bound
#print axioms LinearRefill.replay_exact
#print axioms LinearRefill.fresh_per_iteration

#print axioms LinearRefill.read_exact
#print axioms LinearRefill.reads_exact
#print axioms LinearRefill.join_members
#print axioms LinearRefill.joint_validation
#print axioms LinearRefill.store_replaces
#print axioms LinearRefill.store_preserves_alias
#print axioms LinearRefill.conditional_store
#print axioms LinearRefill.both_store
#print axioms LinearRefill.definite_store
#print axioms LinearRefill.covered_replay
#print axioms LinearRefill.stale_replay_refused
#print axioms LinearRefill.all_back_edges
#print axioms LinearRefill.loop_exit_validation
#print axioms LinearRefill.clock_witness
#print axioms LinearRefill.access_subsumption
#print axioms LinearRefill.replay_validation
#print axioms LinearRefill.outer_replay_exact
#print axioms LinearRefill.clock_exists
#print axioms LinearRefill.eligible_preserves
#print axioms LinearRefill.eligible_union
#print axioms LinearRefill.exact_implies_eligible
#print axioms LinearRefill.independent_arguments
#print axioms LinearRefill.reserved_environment
#print axioms LinearRefill.spill_in_frame
#print axioms LinearRefill.aligned_frame
#print axioms LinearRefill.refill_invalidates

#print axioms LinearRefill.forward_exact
#print axioms LinearRefill.forward_arity

#print axioms LinearRefill.move_exact
#print axioms LinearRefill.no_upgrade
#print axioms LinearRefill.strict_temporary

#print axioms LinearRefill.decimal_step_exact
#print axioms LinearRefill.projection_exact

#print axioms LinearRefill.view_exact
#print axioms LinearRefill.nested_move_denied

#print axioms LinearRefill.slot_exact
#print axioms LinearRefill.scan_exact
#print axioms LinearRefill.edge_exact
#print axioms LinearRefill.strict_exit_agreement
#print axioms LinearRefill.affine_exit_available
#print axioms LinearRefill.strict_fold_exact
#print axioms LinearRefill.boolean_covered
#print axioms LinearRefill.open_covered
#print axioms LinearRefill.strict_component
#print axioms LinearRefill.product_order
#print axioms LinearRefill.transfer_exact
#print axioms LinearRefill.bounded_components
#print axioms LinearRefill.sum_least_bound
#print axioms LinearRefill.result_roundtrip
#print axioms LinearRefill.result_fits_i64
#print axioms LinearRefill.whole_binding
#print axioms LinearRefill.dormant
#print axioms LinearRefill.invoked
