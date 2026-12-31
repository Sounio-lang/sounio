/-
  SCCore.lean — ADR-032 step 1: the Lean fragment of Sounio Core (SC), with
  Amendment A1 (declared Knightian identity, release of the Knightian precise-requirement refusal (E314 in Madaros) by proved
  cancellation).

  Scope of this fragment (docs/compiler/SC_GRAMMAR_AND_TYPING.md §5):
    literals, `let`, linear and bilinear arithmetic, Knowledge values whose
    aleatory (A) and Knightian (K) source sets are tracked separately, named
    Knightian sources with declared bounds AND a declared identity (quantity or
    occurrence), named aleatory sources, pairs with per-field projection,
    calls to earlier-defined functions instantiated per call site, opaque calls
    (recursion / extern) summarised as `Unknown`, the precise requirement
    `require` (no Knightian term that is not provably zero) and the exact
    requirement `requireExact` (no source at all).

  Amendment A1 (docs/decisions/adr-032-epistemic-typed-core.md):
    * A1.4 — every Knightian source declares its identity: `Ident.quantity`
      (one unknown shared by name) or `Ident.occurrence key` (one unknown per
      observation). A declared join is modelled as an `author` key.
    * A1.3 — a Knightian term whose coefficient is proved zero on the
      same-identity normal form (`normF`) does not block `require`. Only
      quantity and `io`-key sources release; `author` keys and fresh residues
      never do. "Proved" is symbolic: it never consults a float.

  What the model does NOT represent (stated, not hidden):
    * E335 (a Knightian source with no `identity:`) and E337 (`occurrence`
      given a key that is neither an `ObsKey` nor `author(...)`) are
      UNREPRESENTABLE: `Expr.knight` always carries an `Ident`, and `Key` has
      only the two constructors. They are checker/parser refusals before this
      fragment starts.
    * HYPOTHESIS (reader station, ADR-032 A1.6.4 / ADR-036 S2): in the model a
      program may write an `io` key directly; in the language only the dataset
      reader yields one. Equality of `io` keys (`Key.io d r = Key.io d' r'`) is
      ASSUMED to be datum identity: same digest and same row, the same
      observation. Nothing here proves that the reader guarantees it; it is the
      reader's obligation.

  Not in this fragment: Core Lint, semantic refinement (theorem d), summaries
  as data (calls are typed by instantiating the body).

  Theorems:
    (a) `sc_sound` — a well-typed expression never gets stuck, and its value
        has its type: each runtime term lies in the static set of its kind, and
        a static Knightian linear form `some l` equals the runtime form.
    (b) the same theorem, read for the refusals: a well-typed `require` never
        fails at run time as imprecise (E230 is sound), a well-typed
        `requireExact` never either, and a program whose named-bound table is
        consistent never meets two runtime terms of one named Knightian source
        with different bounds (E314 is sound). `require_refused_iff` says when
        the checker refuses, `author_never_releases` and
        `no_invented_cancellation` that no false cancellation is invented.
    `proj_carries_field_set`: a projection's type is the field's type, not a
    join over the aggregate.

  No `sorry`, no `axiom`, no `native_decide`.
-/

set_option linter.unusedSimpArgs false
set_option linter.unnecessarySimpa false

namespace SCCore

/-! ## 1. Sources, sets, types -/

/-- An observation key. `io d r`: the row `r` of the dataset with digest `d`
    (only the reader yields one in the language; see the header hypothesis).
    `author l`: an author-declared key; a declared join is modelled as an
    author key. -/
inductive Key where
  | io (digest row : Nat)
  | author (label : Nat)
  deriving DecidableEq, Repr

/-- A source. `quantity n`: one unknown quantity named `n`. `occurrence n k`:
    one unknown per observation, named `n` (the bounds are shared by name),
    identified by the key `k`. `fresh node path`: a residue created by the
    bilinear node `node` under the call path `path` (innermost call site
    first); it has no name and never releases. Whether a source is aleatory or
    Knightian is carried by the runtime term (`Term.kn`), not by the name (a
    named aleatory source is modelled as a `quantity` source). -/
inductive Src where
  | quantity (n : Nat)
  | occurrence (n : Nat) (k : Key)
  | fresh (node : Nat) (path : List Nat)
  deriving DecidableEq, Repr

/-- A1.4 "Release applies only to quantity names, bindings, and I/O ObsKeys":
    a proved zero coefficient on such a source releases the precise-requirement refusal (E314 in Madaros). `author` keys and
    fresh residues never release. -/
def Src.releasing : Src → Bool
  | .quantity _ => true
  | .occurrence _ (.io _ _) => true
  | .occurrence _ (.author _) => false
  | .fresh _ _ => false

/-- The declared name of a source (E314 ranges over names), if it has one. -/
def Src.name? : Src → Option Nat
  | .quantity n => some n
  | .occurrence n _ => some n
  | .fresh _ _ => none

/-- A static set: `known S` (every runtime source of that kind is in `S`) or
    `unknown`. -/
inductive SSet where
  | known (s : List Src)
  | unknown
  deriving DecidableEq, Repr

/-- Join of the lattice Known(S) ⊑ Known(S ∪ T) ⊑ Unknown. -/
def SSet.join : SSet → SSet → SSet
  | .known a, .known b => .known (a ++ b)
  | _, _ => .unknown

/-- Membership in a static set; everything is a member of `unknown`. -/
def inSet : SSet → Src → Prop
  | .known S, s => s ∈ S
  | .unknown, _ => True

theorem inSet_join_l {a b : SSet} {s : Src} (h : inSet a s) : inSet (a.join b) s := by
  cases a <;> cases b <;> simp_all [SSet.join, inSet]

theorem inSet_join_r {a b : SSet} {s : Src} (h : inSet b s) : inSet (a.join b) s := by
  cases a <;> cases b <;> simp_all [SSet.join, inSet]

/-- The static Knightian linear form: `some l` mirrors, in order, the list of
    `(source, coefficient)` pairs of the Knightian terms of every value of the
    type; `none` means it is not tracked. -/
abbrev LinF := List (Src × Int)

inductive Ty where
  | num
  /-- Knowledge with an aleatory set `a`, a Knightian set `k` and the static
      Knightian linear form `f`. -/
  | kn (a k : SSet) (f : Option LinF)
  | pair (t u : Ty)
  deriving DecidableEq, Repr

/-! ## 2. Expressions -/

/-- The declared identity of a Knightian source (A1.4). -/
inductive Ident where
  | quantity
  | occurrence (k : Key)
  deriving DecidableEq, Repr

/-- The source a declared Knightian name denotes. -/
def Ident.src (n : Nat) : Ident → Src
  | .quantity => .quantity n
  | .occurrence k => .occurrence n k

inductive Expr where
  | lit (v : Int)
  /-- A named Knightian source with declared bounds and declared identity. -/
  | knight (n : Nat) (lo hi : Int) (id : Ident)
  /-- A named aleatory source with standard uncertainty `sd`. -/
  | gauss (n : Nat) (sd : Int)
  | var (x : Nat)
  | let_ (x : Nat) (e b : Expr)
  | add (a b : Expr)
  | sub (a b : Expr)
  | scale (c : Int) (a : Expr)
  | mulk (node : Nat) (a b : Expr)
  | pair (a b : Expr)
  | fst (a : Expr)
  | snd (a : Expr)
  /-- Call of function `f` (one argument, bound to variable 0) at site `site`. -/
  | call (site f : Nat) (a : Expr)
  /-- Call whose body is not analysed (recursion, extern): summary `Unknown`. -/
  | opq (f : Nat) (a : Expr)
  /-- Precise requirement: the value must carry no Knightian term that is not
      provably zero. -/
  | require (a : Expr)
  /-- Exact requirement: the value must carry no source at all. -/
  | requireExact (a : Expr)
  deriving DecidableEq, Repr

/-- The named Knightian declarations occurring in an expression. -/
def knights : Expr → List (Nat × Int × Int)
  | .lit _ => []
  | .knight n lo hi _ => [(n, lo, hi)]
  | .gauss _ _ => []
  | .var _ => []
  | .let_ _ e b => knights e ++ knights b
  | .add a b => knights a ++ knights b
  | .sub a b => knights a ++ knights b
  | .scale _ a => knights a
  | .mulk _ a b => knights a ++ knights b
  | .pair a b => knights a ++ knights b
  | .fst a => knights a
  | .snd a => knights a
  | .call _ _ a => knights a
  | .opq _ a => knights a
  | .require a => knights a
  | .requireExact a => knights a

/-! ## 3. Values and dynamic semantics -/

structure Term where
  src : Src
  lo : Int
  hi : Int
  c : Int
  /-- `true`: Knightian; `false`: aleatory. -/
  kn : Bool
  deriving DecidableEq, Repr

inductive Val where
  | num (v : Int)
  | kn (c : Int) (ts : List Term)
  | pair (v w : Val)
  deriving DecidableEq, Repr

inductive Err where
  | stuck
  | fuel
  | imprecise
  | conflict
  deriving DecidableEq, Repr

/-- Two Knightian terms with one declared name (a quantity or an occurrence
    alike, E314) and different bounds. -/
def clash (t u : Term) : Bool :=
  match t.src.name?, u.src.name? with
  | some n, some m => t.kn && u.kn && n == m && (t.lo != u.lo || t.hi != u.hi)
  | _, _ => false

def conflict (ts : List Term) : Bool :=
  ts.any (fun t => ts.any (fun u => clash t u))

def Term.scale (k : Int) (t : Term) : Term := { t with c := k * t.c }

/-! ### The Knightian form, its normal form, and liveness (A1.3) -/

/-- The Knightian linear form of a term list: source and coefficient of every
    Knightian term, in order. -/
def knForm (ts : List Term) : LinF :=
  (ts.filter (fun t => t.kn)).map (fun t => (t.src, t.c))

/-- Sum of the coefficients of the entries whose source is `s`. -/
def coeffOf (s : Src) : LinF → Int
  | [] => 0
  | e :: r => (if e.1 = s then e.2 else 0) + coeffOf s r

/-- Add an entry to an association list, summing into an equal source. -/
def insertR (e : Src × Int) : LinF → LinF
  | [] => [e]
  | e' :: r => if e'.1 = e.1 then (e'.1, e'.2 + e.2) :: r else e' :: insertR e r

/-- Normal form. Releasing entries with equal source merge, summing the
    coefficients, and a merged sum of 0 is dropped (`Zc`). Non-releasing
    entries are kept as they are, in order, never merged and never dropped
    (their identity is not proved, so no cancellation is proved). -/
def normF (l : LinF) : LinF :=
  ((l.filter (fun e => e.1.releasing)).foldl (fun acc e => insertR e acc) []).filter
      (fun e => e.2 != 0)
    ++ l.filter (fun e => !e.1.releasing)

/-- A form is live when its normal form has a coefficient that is not 0. -/
def live (l : LinF) : Bool := (normF l).any (fun e => e.2 != 0)

def absI (x : Int) : Int := if x < 0 then -x else x

def rad : List Term → Int
  | [] => 0
  | t :: ts => absI t.c * (absI t.lo + absI t.hi) + rad ts

def mkKn (c : Int) (ts : List Term) : Except Err Val :=
  if conflict ts then .error .conflict else .ok (.kn c ts)

def addV : Val → Val → Except Err Val
  | .num a, .num b => .ok (.num (a + b))
  | .num a, .kn c ts => .ok (.kn (a + c) ts)
  | .kn c ts, .num b => .ok (.kn (c + b) ts)
  | .kn c ts, .kn d us => mkKn (c + d) (ts ++ us)
  | _, _ => .error .stuck

def scaleV (k : Int) : Val → Except Err Val
  | .num a => .ok (.num (k * a))
  | .kn c ts => .ok (.kn (k * c) (ts.map (Term.scale k)))
  | .pair _ _ => .error .stuck

def mulV (node : Nat) (p : List Nat) : Val → Val → Except Err Val
  | .num a, .num b => .ok (.num (a * b))
  | .num a, .kn c ts => .ok (.kn (a * c) (ts.map (Term.scale a)))
  | .kn c ts, .num b => .ok (.kn (b * c) (ts.map (Term.scale b)))
  | .kn c ts, .kn d us =>
      -- Source-driven residue (2026-12-04): a product of two term-free
      -- Knowledge values is exact and creates no residue term.
      if ts = [] ∧ us = [] then .ok (.kn (c * d) []) else
      let r := rad ts * rad us
      mkKn (c * d) (ts.map (Term.scale d) ++ us.map (Term.scale c)
                     ++ [{ src := .fresh node p, lo := -r, hi := r, c := 1,
                           kn := (ts ++ us).any (·.kn) }])
  | _, _ => .error .stuck

def lookupE {α : Type} (x : Nat) : List (Nat × α) → Option α
  | [] => none
  | (y, v) :: rest => if x = y then some v else lookupE x rest

/-- Big-step evaluation with fuel. `fns` is the function table (body of
    function `f` at index `f`, argument bound to variable 0); `orc` gives the
    value of an opaque call. -/
def eval (orc : Nat → Val → Val) (fns : List Expr) :
    Nat → List (Nat × Val) → List Nat → Expr → Except Err Val
  | 0, _, _, _ => .error .fuel
  | fuel + 1, ρ, p, e =>
    match e with
    | .lit v => .ok (.num v)
    | .knight n lo hi id =>
        if lo ≤ hi then
          .ok (.kn 0 [{ src := id.src n, lo := lo, hi := hi, c := 1, kn := true }])
        else .error .conflict
    | .gauss n sd => .ok (.kn 0 [{ src := .quantity n, lo := -sd, hi := sd, c := 1, kn := false }])
    | .var x =>
        match lookupE x ρ with
        | some v => .ok v
        | none => .error .stuck
    | .let_ x e1 b =>
        match eval orc fns fuel ρ p e1 with
        | .error er => .error er
        | .ok v => eval orc fns fuel ((x, v) :: ρ) p b
    | .add a b =>
        match eval orc fns fuel ρ p a, eval orc fns fuel ρ p b with
        | .ok va, .ok vb => addV va vb
        | .error er, _ => .error er
        | _, .error er => .error er
    | .sub a b =>
        match eval orc fns fuel ρ p a, eval orc fns fuel ρ p b with
        | .ok va, .ok vb =>
            match scaleV (-1) vb with
            | .ok nb => addV va nb
            | .error er => .error er
        | .error er, _ => .error er
        | _, .error er => .error er
    | .scale k a =>
        match eval orc fns fuel ρ p a with
        | .ok v => scaleV k v
        | .error er => .error er
    | .mulk node a b =>
        match eval orc fns fuel ρ p a, eval orc fns fuel ρ p b with
        | .ok va, .ok vb => mulV node p va vb
        | .error er, _ => .error er
        | _, .error er => .error er
    | .pair a b =>
        match eval orc fns fuel ρ p a, eval orc fns fuel ρ p b with
        | .ok va, .ok vb => .ok (.pair va vb)
        | .error er, _ => .error er
        | _, .error er => .error er
    | .fst a =>
        match eval orc fns fuel ρ p a with
        | .ok (.pair v _) => .ok v
        | .ok _ => .error .stuck
        | .error er => .error er
    | .snd a =>
        match eval orc fns fuel ρ p a with
        | .ok (.pair _ w) => .ok w
        | .ok _ => .error .stuck
        | .error er => .error er
    | .call site f a =>
        match eval orc fns fuel ρ p a with
        | .error er => .error er
        | .ok va =>
          match fns[f]? with
          | some body => eval orc fns fuel [(0, va)] (site :: p) body
          | none => .error .stuck
    | .opq f a =>
        match eval orc fns fuel ρ p a with
        | .error er => .error er
        | .ok va => .ok (orc f va)
    | .require a =>
        match eval orc fns fuel ρ p a with
        | .error er => .error er
        | .ok (.num v) => .ok (.num v)
        | .ok (.kn c ts) => if live (knForm ts) then .error .imprecise else .ok (.num c)
        | .ok (.pair _ _) => .error .stuck
    | .requireExact a =>
        match eval orc fns fuel ρ p a with
        | .error er => .error er
        | .ok (.num v) => .ok (.num v)
        | .ok (.kn c ts) => if ts.isEmpty then .ok (.num c) else .error .imprecise
        | .ok (.pair _ _) => .error .stuck

/-! ## 4. Static typing (the checker's view, instantiated per call path) -/

/-- Concatenation of static forms: unknown if either is. -/
def appF : Option LinF → Option LinF → Option LinF
  | some a, some b => some (a ++ b)
  | _, _ => none

/-- Scaling a static form: the coefficients are multiplied. -/
def scaleF (k : Int) (l : LinF) : LinF := l.map (fun e => (e.1, k * e.2))

/-- Residue of a product with a number: exact only when the Knightian side is
    statically term-free. -/
def nilF : Option LinF → Option LinF
  | some [] => some []
  | _ => none

/-- Residue of a product of two Knowledge values: exact only when both sides
    are statically free of Knightian terms. -/
def nil2 : Option LinF → Option LinF → Option LinF
  | some [], some [] => some []
  | _, _ => none

def tyAdd : Ty → Ty → Option Ty
  | .num, .num => some .num
  | .num, .kn a k f => some (.kn a k f)
  | .kn a k f, .num => some (.kn a k f)
  | .kn a k f, .kn a' k' f' => some (.kn (a.join a') (k.join k') (appF f f'))
  | _, _ => none

def tyScale (c : Int) : Ty → Option Ty
  | .num => some .num
  | .kn a k f => some (.kn a k (f.map (scaleF c)))
  | .pair _ _ => none

/-- Source-driven residue (2026-12-04). The residue of a bilinear node enters
    the A set unless all four input sets are provably empty: then no source can
    reach the product, no residue term is created at run time, and the product
    is exact. It enters the K set too unless both K sets are provably empty, in
    which case no Knightian term can reach the product and the residue is
    aleatory. The rule depends only on which sources reach the operands, never
    on the type's shape, so one source summary serves every instantiation of a
    generic (ADR-033 decision 10). The static Knightian form of a product is
    `some []` only when every Knightian side has a statically empty form;
    otherwise it is not tracked. -/
def tyMul (node : Nat) (p : List Nat) : Ty → Ty → Option Ty
  | .num, .num => some .num
  | .num, .kn a k f => some (.kn a k (nilF f))
  | .kn a k f, .num => some (.kn a k (nilF f))
  | .kn a k f, .kn a' k' f' =>
      if a = .known [] ∧ a' = .known [] ∧ k = .known [] ∧ k' = .known [] then
        some (.kn (.known []) (.known []) (some []))
      else
      let fr : SSet := .known [.fresh node p]
      some (.kn ((a.join a').join fr)
        (if k = .known [] ∧ k' = .known [] then k.join k' else (k.join k').join fr)
        (nil2 f f'))
  | _, _ => none

/-- The checker's `require` test: the Knightian set is empty, or the static
    form is tracked and not live. -/
def reqOK (k : SSet) (f : Option LinF) : Bool :=
  decide (k = .known []) || (match f with | some l => !live l | none => false)

def typeOf (fns : List Expr) :
    Nat → List (Nat × Ty) → List Nat → Expr → Option Ty
  | 0, _, _, _ => none
  | fuel + 1, Γ, p, e =>
    match e with
    | .lit _ => some .num
    | .knight n lo hi id =>
        if lo ≤ hi then
          some (.kn (.known []) (.known [id.src n]) (some [(id.src n, 1)]))
        else none
    | .gauss n _ => some (.kn (.known [.quantity n]) (.known []) (some []))
    | .var x => lookupE x Γ
    | .let_ x e1 b =>
        match typeOf fns fuel Γ p e1 with
        | none => none
        | some t => typeOf fns fuel ((x, t) :: Γ) p b
    | .add a b =>
        match typeOf fns fuel Γ p a, typeOf fns fuel Γ p b with
        | some ta, some tb => tyAdd ta tb
        | _, _ => none
    | .sub a b =>
        match typeOf fns fuel Γ p a, typeOf fns fuel Γ p b with
        | some ta, some tb =>
            match tyScale (-1) tb with
            | some tb' => tyAdd ta tb'
            | none => none
        | _, _ => none
    | .scale c a =>
        match typeOf fns fuel Γ p a with
        | some ta => tyScale c ta
        | none => none
    | .mulk node a b =>
        match typeOf fns fuel Γ p a, typeOf fns fuel Γ p b with
        | some ta, some tb => tyMul node p ta tb
        | _, _ => none
    | .pair a b =>
        match typeOf fns fuel Γ p a, typeOf fns fuel Γ p b with
        | some ta, some tb => some (.pair ta tb)
        | _, _ => none
    | .fst a =>
        match typeOf fns fuel Γ p a with
        | some (.pair t _) => some t
        | _ => none
    | .snd a =>
        match typeOf fns fuel Γ p a with
        | some (.pair _ u) => some u
        | _ => none
    | .call site f a =>
        match typeOf fns fuel Γ p a with
        | none => none
        | some ta =>
          match fns[f]? with
          | some body => typeOf fns fuel [(0, ta)] (site :: p) body
          | none => none
    | .opq _ a =>
        match typeOf fns fuel Γ p a with
        | none => none
        | some _ => some (.kn .unknown .unknown none)
    | .require a =>
        match typeOf fns fuel Γ p a with
        | some .num => some .num
        | some (.kn _ k f) => if reqOK k f then some .num else none
        | _ => none
    | .requireExact a =>
        match typeOf fns fuel Γ p a with
        | some .num => some .num
        | some (.kn (.known []) (.known []) _) => some .num
        | _ => none

/-! ## 5. The invariant -/

def terms : Val → List Term
  | .num _ => []
  | .kn _ ts => ts
  | .pair v w => terms v ++ terms w

/-- Each runtime term lies in the static set of its own kind, and a tracked
    static Knightian form `some l` is the runtime Knightian form. -/
def HasTy : Val → Ty → Prop
  | .num _, .num => True
  | .kn _ ts, .kn a k f =>
      (∀ t ∈ ts, inSet (if t.kn then k else a) t.src) ∧ (∀ l, f = some l → knForm ts = l)
  | .pair v w, .pair t u => HasTy v t ∧ HasTy w u
  | _, _ => False

theorem hasTy_kn_iff {c : Int} {ts : List Term} {a k : SSet} {f : Option LinF} :
    HasTy (.kn c ts) (.kn a k f) ↔
      ((∀ t ∈ ts, inSet (if t.kn then k else a) t.src) ∧ (∀ l, f = some l → knForm ts = l)) :=
  Iff.rfl

/-- Every named Knightian term of `v` carries bounds declared in `occ`. -/
def NamedOK (occ : List (Nat × Int × Int)) (v : Val) : Prop :=
  ∀ t ∈ terms v, t.kn = true → ∀ n, t.src.name? = some n → (n, t.lo, t.hi) ∈ occ

/-- E314 as a property of the program's declaration table. -/
def Consistent (occ : List (Nat × Int × Int)) : Prop :=
  ∀ n l h l' h', (n, l, h) ∈ occ → (n, l', h') ∈ occ → l = l' ∧ h = h'

inductive EnvRel (occ : List (Nat × Int × Int)) : List (Nat × Ty) → List (Nat × Val) → Prop
  | nil : EnvRel occ [] []
  | cons {Γ ρ x t v} : HasTy v t → NamedOK occ v → EnvRel occ Γ ρ →
      EnvRel occ ((x, t) :: Γ) ((x, v) :: ρ)

/-- An opaque call returns a Knowledge value built from fresh residues only. -/
def OrcOK (orc : Nat → Val → Val) : Prop :=
  ∀ f v, ∃ c ts, orc f v = .kn c ts ∧ ∀ t ∈ ts, ∃ nd q, t.src = .fresh nd q

/-! ## 6. Lemmas -/

/-! ### 6.1 The normal form -/

theorem coeffOf_append (s : Src) (l m : LinF) : coeffOf s (l ++ m) = coeffOf s l + coeffOf s m := by
  induction l with
  | nil => simp [coeffOf]
  | cons e r ih => simp [coeffOf, ih]; omega

theorem coeffOf_insertR (s : Src) (e : Src × Int) (acc : LinF) :
    coeffOf s (insertR e acc) = coeffOf s acc + (if e.1 = s then e.2 else 0) := by
  induction acc with
  | nil => simp [insertR, coeffOf]
  | cons e' r ih =>
    by_cases h : e'.1 = e.1
    · by_cases h2 : e.1 = s
      · have h3 : e'.1 = s := h.trans h2
        simp [insertR, coeffOf, h, h2, h3]; omega
      · have h3 : ¬ e'.1 = s := fun h3 => h2 (h.symm.trans h3)
        simp [insertR, coeffOf, h, h2, h3]
    · simp [insertR, coeffOf, h, ih]; omega

theorem insertR_rel (e : Src × Int) (he : e.1.releasing = true) (acc : LinF)
    (h : ∀ x ∈ acc, x.1.releasing = true) : ∀ x ∈ insertR e acc, x.1.releasing = true := by
  induction acc with
  | nil => intro x hx; simp [insertR] at hx; subst hx; exact he
  | cons e' r ih =>
    intro x hx
    by_cases hh : e'.1 = e.1
    · simp [insertR, hh] at hx
      rcases hx with hx | hx
      · subst hx; simpa [hh] using he
      · exact h x (by simp [hx])
    · simp [insertR, hh] at hx
      rcases hx with hx | hx
      · subst hx; exact h _ (by simp)
      · exact ih (fun y hy => h y (by simp [hy])) x hx

theorem foldl_coeff (s : Src) (l acc : LinF) :
    coeffOf s (l.foldl (fun a e => insertR e a) acc) = coeffOf s acc + coeffOf s l := by
  induction l generalizing acc with
  | nil => simp [coeffOf]
  | cons e r ih =>
    simp only [List.foldl_cons, ih, coeffOf_insertR, coeffOf]
    omega

theorem foldl_rel (l acc : LinF) (hl : ∀ x ∈ l, x.1.releasing = true)
    (ha : ∀ x ∈ acc, x.1.releasing = true) :
    ∀ x ∈ l.foldl (fun a e => insertR e a) acc, x.1.releasing = true := by
  induction l generalizing acc with
  | nil => simpa using ha
  | cons e r ih =>
    simp only [List.foldl_cons]
    exact ih _ (fun x hx => hl x (by simp [hx]))
      (insertR_rel e (hl e (by simp)) acc ha)

theorem coeffOf_filter_ne (s : Src) (m : LinF) :
    coeffOf s (m.filter (fun e => e.2 != 0)) = coeffOf s m := by
  induction m with
  | nil => simp [coeffOf]
  | cons e r ih =>
    by_cases h : e.2 = 0
    · simp [List.filter_cons, coeffOf, h, ih]
    · simp [List.filter_cons, coeffOf, h, ih]

theorem coeffOf_filter_rel (s : Src) (hs : s.releasing = true) (l : LinF) :
    coeffOf s (l.filter (fun e => e.1.releasing)) = coeffOf s l := by
  induction l with
  | nil => simp [coeffOf]
  | cons e r ih =>
    by_cases h : e.1.releasing = true
    · simp [List.filter_cons, coeffOf, h, ih]
    · have hne : ¬ e.1 = s := by
        intro h'; apply h; rw [h']; exact hs
      simp [List.filter_cons, coeffOf, h, hne, ih]

theorem coeffOf_filter_nonrel (s : Src) (hs : s.releasing = true) (l : LinF) :
    coeffOf s (l.filter (fun e => !e.1.releasing)) = 0 := by
  induction l with
  | nil => simp [coeffOf]
  | cons e r ih =>
    by_cases h : e.1.releasing = true
    · simp [List.filter_cons, h, ih]
    · have hne : ¬ e.1 = s := by
        intro h'; apply h; rw [h']; exact hs
      simp [List.filter_cons, coeffOf, h, hne, ih]

/-- (A1.6.1 normal form, i) For a releasing source, the coefficient of the
    source in the normal form is the sum over the form. -/
theorem normF_releasing_coeff (s : Src) (hs : s.releasing = true) (l : LinF) :
    coeffOf s (normF l) = coeffOf s l := by
  unfold normF
  rw [coeffOf_append, coeffOf_filter_nonrel s hs, coeffOf_filter_ne, foldl_coeff,
    coeffOf_filter_rel s hs]
  simp [coeffOf]

theorem filter_nil_of_all {α : Type} (p : α → Bool) (l : List α) (h : ∀ x ∈ l, p x = false) :
    l.filter p = [] := by
  induction l with
  | nil => rfl
  | cons x r ih =>
    have hx := h x (by simp)
    rw [List.filter_cons_of_neg (by rw [hx]; exact Bool.false_ne_true)]
    exact ih (fun y hy => h y (by simp [hy]))

theorem filter_idem {α : Type} (p : α → Bool) (l : List α) :
    (l.filter p).filter p = l.filter p := by
  induction l with
  | nil => rfl
  | cons x r ih =>
    cases hp : p x
    · simpa [List.filter_cons, hp] using ih
    · simp only [List.filter_cons, hp, if_true, List.filter_cons_of_pos]
      rw [ih]

/-- (A1.6.1 normal form, ii) The non-releasing entries are untouched: same
    entries, same order, none merged and none dropped. -/
theorem normF_nonreleasing (l : LinF) :
    (normF l).filter (fun e => !e.1.releasing) = l.filter (fun e => !e.1.releasing) := by
  unfold normF
  rw [List.filter_append]
  have h1 : (((l.filter (fun e => e.1.releasing)).foldl (fun acc e => insertR e acc) []).filter
      (fun e => e.2 != 0)).filter (fun e => !e.1.releasing) = [] := by
    apply filter_nil_of_all
    intro x hx
    rw [List.mem_filter] at hx
    have := foldl_rel (l.filter (fun e => e.1.releasing)) []
      (fun x hx => by simpa using (List.mem_filter.mp hx).2) (by simp) x hx.1
    simp [this]
  rw [h1, List.nil_append, filter_idem]

theorem live_iff (l : LinF) : live l = true ↔ ∃ e ∈ normF l, e.2 ≠ 0 := by
  unfold live
  rw [List.any_eq_true]
  simp

/-- A non-releasing entry with a non-zero coefficient survives the normal form
    and makes the form live: liveness never drops it. -/
theorem no_invented_cancellation (l : LinF) (e : Src × Int) (he : e ∈ l)
    (hr : e.1.releasing = false) (hc : e.2 ≠ 0) : e ∈ normF l ∧ live l = true := by
  have hm : e ∈ normF l := by
    unfold normF
    apply List.mem_append_right
    rw [List.mem_filter]
    exact ⟨he, by simp [hr]⟩
  exact ⟨hm, (live_iff l).mpr ⟨e, hm, hc⟩⟩

/-- Author keys (and fresh residues) never release: a form all of whose
    sources are non-releasing and one of whose coefficients is not 0 is live,
    hence refused by `require`. Stated for every list, so for every author name
    and key. -/
theorem author_never_releases (l : LinF) (hr : ∀ e ∈ l, e.1.releasing = false)
    (hc : ∃ e ∈ l, e.2 ≠ 0) : live l = true := by
  obtain ⟨e, he, hne⟩ := hc
  exact (no_invented_cancellation l e he (hr e he) hne).2

theorem live_nil : live [] = false := by simp [live, normF]

/-! ### 6.2 The Knightian form of a term list -/

theorem knForm_append (ts us : List Term) : knForm (ts ++ us) = knForm ts ++ knForm us := by
  simp [knForm, List.filter_append, List.map_append]

theorem knForm_map_scale (k : Int) (ts : List Term) :
    knForm (ts.map (Term.scale k)) = scaleF k (knForm ts) := by
  induction ts with
  | nil => simp [knForm, scaleF]
  | cons t r ih =>
    unfold knForm scaleF at *
    cases hk : t.kn <;> simp [List.filter_cons, Term.scale, hk] at ih ⊢ <;> exact ih

theorem knForm_nil_of_any (ts : List Term) (h : ts.any (·.kn) = false) : knForm ts = [] := by
  induction ts with
  | nil => rfl
  | cons t r ih =>
    simp only [List.any_cons, Bool.or_eq_false_iff] at h
    obtain ⟨h1, h2⟩ := h
    have := ih h2
    unfold knForm at this ⊢
    simp [List.filter_cons, h1, this]

theorem any_of_knForm_nil (ts : List Term) (h : knForm ts = []) : ts.any (·.kn) = false := by
  unfold knForm at h
  rw [Bool.eq_false_iff]
  intro hany
  obtain ⟨t, ht, hk⟩ := List.any_eq_true.mp hany
  have : t ∈ ts.filter (fun t => t.kn) := List.mem_filter.mpr ⟨ht, hk⟩
  have h' : ts.filter (fun t => t.kn) = [] := by
    cases hh : ts.filter (fun t => t.kn) with
    | nil => rfl
    | cons x r => rw [hh] at h; simp at h
  rw [h'] at this; cases this

/-- The residue of a product whose operands carry no Knightian term is
    aleatory. -/
theorem residue_kn_false (ts us : List Term) (h1 : knForm ts = []) (h2 : knForm us = []) :
    (ts ++ us).any (·.kn) = false := by
  have a1 := any_of_knForm_nil ts h1
  have a2 := any_of_knForm_nil us h2
  simp [List.any_append, a1, a2]

theorem nilF_eq {f : Option LinF} {l : LinF} (h : nilF f = some l) : f = some [] ∧ l = [] := by
  cases f with
  | none => simp [nilF] at h
  | some m =>
    cases m with
    | nil => simp [nilF] at h; exact ⟨rfl, h⟩
    | cons _ _ => simp [nilF] at h

theorem nil2_eq {f f' : Option LinF} {l : LinF} (h : nil2 f f' = some l) :
    f = some [] ∧ f' = some [] ∧ l = [] := by
  cases f with
  | none => simp [nil2] at h
  | some m =>
    cases f' with
    | none => cases m <;> simp [nil2] at h
    | some m' =>
      cases m with
      | cons _ _ => simp [nil2] at h
      | nil =>
        cases m' with
        | cons _ _ => simp [nil2] at h
        | nil => simp [nil2] at h; exact ⟨rfl, rfl, h⟩

/-! ### 6.3 Evaluation lemmas -/

theorem lookup_rel {occ : List (Nat × Int × Int)} {Γ : List (Nat × Ty)} {ρ : List (Nat × Val)}
    (h : EnvRel occ Γ ρ) (x : Nat) (t : Ty) (ht : lookupE x Γ = some t) :
    ∃ v, lookupE x ρ = some v ∧ HasTy v t ∧ NamedOK occ v := by
  induction h with
  | nil => simp [lookupE] at ht
  | @cons Γ ρ y t' v hv hn _ ih =>
    by_cases hxy : x = y
    · subst hxy
      simp [lookupE] at ht
      subst ht
      exact ⟨v, by simp [lookupE], hv, hn⟩
    · simp [lookupE, hxy] at ht ⊢
      exact ih ht

theorem conflict_false {occ : List (Nat × Int × Int)} (hc : Consistent occ) (ts : List Term)
    (hn : ∀ t ∈ ts, t.kn = true → ∀ n, t.src.name? = some n → (n, t.lo, t.hi) ∈ occ) :
    conflict ts = false := by
  unfold conflict
  rw [Bool.eq_false_iff]
  intro h
  rw [List.any_eq_true] at h
  obtain ⟨t, ht, h⟩ := h
  rw [List.any_eq_true] at h
  obtain ⟨u, hu, h⟩ := h
  unfold clash at h
  cases hts : t.src.name? with
  | none => simp [hts] at h
  | some n =>
    cases hus : u.src.name? with
    | none => simp [hts, hus] at h
    | some m =>
      simp [hts, hus] at h
      obtain ⟨⟨⟨htk, huk⟩, hnm⟩, hb⟩ := h
      subst hnm
      have h1 := hn t ht htk n hts
      have h2 := hn u hu huk n hus
      obtain ⟨hl, hh⟩ := hc n _ _ _ _ h1 h2
      cases hb with
      | inl hb => exact hb hl
      | inr hb => exact hb hh

theorem mkKn_ok {occ : List (Nat × Int × Int)} (hc : Consistent occ) (c : Int) (ts : List Term)
    (hn : ∀ t ∈ ts, t.kn = true → ∀ n, t.src.name? = some n → (n, t.lo, t.hi) ∈ occ) :
    mkKn c ts = .ok (.kn c ts) := by
  unfold mkKn
  rw [conflict_false hc ts hn]
  rfl

theorem named_map_scale {occ : List (Nat × Int × Int)} {ts : List Term} (k : Int)
    (h : ∀ t ∈ ts, t.kn = true → ∀ n, t.src.name? = some n → (n, t.lo, t.hi) ∈ occ) :
    ∀ t ∈ ts.map (Term.scale k), t.kn = true → ∀ n, t.src.name? = some n →
      (n, t.lo, t.hi) ∈ occ := by
  intro t ht hk n hs
  rw [List.mem_map] at ht
  obtain ⟨u, hu, rfl⟩ := ht
  exact h u hu hk n hs

theorem inset_map_scale {ts : List Term} {a k : SSet} (s : Int)
    (h : ∀ t ∈ ts, inSet (if t.kn then k else a) t.src) :
    ∀ t ∈ ts.map (Term.scale s), inSet (if t.kn then k else a) t.src := by
  intro t ht
  rw [List.mem_map] at ht
  obtain ⟨u, hu, rfl⟩ := ht
  exact h u hu

/-- Monotonicity of the kind-indexed membership in both sets. -/
theorem inset_mono {t : Term} {a k a' k' : SSet}
    (ha : ∀ s, inSet a s → inSet a' s) (hk : ∀ s, inSet k s → inSet k' s)
    (h : inSet (if t.kn then k else a) t.src) : inSet (if t.kn then k' else a') t.src := by
  cases hb : t.kn <;> simp [hb] at h ⊢
  · exact ha _ h
  · exact hk _ h

theorem scaleV_ok {occ : List (Nat × Int × Int)} {v : Val} {t t' : Ty} (k : Int)
    (hv : HasTy v t) (hn : NamedOK occ v) (ht : tyScale k t = some t') :
    ∃ v', scaleV k v = .ok v' ∧ HasTy v' t' ∧ NamedOK occ v' := by
  cases v with
  | num a =>
    cases t with
    | num =>
      simp [tyScale] at ht; subst ht
      exact ⟨_, rfl, trivial, by intro t ht; simp [terms] at ht⟩
    | kn _ _ _ => exact absurd hv (by simp [HasTy])
    | pair _ _ => exact absurd hv (by simp [HasTy])
  | kn c ts =>
    cases t with
    | num => exact absurd hv (by simp [HasTy])
    | kn a kk f =>
      simp [tyScale] at ht; subst ht
      obtain ⟨hv1, hv2⟩ := hasTy_kn_iff.mp hv
      refine ⟨_, rfl, hasTy_kn_iff.mpr ⟨inset_map_scale k hv1, ?_⟩, named_map_scale k hn⟩
      intro l hl
      cases f with
      | none => simp at hl
      | some l0 =>
        simp at hl; subst hl
        rw [knForm_map_scale, hv2 l0 rfl]
    | pair _ _ => exact absurd hv (by simp [HasTy])
  | pair _ _ =>
    cases t with
    | pair _ _ => simp [tyScale] at ht
    | num => exact absurd hv (by simp [HasTy])
    | kn _ _ _ => exact absurd hv (by simp [HasTy])

theorem addV_ok {occ : List (Nat × Int × Int)} (hc : Consistent occ) {va vb : Val} {ta tb t : Ty}
    (ha : HasTy va ta) (hna : NamedOK occ va)
    (hb : HasTy vb tb) (hnb : NamedOK occ vb) (ht : tyAdd ta tb = some t) :
    ∃ v, addV va vb = .ok v ∧ HasTy v t ∧ NamedOK occ v := by
  cases va with
  | pair _ _ =>
    cases ta with
    | pair _ _ => cases tb <;> simp [tyAdd] at ht
    | num => exact absurd ha (by simp [HasTy])
    | kn _ _ _ => exact absurd ha (by simp [HasTy])
  | num x =>
    cases ta with
    | kn _ _ _ => exact absurd ha (by simp [HasTy])
    | pair _ _ => exact absurd ha (by simp [HasTy])
    | num =>
      cases vb with
      | num y =>
        cases tb with
        | num =>
          simp [tyAdd] at ht; subst ht
          exact ⟨_, rfl, trivial, by intro t ht; simp [terms] at ht⟩
        | kn _ _ _ => exact absurd hb (by simp [HasTy])
        | pair _ _ => exact absurd hb (by simp [HasTy])
      | kn d us =>
        cases tb with
        | kn a k f =>
          simp [tyAdd] at ht; subst ht
          exact ⟨_, rfl, hb, hnb⟩
        | num => exact absurd hb (by simp [HasTy])
        | pair _ _ => exact absurd hb (by simp [HasTy])
      | pair _ _ =>
        cases tb with
        | pair _ _ => simp [tyAdd] at ht
        | num => exact absurd hb (by simp [HasTy])
        | kn _ _ _ => exact absurd hb (by simp [HasTy])
  | kn c ts =>
    cases ta with
    | num => exact absurd ha (by simp [HasTy])
    | pair _ _ => exact absurd ha (by simp [HasTy])
    | kn a k f =>
      cases vb with
      | num y =>
        cases tb with
        | num =>
          simp [tyAdd] at ht; subst ht
          exact ⟨_, rfl, ha, hna⟩
        | kn _ _ _ => exact absurd hb (by simp [HasTy])
        | pair _ _ => exact absurd hb (by simp [HasTy])
      | pair _ _ =>
        cases tb with
        | pair _ _ => simp [tyAdd] at ht
        | num => exact absurd hb (by simp [HasTy])
        | kn _ _ _ => exact absurd hb (by simp [HasTy])
      | kn d us =>
        cases tb with
        | num => exact absurd hb (by simp [HasTy])
        | pair _ _ => exact absurd hb (by simp [HasTy])
        | kn a' k' f' =>
          simp [tyAdd] at ht; subst ht
          obtain ⟨ha1, ha2⟩ := hasTy_kn_iff.mp ha
          obtain ⟨hb1, hb2⟩ := hasTy_kn_iff.mp hb
          have hn : ∀ t ∈ ts ++ us, t.kn = true → ∀ n, t.src.name? = some n →
              (n, t.lo, t.hi) ∈ occ := by
            intro t ht hk n hs
            rcases List.mem_append.mp ht with h | h
            · exact hna t h hk n hs
            · exact hnb t h hk n hs
          refine ⟨.kn (c + d) (ts ++ us), mkKn_ok hc _ _ hn, hasTy_kn_iff.mpr ⟨?_, ?_⟩, hn⟩
          · intro t ht
            rcases List.mem_append.mp ht with h | h
            · exact inset_mono (fun _ => inSet_join_l) (fun _ => inSet_join_l) (ha1 t h)
            · exact inset_mono (fun _ => inSet_join_r) (fun _ => inSet_join_r) (hb1 t h)
          · intro l hl
            cases f with
            | none => simp [appF] at hl
            | some l1 =>
              cases f' with
              | none => simp [appF] at hl
              | some l2 =>
                simp [appF] at hl; subst hl
                rw [knForm_append, ha2 l1 rfl, hb2 l2 rfl]

/-- No Knightian term can live in a Knowledge value whose K set is `known []`. -/
theorem no_kn_of_empty {c : Int} {ts : List Term} {a : SSet} {f : Option LinF}
    (h : HasTy (.kn c ts) (.kn a (.known []) f)) : ts.any (·.kn) = false := by
  rw [Bool.eq_false_iff]
  intro hany
  rw [List.any_eq_true] at hany
  obtain ⟨t, ht, hk⟩ := hany
  have := (hasTy_kn_iff.mp h).1 t ht
  simp [hk, inSet] at this

/-- A Knowledge value typed with two empty static sets carries no term. -/
theorem nil_of_hasTy_empty {c : Int} {ts : List Term} {f : Option LinF}
    (h : HasTy (.kn c ts) (.kn (.known []) (.known []) f)) : ts = [] := by
  cases ts with
  | nil => rfl
  | cons t ts =>
    exfalso
    have := (hasTy_kn_iff.mp h).1 t (List.mem_cons_self ..)
    cases t.kn <;> simp [inSet] at this

theorem mulV_ok {occ : List (Nat × Int × Int)} (hc : Consistent occ) (node : Nat) (p : List Nat)
    {va vb : Val} {ta tb t : Ty}
    (ha : HasTy va ta) (hna : NamedOK occ va)
    (hb : HasTy vb tb) (hnb : NamedOK occ vb) (ht : tyMul node p ta tb = some t) :
    ∃ v, mulV node p va vb = .ok v ∧ HasTy v t ∧ NamedOK occ v := by
  cases va with
  | pair _ _ =>
    cases ta with
    | pair _ _ => cases tb <;> simp [tyMul] at ht
    | num => exact absurd ha (by simp [HasTy])
    | kn _ _ _ => exact absurd ha (by simp [HasTy])
  | num x =>
    cases ta with
    | kn _ _ _ => exact absurd ha (by simp [HasTy])
    | pair _ _ => exact absurd ha (by simp [HasTy])
    | num =>
      cases vb with
      | num y =>
        cases tb with
        | num =>
          simp [tyMul] at ht; subst ht
          exact ⟨_, rfl, trivial, by intro t ht; simp [terms] at ht⟩
        | kn _ _ _ => exact absurd hb (by simp [HasTy])
        | pair _ _ => exact absurd hb (by simp [HasTy])
      | kn d us =>
        cases tb with
        | kn a k f =>
          simp [tyMul] at ht; subst ht
          obtain ⟨hb1, hb2⟩ := hasTy_kn_iff.mp hb
          refine ⟨_, rfl, hasTy_kn_iff.mpr ⟨inset_map_scale x hb1, ?_⟩, named_map_scale x hnb⟩
          intro l hl
          obtain ⟨hf, hl0⟩ := nilF_eq hl
          subst hl0
          rw [knForm_map_scale, hb2 [] hf]; rfl
        | num => exact absurd hb (by simp [HasTy])
        | pair _ _ => exact absurd hb (by simp [HasTy])
      | pair _ _ =>
        cases tb with
        | pair _ _ => simp [tyMul] at ht
        | num => exact absurd hb (by simp [HasTy])
        | kn _ _ _ => exact absurd hb (by simp [HasTy])
  | kn c ts =>
    cases ta with
    | num => exact absurd ha (by simp [HasTy])
    | pair _ _ => exact absurd ha (by simp [HasTy])
    | kn a k f =>
      cases vb with
      | num y =>
        cases tb with
        | num =>
          simp [tyMul] at ht; subst ht
          obtain ⟨ha1, ha2⟩ := hasTy_kn_iff.mp ha
          refine ⟨_, rfl, hasTy_kn_iff.mpr ⟨inset_map_scale y ha1, ?_⟩, named_map_scale y hna⟩
          intro l hl
          obtain ⟨hf, hl0⟩ := nilF_eq hl
          subst hl0
          rw [knForm_map_scale, ha2 [] hf]; rfl
        | kn _ _ _ => exact absurd hb (by simp [HasTy])
        | pair _ _ => exact absurd hb (by simp [HasTy])
      | pair _ _ =>
        cases tb with
        | pair _ _ => simp [tyMul] at ht
        | num => exact absurd hb (by simp [HasTy])
        | kn _ _ _ => exact absurd hb (by simp [HasTy])
      | kn d us =>
        cases tb with
        | num => exact absurd hb (by simp [HasTy])
        | pair _ _ => exact absurd hb (by simp [HasTy])
        | kn a' k' f' =>
          obtain ⟨ha1, ha2⟩ := hasTy_kn_iff.mp ha
          obtain ⟨hb1, hb2⟩ := hasTy_kn_iff.mp hb
          by_cases hall : a = .known [] ∧ a' = .known [] ∧ k = .known [] ∧ k' = .known []
          · obtain ⟨h1, h2, h3, h4⟩ := hall
            subst h1; subst h2; subst h3; subst h4
            have e1 := nil_of_hasTy_empty ha
            have e2 := nil_of_hasTy_empty hb
            subst e1; subst e2
            simp [tyMul] at ht
            subst ht
            refine ⟨.kn (c * d) [], by simp [mulV], hasTy_kn_iff.mpr ⟨?_, ?_⟩, ?_⟩
            · intro t ht; simp at ht
            · intro l hl; simp at hl; subst hl; rfl
            · intro t ht; simp [terms] at ht
          rw [tyMul, if_neg hall, Option.some.injEq] at ht
          subst ht
          by_cases hnil : ts = [] ∧ us = []
          · obtain ⟨e1, e2⟩ := hnil
            subst e1; subst e2
            -- both forms are empty, so the (untracked or empty) static form is
            -- `nil2` of two `[]`-forms
            refine ⟨.kn (c * d) [], by simp [mulV], hasTy_kn_iff.mpr ⟨?_, ?_⟩, ?_⟩
            · intro t ht; simp at ht
            · intro l hl
              obtain ⟨_, _, hl0⟩ := nil2_eq hl
              subst hl0; rfl
            · intro t ht; simp [terms] at ht
          let r := rad ts * rad us
          let fr : Term := { src := .fresh node p, lo := -r, hi := r, c := 1,
                             kn := (ts ++ us).any (·.kn) }
          have hn : ∀ t ∈ ts.map (Term.scale d) ++ us.map (Term.scale c) ++ [fr],
              t.kn = true → ∀ n, t.src.name? = some n → (n, t.lo, t.hi) ∈ occ := by
            intro t ht hk n hs
            rcases List.mem_append.mp ht with h | h
            · rcases List.mem_append.mp h with h | h
              · exact named_map_scale d hna t h hk n hs
              · exact named_map_scale c hnb t h hk n hs
            · simp at h
              subst h
              simp [fr, Src.name?] at hs
          rw [mulV, if_neg hnil]
          refine ⟨_, mkKn_ok hc _ _ hn, hasTy_kn_iff.mpr ⟨?_, ?_⟩, hn⟩
          · -- Both K sets of the product dominate k and k'.
            have hKl : ∀ s, inSet k s → inSet (if k = .known [] ∧ k' = .known [] then k.join k'
                else (k.join k').join (.known [.fresh node p])) s := by
              intro s hs
              split
              · exact inSet_join_l hs
              · exact inSet_join_l (inSet_join_l hs)
            have hKr : ∀ s, inSet k' s → inSet (if k = .known [] ∧ k' = .known [] then k.join k'
                else (k.join k').join (.known [.fresh node p])) s := by
              intro s hs
              split
              · exact inSet_join_r hs
              · exact inSet_join_l (inSet_join_r hs)
            intro t ht
            rcases List.mem_append.mp ht with h | h
            · rcases List.mem_append.mp h with h | h
              · exact inset_mono (fun _ hs => inSet_join_l (inSet_join_l hs)) hKl
                  (inset_map_scale d ha1 t h)
              · exact inset_mono (fun _ hs => inSet_join_l (inSet_join_r hs)) hKr
                  (inset_map_scale c hb1 t h)
            · simp at h
              subst h
              have hfr : inSet (SSet.known [Src.fresh node p]) (Src.fresh node p) := by
                simp [inSet]
              dsimp only
              by_cases hkind : ((ts.any fun x => x.kn) || us.any fun x => x.kn) = true
              · rw [if_pos hkind]
                by_cases hboth : k = .known [] ∧ k' = .known []
                · exfalso
                  obtain ⟨hk1, hk2⟩ := hboth
                  subst hk1; subst hk2
                  have e1 := no_kn_of_empty ha
                  have e2 := no_kn_of_empty hb
                  rw [e1, e2] at hkind
                  simp at hkind
                · rw [if_neg hboth]; exact inSet_join_r hfr
              · rw [if_neg hkind]; exact inSet_join_r hfr
          · -- the residue form: tracked only when both sides are Knightian-free
            intro l hl
            obtain ⟨hf1, hf2, hl0⟩ := nil2_eq hl
            subst hl0
            have k1 := ha2 [] hf1
            have k2 := hb2 [] hf2
            have hres := residue_kn_false ts us k1 k2
            rw [knForm_append, knForm_append, knForm_map_scale, knForm_map_scale, k1, k2]
            simp [knForm, scaleF, fr, hres]

theorem hasTy_kn_any {c : Int} {ts : List Term} {a : SSet} {k : SSet} {f : Option LinF}
    (h : HasTy (.kn c ts) (.kn a k f)) (hk : k = .known []) : ts.any (·.kn) = false := by
  subst hk; exact no_kn_of_empty h

/-- The checker's `require` test is sound for the runtime form. -/
theorem reqOK_live {c : Int} {ts : List Term} {a k : SSet} {f : Option LinF}
    (h : HasTy (.kn c ts) (.kn a k f)) (hr : reqOK k f = true) : live (knForm ts) = false := by
  unfold reqOK at hr
  rw [Bool.or_eq_true] at hr
  rcases hr with hk | hf
  · have hk' : k = .known [] := of_decide_eq_true hk
    have := knForm_nil_of_any ts (hasTy_kn_any h hk')
    rw [this]; exact live_nil
  · cases f with
    | none => simp at hf
    | some l =>
      simp at hf
      rw [(hasTy_kn_iff.mp h).2 l rfl]
      simpa using hf

/-! ## 7. Theorems (a) and (b) -/

/-- Soundness of SC typing for this fragment.

    If the checker types `e` (under an environment whose values have their
    types), then evaluation either runs out of fuel or returns a value that has
    the inferred type, including the equality of the static Knightian form with
    the runtime Knightian form whenever the static form is tracked. In
    particular it is never `stuck` (theorem a), never `imprecise` (the E230
    refusals at `require`/`requireExact` are sound) and never `conflict` (the
    E314 refusal of inconsistent named bounds is sound). -/
theorem sc_sound (orc : Nat → Val → Val) (hOrc : OrcOK orc)
    (fns : List Expr) (occ : List (Nat × Int × Int)) (hc : Consistent occ)
    (hfns : ∀ body ∈ fns, ∀ k ∈ knights body, k ∈ occ) :
    ∀ fuel Γ ρ p e t, EnvRel occ Γ ρ → (∀ k ∈ knights e, k ∈ occ) →
      typeOf fns fuel Γ p e = some t →
      (eval orc fns fuel ρ p e = .error .fuel ∨
        ∃ v, eval orc fns fuel ρ p e = .ok v ∧ HasTy v t ∧ NamedOK occ v) := by
  intro fuel
  induction fuel with
  | zero => intro Γ ρ p e t _ _ ht; simp [typeOf] at ht
  | succ fuel ih =>
    intro Γ ρ p e t hΓ hk ht
    cases e with
    | lit v =>
      simp [typeOf] at ht; subst ht
      exact Or.inr ⟨.num v, by simp [eval], trivial, by intro t ht; simp [terms] at ht⟩
    | knight n lo hi id =>
      simp only [typeOf] at ht
      by_cases hle : lo ≤ hi
      · simp [hle] at ht; subst ht
        refine Or.inr ⟨.kn 0 [{ src := id.src n, lo := lo, hi := hi, c := 1, kn := true }],
          by simp [eval, hle], hasTy_kn_iff.mpr ⟨?_, ?_⟩, ?_⟩
        · intro t ht; simp at ht; subst ht; simp [inSet]
        · intro l hl; simp at hl; subst hl; simp [knForm]
        · intro t ht _ n' hs
          simp [terms] at ht; subst ht
          cases id <;> simp [Ident.src, Src.name?] at hs <;>
            (subst hs; exact hk _ (by simp [knights]))
      · simp [hle] at ht
    | gauss n sd =>
      simp [typeOf] at ht; subst ht
      refine Or.inr ⟨.kn 0 [{ src := .quantity n, lo := -sd, hi := sd, c := 1, kn := false }],
        by simp [eval], hasTy_kn_iff.mpr ⟨?_, ?_⟩, ?_⟩
      · intro t ht; simp at ht; subst ht; simp [inSet]
      · intro l hl; simp at hl; subst hl; simp [knForm]
      · intro t ht hkn; simp [terms] at ht; subst ht; simp at hkn
    | var x =>
      simp only [typeOf] at ht
      obtain ⟨v, hv, hty, hn⟩ := lookup_rel hΓ x t ht
      exact Or.inr ⟨v, by simp [eval, hv], hty, hn⟩
    | let_ x e1 b =>
      simp only [typeOf] at ht
      cases h1 : typeOf fns fuel Γ p e1 with
      | none => simp [h1] at ht
      | some t1 =>
        simp only [h1] at ht
        have hk1 : ∀ k ∈ knights e1, k ∈ occ := fun k h => hk k (by simp [knights, h])
        have hkb : ∀ k ∈ knights b, k ∈ occ := fun k h => hk k (by simp [knights, h])
        rcases ih Γ ρ p e1 t1 hΓ hk1 h1 with he | ⟨v1, he, hv1, hn1⟩
        · exact Or.inl (by simp [eval, he])
        · have := ih ((x, t1) :: Γ) ((x, v1) :: ρ) p b t (EnvRel.cons hv1 hn1 hΓ) hkb ht
          simpa [eval, he] using this
    | add a b =>
      simp only [typeOf] at ht
      have hka : ∀ k ∈ knights a, k ∈ occ := fun k h => hk k (by simp [knights, h])
      have hkb : ∀ k ∈ knights b, k ∈ occ := fun k h => hk k (by simp [knights, h])
      cases h1 : typeOf fns fuel Γ p a with
      | none => simp [h1] at ht
      | some ta =>
        cases h2 : typeOf fns fuel Γ p b with
        | none => simp [h1, h2] at ht
        | some tb =>
          simp only [h1, h2] at ht
          rcases ih Γ ρ p a ta hΓ hka h1 with ea | ⟨va, ea, hva, hna⟩
          · exact Or.inl (by simp [eval, ea])
          · rcases ih Γ ρ p b tb hΓ hkb h2 with eb | ⟨vb, eb, hvb, hnb⟩
            · exact Or.inl (by simp [eval, ea, eb])
            · obtain ⟨v, hv, hty, hn⟩ := addV_ok hc hva hna hvb hnb ht
              have he : eval orc fns (fuel + 1) ρ p (.add a b) = .ok v := by
                simp [eval, ea, eb, hv]
              exact Or.inr ⟨v, he, hty, hn⟩
    | sub a b =>
      simp only [typeOf] at ht
      have hka : ∀ k ∈ knights a, k ∈ occ := fun k h => hk k (by simp [knights, h])
      have hkb : ∀ k ∈ knights b, k ∈ occ := fun k h => hk k (by simp [knights, h])
      cases h1 : typeOf fns fuel Γ p a with
      | none => simp [h1] at ht
      | some ta =>
        cases h2 : typeOf fns fuel Γ p b with
        | none => simp [h1, h2] at ht
        | some tb =>
          simp only [h1, h2] at ht
          cases h3 : tyScale (-1) tb with
          | none => simp [h3] at ht
          | some tb' =>
            simp only [h3] at ht
            rcases ih Γ ρ p a ta hΓ hka h1 with ea | ⟨va, ea, hva, hna⟩
            · exact Or.inl (by simp [eval, ea])
            · rcases ih Γ ρ p b tb hΓ hkb h2 with eb | ⟨vb, eb, hvb, hnb⟩
              · exact Or.inl (by simp [eval, ea, eb])
              · obtain ⟨nb, hnbv, hnbt, hnbn⟩ := scaleV_ok (occ := occ) (-1) hvb hnb h3
                obtain ⟨v, hv, hty, hn⟩ := addV_ok hc hva hna hnbt hnbn ht
                have he : eval orc fns (fuel + 1) ρ p (.sub a b) = .ok v := by
                  simp [eval, ea, eb, hnbv, hv]
                exact Or.inr ⟨v, he, hty, hn⟩
    | scale k a =>
      simp only [typeOf] at ht
      have hka : ∀ k ∈ knights a, k ∈ occ := fun k' h => hk k' (by simp [knights, h])
      cases h1 : typeOf fns fuel Γ p a with
      | none => simp [h1] at ht
      | some ta =>
        simp only [h1] at ht
        rcases ih Γ ρ p a ta hΓ hka h1 with ea | ⟨va, ea, hva, hna⟩
        · exact Or.inl (by simp [eval, ea])
        · obtain ⟨v, hv, hty, hn⟩ := scaleV_ok (occ := occ) k hva hna ht
          exact Or.inr ⟨v, by simp [eval, ea, hv], hty, hn⟩
    | mulk node a b =>
      simp only [typeOf] at ht
      have hka : ∀ k ∈ knights a, k ∈ occ := fun k h => hk k (by simp [knights, h])
      have hkb : ∀ k ∈ knights b, k ∈ occ := fun k h => hk k (by simp [knights, h])
      cases h1 : typeOf fns fuel Γ p a with
      | none => simp [h1] at ht
      | some ta =>
        cases h2 : typeOf fns fuel Γ p b with
        | none => simp [h1, h2] at ht
        | some tb =>
          simp only [h1, h2] at ht
          rcases ih Γ ρ p a ta hΓ hka h1 with ea | ⟨va, ea, hva, hna⟩
          · exact Or.inl (by simp [eval, ea])
          · rcases ih Γ ρ p b tb hΓ hkb h2 with eb | ⟨vb, eb, hvb, hnb⟩
            · exact Or.inl (by simp [eval, ea, eb])
            · obtain ⟨v, hv, hty, hn⟩ := mulV_ok hc node p hva hna hvb hnb ht
              exact Or.inr ⟨v, by simp [eval, ea, eb, hv], hty, hn⟩
    | pair a b =>
      simp only [typeOf] at ht
      have hka : ∀ k ∈ knights a, k ∈ occ := fun k h => hk k (by simp [knights, h])
      have hkb : ∀ k ∈ knights b, k ∈ occ := fun k h => hk k (by simp [knights, h])
      cases h1 : typeOf fns fuel Γ p a with
      | none => simp [h1] at ht
      | some ta =>
        cases h2 : typeOf fns fuel Γ p b with
        | none => simp [h1, h2] at ht
        | some tb =>
          simp [h1, h2] at ht; subst ht
          rcases ih Γ ρ p a ta hΓ hka h1 with ea | ⟨va, ea, hva, hna⟩
          · exact Or.inl (by simp [eval, ea])
          · rcases ih Γ ρ p b tb hΓ hkb h2 with eb | ⟨vb, eb, hvb, hnb⟩
            · exact Or.inl (by simp [eval, ea, eb])
            · refine Or.inr ⟨.pair va vb, by simp [eval, ea, eb], ⟨hva, hvb⟩, ?_⟩
              intro t ht
              simp only [terms] at ht
              rcases List.mem_append.mp ht with h | h
              · exact hna t h
              · exact hnb t h
    | fst a =>
      simp only [typeOf] at ht
      have hka : ∀ k ∈ knights a, k ∈ occ := fun k h => hk k (by simp [knights, h])
      cases h1 : typeOf fns fuel Γ p a with
      | none => simp [h1] at ht
      | some ta =>
        cases ta with
        | num => simp [h1] at ht
        | kn _ _ _ => simp [h1] at ht
        | pair t1 t2 =>
          simp [h1] at ht; subst ht
          rcases ih Γ ρ p a _ hΓ hka h1 with ea | ⟨va, ea, hva, hna⟩
          · exact Or.inl (by simp [eval, ea])
          · cases va with
            | pair v w =>
              refine Or.inr ⟨v, by simp [eval, ea], hva.1, ?_⟩
              intro t ht; exact hna t (by simp [terms, ht])
            | num _ => exact absurd hva (by simp [HasTy])
            | kn _ _ => exact absurd hva (by simp [HasTy])
    | snd a =>
      simp only [typeOf] at ht
      have hka : ∀ k ∈ knights a, k ∈ occ := fun k h => hk k (by simp [knights, h])
      cases h1 : typeOf fns fuel Γ p a with
      | none => simp [h1] at ht
      | some ta =>
        cases ta with
        | num => simp [h1] at ht
        | kn _ _ _ => simp [h1] at ht
        | pair t1 t2 =>
          simp [h1] at ht; subst ht
          rcases ih Γ ρ p a _ hΓ hka h1 with ea | ⟨va, ea, hva, hna⟩
          · exact Or.inl (by simp [eval, ea])
          · cases va with
            | pair v w =>
              refine Or.inr ⟨w, by simp [eval, ea], hva.2, ?_⟩
              intro t ht; exact hna t (by simp [terms, ht])
            | num _ => exact absurd hva (by simp [HasTy])
            | kn _ _ => exact absurd hva (by simp [HasTy])
    | call site f a =>
      simp only [typeOf] at ht
      have hka : ∀ k ∈ knights a, k ∈ occ := fun k h => hk k (by simp [knights, h])
      cases h1 : typeOf fns fuel Γ p a with
      | none => simp [h1] at ht
      | some ta =>
        simp only [h1] at ht
        cases hf : fns[f]? with
        | none => simp [hf] at ht
        | some body =>
          simp only [hf] at ht
          have hkbody : ∀ k ∈ knights body, k ∈ occ :=
            hfns body (List.mem_of_getElem? hf)
          rcases ih Γ ρ p a ta hΓ hka h1 with ea | ⟨va, ea, hva, hna⟩
          · exact Or.inl (by simp [eval, ea])
          · have := ih [(0, ta)] [(0, va)] (site :: p) body t
              (EnvRel.cons hva hna EnvRel.nil) hkbody ht
            simpa [eval, ea, hf] using this
    | opq f a =>
      simp only [typeOf] at ht
      have hka : ∀ k ∈ knights a, k ∈ occ := fun k h => hk k (by simp [knights, h])
      cases h1 : typeOf fns fuel Γ p a with
      | none => simp [h1] at ht
      | some ta =>
        simp [h1] at ht; subst ht
        rcases ih Γ ρ p a ta hΓ hka h1 with ea | ⟨va, ea, _, _⟩
        · exact Or.inl (by simp [eval, ea])
        · obtain ⟨c, ts, horc, hfr⟩ := hOrc f va
          refine Or.inr ⟨orc f va, by simp [eval, ea], ?_, ?_⟩
          · rw [horc]
            refine hasTy_kn_iff.mpr ⟨?_, ?_⟩
            · intro t _; cases t.kn <;> simp [inSet]
            · intro l hl; simp at hl
          · intro t ht _ n hs
            rw [horc] at ht
            obtain ⟨nd, q, hq⟩ := hfr t ht
            rw [hq] at hs; simp [Src.name?] at hs
    | require a =>
      simp only [typeOf] at ht
      have hka : ∀ k ∈ knights a, k ∈ occ := fun k h => hk k (by simp [knights, h])
      cases h1 : typeOf fns fuel Γ p a with
      | none => simp [h1] at ht
      | some ta =>
        rcases ih Γ ρ p a ta hΓ hka h1 with ea | ⟨va, ea, hva, hna⟩
        · exact Or.inl (by simp [eval, ea])
        · have hnum : ∀ v, (∀ t ∈ terms (.num v), t.kn = true → ∀ n, t.src.name? = some n →
              (n, t.lo, t.hi) ∈ occ) := by intro v t ht; simp [terms] at ht
          cases ta with
          | num =>
            simp [h1] at ht; subst ht
            cases va with
            | num v => exact Or.inr ⟨.num v, by simp [eval, ea], trivial, hnum v⟩
            | kn _ _ => exact absurd hva (by simp [HasTy])
            | pair _ _ => exact absurd hva (by simp [HasTy])
          | pair _ _ => simp [h1] at ht
          | kn aa k f =>
            by_cases hr : reqOK k f = true
            · simp [h1, hr] at ht; subst ht
              cases va with
              | num v => exact absurd hva (by simp [HasTy])
              | pair _ _ => exact absurd hva (by simp [HasTy])
              | kn c ts =>
                have hl := reqOK_live hva hr
                exact Or.inr ⟨.num c, by simp [eval, ea, hl], trivial, hnum c⟩
            · simp [h1, hr] at ht
    | requireExact a =>
      simp only [typeOf] at ht
      have hka : ∀ k ∈ knights a, k ∈ occ := fun k h => hk k (by simp [knights, h])
      cases h1 : typeOf fns fuel Γ p a with
      | none => simp [h1] at ht
      | some ta =>
        rcases ih Γ ρ p a ta hΓ hka h1 with ea | ⟨va, ea, hva, hna⟩
        · exact Or.inl (by simp [eval, ea])
        · have hnum : ∀ v, (∀ t ∈ terms (.num v), t.kn = true → ∀ n, t.src.name? = some n →
              (n, t.lo, t.hi) ∈ occ) := by intro v t ht; simp [terms] at ht
          cases ta with
          | num =>
            simp [h1] at ht; subst ht
            cases va with
            | num v => exact Or.inr ⟨.num v, by simp [eval, ea], trivial, hnum v⟩
            | kn _ _ => exact absurd hva (by simp [HasTy])
            | pair _ _ => exact absurd hva (by simp [HasTy])
          | pair _ _ => simp [h1] at ht
          | kn aa k f =>
            cases aa with
            | unknown => cases k <;> simp [h1] at ht
            | known A =>
              cases k with
              | unknown => cases A <;> simp [h1] at ht
              | known S =>
                cases A with
                | cons _ _ => cases S <;> simp [h1] at ht
                | nil =>
                  cases S with
                  | cons _ _ => simp [h1] at ht
                  | nil =>
                    simp [h1] at ht; subst ht
                    cases va with
                    | num v => exact absurd hva (by simp [HasTy])
                    | pair _ _ => exact absurd hva (by simp [HasTy])
                    | kn c ts =>
                      have hts : ts = [] := nil_of_hasTy_empty hva
                      subst hts
                      exact Or.inr ⟨.num c, by simp [eval, ea], trivial, hnum c⟩

/-! ## 8. Corollaries: the refusals, stated directly -/

/-- (b, E230) A `require` the checker accepts never fails as imprecise. -/
theorem require_never_imprecise (orc : Nat → Val → Val) (hOrc : OrcOK orc)
    (fns : List Expr) (occ : List (Nat × Int × Int)) (hc : Consistent occ)
    (hfns : ∀ body ∈ fns, ∀ k ∈ knights body, k ∈ occ)
    (fuel : Nat) (p : List Nat) (a : Expr) (t : Ty)
    (hk : ∀ k ∈ knights a, k ∈ occ)
    (ht : typeOf fns fuel [] p (.require a) = some t) :
    eval orc fns fuel [] p (.require a) ≠ .error .imprecise := by
  rcases sc_sound orc hOrc fns occ hc hfns fuel [] [] p (.require a) t EnvRel.nil
      (by simpa [knights] using hk) ht with h | ⟨v, h, _, _⟩
  · rw [h]; intro h'; cases h'
  · rw [h]; intro h'; cases h'

/-- (b, exact) A `requireExact` the checker accepts never fails as imprecise. -/
theorem requireExact_never_imprecise (orc : Nat → Val → Val) (hOrc : OrcOK orc)
    (fns : List Expr) (occ : List (Nat × Int × Int)) (hc : Consistent occ)
    (hfns : ∀ body ∈ fns, ∀ k ∈ knights body, k ∈ occ)
    (fuel : Nat) (p : List Nat) (a : Expr) (t : Ty)
    (hk : ∀ k ∈ knights a, k ∈ occ)
    (ht : typeOf fns fuel [] p (.requireExact a) = some t) :
    eval orc fns fuel [] p (.requireExact a) ≠ .error .imprecise := by
  rcases sc_sound orc hOrc fns occ hc hfns fuel [] [] p (.requireExact a) t EnvRel.nil
      (by simpa [knights] using hk) ht with h | ⟨v, h, _, _⟩
  · rw [h]; intro h'; cases h'
  · rw [h]; intro h'; cases h'

/-- (b, E314) A program whose named-bound table is consistent never meets two
    runtime terms of one named Knightian source with different bounds. -/
theorem consistent_never_conflict (orc : Nat → Val → Val) (hOrc : OrcOK orc)
    (fns : List Expr) (occ : List (Nat × Int × Int)) (hc : Consistent occ)
    (hfns : ∀ body ∈ fns, ∀ k ∈ knights body, k ∈ occ)
    (fuel : Nat) (p : List Nat) (e : Expr) (t : Ty)
    (hk : ∀ k ∈ knights e, k ∈ occ)
    (ht : typeOf fns fuel [] p e = some t) :
    eval orc fns fuel [] p e ≠ .error .conflict := by
  rcases sc_sound orc hOrc fns occ hc hfns fuel [] [] p e t EnvRel.nil hk ht with h | ⟨v, h, _, _⟩
  · rw [h]; intro h'; cases h'
  · rw [h]; intro h'; cases h'

/-- (b, Unknown) An opaque (recursive / extern) result never satisfies a
    precise requirement: the checker refuses it. -/
theorem opaque_refused_at_require (fns : List Expr) (fuel : Nat) (Γ : List (Nat × Ty))
    (p : List Nat) (f : Nat) (a : Expr) :
    typeOf fns (fuel + 2) Γ p (.require (.opq f a)) = none := by
  simp only [typeOf]
  cases typeOf fns fuel Γ p a <;> simp [reqOK]

/-- Per-field projection: the type of `fst e` is exactly the type of the first
    field, not a join over the aggregate. -/
theorem proj_carries_field_set (fns : List Expr) (fuel : Nat) (Γ : List (Nat × Ty))
    (p : List Nat) (e : Expr) (t u : Ty)
    (h : typeOf fns fuel Γ p e = some (.pair t u)) :
    typeOf fns (fuel + 1) Γ p (.fst e) = some t ∧ typeOf fns (fuel + 1) Γ p (.snd e) = some u := by
  constructor <;> simp [typeOf, h]

/-! ### 8.1 A1.3: when the checker refuses `require`, and no invented cancellation -/

/-- (A1.6.1, theorem b restated) For an expression the checker types as a
    Knowledge value with Knightian set `K` and static form `f`, the checker
    refuses `require` exactly when `K` is not provably empty and the form is
    untracked or live on the normal form. Only quantity and `io` identities
    contribute a releasing `Zc` (`live` drops only releasing, merged-to-zero
    entries). -/
theorem require_refused_iff (fns : List Expr) (fuel : Nat) (Γ : List (Nat × Ty))
    (p : List Nat) (a : Expr) (A K : SSet) (f : Option LinF)
    (h : typeOf fns fuel Γ p a = some (.kn A K f)) :
    typeOf fns (fuel + 1) Γ p (.require a) = none ↔
      (K ≠ .known [] ∧ (f = none ∨ ∃ l, f = some l ∧ live l = true)) := by
  simp only [typeOf, h]
  cases f with
  | none => by_cases hK : K = .known [] <;> simp [reqOK, hK]
  | some l =>
    by_cases hK : K = .known [] <;> cases hl : live l <;> simp [reqOK, hK, hl]

/-- A1.4/A1.3 for every name and every author key: `require` of an
    author-keyed Knightian source is refused (the form is non-releasing and
    non-zero), and so is the difference of the same author source with itself. -/
theorem author_knight_refused (fns : List Expr) (n a : Nat) (lo hi : Int) (hle : lo ≤ hi) :
    typeOf fns 5 [] [] (.require (.knight n lo hi (.occurrence (.author a)))) = none := by
  simp [typeOf, hle, reqOK, live, normF, Ident.src, Src.releasing]

theorem author_sub_self_refused (fns : List Expr) (n a : Nat) (lo hi : Int) (hle : lo ≤ hi) :
    typeOf fns 5 [] []
      (.require (.sub (.knight n lo hi (.occurrence (.author a)))
                      (.knight n lo hi (.occurrence (.author a))))) = none := by
  simp [typeOf, hle, reqOK, live, normF, tyScale, tyAdd, appF, scaleF, Ident.src,
    Src.releasing, SSet.join]

/-! ### 8.2 Rational LCM denominator-clearing invariance -/

theorem scaleF_append (k : Int) (a b : LinF) :
    scaleF k (a ++ b) = scaleF k a ++ scaleF k b := by
  simp [scaleF, List.map_append]

theorem insertR_scaleF (k : Int) (e : Src × Int) (acc : LinF) :
    insertR (e.1, k * e.2) (scaleF k acc) = scaleF k (insertR e acc) := by
  induction acc with
  | nil => simp [insertR, scaleF]
  | cons e' r ih =>
    unfold scaleF at ih ⊢
    by_cases h : e'.1 = e.1
    · simp [insertR, h, Int.mul_add]
    · simp [insertR, h, ih]

theorem foldl_insertR_scaleF (k : Int) (l acc : LinF) :
    (scaleF k l).foldl (fun a e => insertR e a) (scaleF k acc) =
      scaleF k (l.foldl (fun a e => insertR e a) acc) := by
  induction l generalizing acc with
  | nil => simp [scaleF]
  | cons e r ih =>
    change (scaleF k r).foldl (fun a e => insertR e a) (insertR (e.1, k * e.2) (scaleF k acc)) =
      scaleF k (r.foldl (fun a e => insertR e a) (insertR e acc))
    rw [insertR_scaleF]
    exact ih (insertR e acc)

theorem filter_releasing_scaleF (k : Int) (l : LinF) :
    (scaleF k l).filter (fun e => e.1.releasing) =
      scaleF k (l.filter (fun e => e.1.releasing)) := by
  induction l with
  | nil => simp [scaleF]
  | cons e r ih =>
    cases hr : e.1.releasing <;> simp [scaleF, List.filter_cons, hr] at ih ⊢ <;> exact ih

theorem filter_nonreleasing_scaleF (k : Int) (l : LinF) :
    (scaleF k l).filter (fun e => !e.1.releasing) =
      scaleF k (l.filter (fun e => !e.1.releasing)) := by
  induction l with
  | nil => simp [scaleF]
  | cons e r ih =>
    cases hr : e.1.releasing <;> simp [scaleF, List.filter_cons, hr] at ih ⊢ <;> exact ih

theorem mul_bne_zero_of_ne_zero {k : Int} (hk : k ≠ 0) (c : Int) :
    (k * c != 0) = (c != 0) := by
  by_cases hc : c = 0
  · subst hc; simp
  · have hm : k * c ≠ 0 := by
      intro h
      rcases Int.mul_eq_zero.mp h with h' | h'
      · exact hk h'
      · exact hc h'
    have h1 : (k * c == 0) = false := beq_false_of_ne hm
    have h2 : (c == 0) = false := beq_false_of_ne hc
    change (!(k * c == 0)) = (!(c == 0))
    rw [h1, h2]

theorem filter_nonzero_scaleF (k : Int) (hk : k ≠ 0) (l : LinF) :
    (scaleF k l).filter (fun e => e.2 != 0) =
      scaleF k (l.filter (fun e => e.2 != 0)) := by
  induction l with
  | nil => simp [scaleF]
  | cons e r ih =>
    have hmul := mul_bne_zero_of_ne_zero hk e.2
    unfold scaleF at ih ⊢
    cases hc : (e.2 != 0)
    · have hm : (k * e.2 != 0) = false := by rw [hmul, hc]
      simp [List.filter_cons, hc, hm, ih]
    · have hm : (k * e.2 != 0) = true := by rw [hmul, hc]
      simp [List.filter_cons, hc, hm, ih]

/-- Nonzero integer scaling commutes structurally with the A1.3 normal form:
    clearing rational denominators by an LCM multiplier `k ≠ 0` neither invents
    cancellation nor destroys proved cancellation, and leaves non-releasing
    entries untouched in order. -/
theorem normF_scaleF (k : Int) (hk : k ≠ 0) (l : LinF) :
    normF (scaleF k l) = scaleF k (normF l) := by
  unfold normF
  rw [filter_releasing_scaleF]
  have hfold := foldl_insertR_scaleF k (l.filter (fun e => e.1.releasing)) []
  have hnil : scaleF k [] = [] := rfl
  rw [hnil] at hfold
  rw [hfold]
  rw [filter_nonzero_scaleF k hk]
  rw [filter_nonreleasing_scaleF]
  rw [scaleF_append]

theorem any_nonzero_scaleF (k : Int) (hk : k ≠ 0) (l : LinF) :
    (scaleF k l).any (fun e => e.2 != 0) = l.any (fun e => e.2 != 0) := by
  induction l with
  | nil => simp [scaleF]
  | cons e r ih =>
    unfold scaleF at ih ⊢
    simp only [List.map_cons, List.any_cons, mul_bne_zero_of_ne_zero hk e.2, ih]

/-- Nonzero integer LCM scaling preserves Knightian liveness identically. -/
theorem live_scaleF_eq (k : Int) (hk : k ≠ 0) (l : LinF) :
    live (scaleF k l) = live l := by
  unfold live
  rw [normF_scaleF k hk l, any_nonzero_scaleF k hk]

/-- Exact rational denominator-clearing (`scale k e` for `k ≠ 0`) preserves
    the static `require` typing verdict (`some .num` vs `none`) for every
    expression `e`, environment `Γ`, and function table `fns`. -/
theorem lcm_scale_require_eq (fns : List Expr) (fuel : Nat) (Γ : List (Nat × Ty))
    (p : List Nat) (k : Int) (hk : k ≠ 0) (e : Expr) :
    typeOf fns (fuel + 2) Γ p (.require (.scale k e)) =
      typeOf fns (fuel + 1) Γ p (.require e) := by
  simp only [typeOf]
  cases h : typeOf fns fuel Γ p e with
  | none => simp
  | some t =>
    cases t with
    | num => simp [tyScale]
    | pair _ _ => simp [tyScale]
    | kn a kk f =>
      cases f with
      | none => simp [tyScale, reqOK]
      | some l => simp [tyScale, reqOK, live_scaleF_eq k hk l]

/-! ## 9. The decidable E314 check, and import order -/

def consistentB (occ : List (Nat × Int × Int)) : Bool :=
  occ.all (fun a => occ.all (fun b => a.1 != b.1 || (a.2.1 == b.2.1 && a.2.2 == b.2.2)))

theorem consistentB_sound (occ : List (Nat × Int × Int)) (h : consistentB occ = true) :
    Consistent occ := by
  intro n l hh l' h' m1 m2
  unfold consistentB at h
  rw [List.all_eq_true] at h
  have h1 := h _ m1
  rw [List.all_eq_true] at h1
  have h2 := h1 _ m2
  simp at h2
  exact h2

/-- Source identity does not depend on module (import) order: the E314 table
    is a set, so any permutation of the declarations is consistent iff the
    original is. -/
theorem consistent_perm {occ occ' : List (Nat × Int × Int)} (hp : occ.Perm occ')
    (h : Consistent occ) : Consistent occ' := by
  intro n l hh l' h' m1 m2
  exact h n l hh l' h' (hp.mem_iff.mpr m1) (hp.mem_iff.mpr m2)

/-! ## 10. Step-1 witness programs (run by the kernel, `decide`/`rfl`) -/

/-- Function 0: the identity. Function 1: `x * x` at node 7 (a fresh residue). -/
def wFns : List Expr := [.var 0, .mulk 7 (.var 0) (.var 0)]

def oracle : Nat → Val → Val := fun _ _ => .kn 0 []

def k3 : Expr := .knight 3 0 1 .quantity
def g5 : Expr := .gauss 5 2

/-- Repeated identity calls preserve one shared source: `id(k) - id(k)` carries
    two terms of the one source `quantity 3`, which cancel coefficient-wise. -/
example : eval oracle wFns 10 [] [] (.sub (.call 1 0 k3) (.call 2 0 k3)) =
    .ok (.kn 0 [{ src := .quantity 3, lo := 0, hi := 1, c := 1, kn := true },
                { src := .quantity 3, lo := 0, hi := 1, c := -1, kn := true }]) := by rfl

/-- Two calls that create fresh residues do not cancel: the residues of
    `sq(k)` at call sites 1 and 2 are distinct sources. -/
example : Src.fresh 7 [1] ≠ Src.fresh 7 [2] := by decide

/-- The A and K sets are kept apart: a Knightian and an aleatory source. -/
example : typeOf wFns 10 [] [] (.add k3 g5) =
    some (.kn (.known [.quantity 5]) (.known [.quantity 3]) (some [(.quantity 3, 1)])) := by rfl

/-- `require` refuses a Knightian value and accepts an aleatory one (a GUM
    uncertainty is a precise bound); `requireExact` refuses both. -/
example : typeOf wFns 10 [] [] (.require k3) = none := by rfl
example : typeOf wFns 10 [] [] (.require g5) = some .num := by rfl
example : typeOf wFns 10 [] [] (.requireExact g5) = none := by rfl
example : typeOf wFns 10 [] [] (.requireExact (.lit 4)) = some .num := by rfl

/-- The square of an aleatory value has an aleatory residue only: its K set
    stays empty, so `require` still accepts it. -/
example : typeOf wFns 10 [] [] (.require (.call 1 1 g5)) = some .num := by rfl

/-- The square of a Knightian value puts its residue in the K set too. -/
example : typeOf wFns 10 [] [] (.require (.call 1 1 k3)) = none := by rfl

/-- Per-field projection: field 0 is Knightian, field 1 is a literal; the
    projection of field 1 satisfies `require`, field 0 does not. -/
def rec01 : Expr := .pair k3 (.lit 7)
example : typeOf wFns 10 [] [] (.require (.snd rec01)) = some .num := by rfl
example : typeOf wFns 10 [] [] (.require (.fst rec01)) = none := by rfl
example : eval oracle wFns 10 [] [] (.require (.snd rec01)) = .ok (.num 7) := by rfl

/-- An imported named source with the same bounds agrees; with conflicting
    bounds the table is refused (E314). -/
example : consistentB [(3, 0, 1), (3, 0, 1)] = true := by decide
example : consistentB [(3, 0, 1), (3, 2, 3)] = false := by decide

/-- Reversed bounds are refused by the checker. -/
example : typeOf wFns 10 [] [] (.knight 3 2 1 .quantity) = none := by rfl

/-! Source-driven residue (2026-12-04): a product of two term-free Knowledge
    values is exact in the type and creates no residue at run time. -/
example : typeOf wFns 10 [(0, .kn (.known []) (.known []) (some []))] []
      (.mulk 5 (.var 0) (.var 0)) = some (.kn (.known []) (.known []) (some [])) := by rfl
example : eval oracle wFns 10 [(0, .kn 3 [])] [] (.mulk 5 (.var 0) (.var 0)) =
    .ok (.kn 9 []) := by rfl
/-- Any source reaching an operand still produces the residue in A. -/
example : typeOf wFns 10 [(0, .kn (.known [.quantity 2]) (.known []) (some []))] []
      (.mulk 5 (.var 0) (.var 0)) =
    some (.kn (.known [.quantity 2, .quantity 2, .fresh 5 []]) (.known []) (some [])) := by rfl

/-! ## 11. A1 witnesses (named theorems, run by the kernel)

    Each pins the verdict of the checker (`typeOf`) and, where accepted, the run
    time value; where refused, the run-time `imprecise` it predicts. Name 1 is
    the Knightian source `q`, name 2 is `r`; both have bounds `[0, 1]`. -/

/-- `q`: one unknown quantity. -/
def wq : Expr := .knight 1 0 1 .quantity
/-- `r`: another quantity, a different name. -/
def wr : Expr := .knight 2 0 1 .quantity

/-- W1: `let x = knight q 0 1 quantity in require (x - x)` is accepted and
    evaluates to the exact `0`: the same binding is the same identity (`Zc`). -/
theorem w1_quantity_self :
    typeOf wFns 10 [] [] (.require (.let_ 0 wq (.sub (.var 0) (.var 0)))) = some .num ∧
    eval oracle wFns 10 [] [] (.require (.let_ 0 wq (.sub (.var 0) (.var 0)))) =
      .ok (.num 0) := by
  constructor <;> rfl

/-- W2 (quantity): two SEPARATE `knight q 0 1 quantity` subtracted are one
    unknown shared by name: accepted, evaluates to `0`. -/
theorem w2_quantity_shared :
    typeOf wFns 10 [] [] (.require (.sub wq wq)) = some .num ∧
    eval oracle wFns 10 [] [] (.require (.sub wq wq)) = .ok (.num 0) := by
  constructor <;> rfl

/-- W2 (io, distinct): two occurrences with different `io` keys (the same
    digest, rows 1 and 2) are two unknowns: refused. -/
theorem w2_io_distinct :
    typeOf wFns 10 [] []
      (.require (.sub (.knight 1 0 1 (.occurrence (.io 9 1)))
                      (.knight 1 0 1 (.occurrence (.io 9 2))))) = none ∧
    eval oracle wFns 10 [] []
      (.require (.sub (.knight 1 0 1 (.occurrence (.io 9 1)))
                      (.knight 1 0 1 (.occurrence (.io 9 2))))) = .error .imprecise := by
  constructor <;> rfl

/-- W2 (io, same): the same `io` key on both sides is the same observation:
    accepted, evaluates to `0`. -/
theorem w2_io_same :
    typeOf wFns 10 [] []
      (.require (.sub (.knight 1 0 1 (.occurrence (.io 9 1)))
                      (.knight 1 0 1 (.occurrence (.io 9 1))))) = some .num ∧
    eval oracle wFns 10 [] []
      (.require (.sub (.knight 1 0 1 (.occurrence (.io 9 1)))
                      (.knight 1 0 1 (.occurrence (.io 9 1))))) = .ok (.num 0) := by
  constructor <;> rfl

/-- W2 (author, same): the same `author` key on both sides never releases:
    refused. -/
theorem w2_author_same :
    typeOf wFns 10 [] []
      (.require (.sub (.knight 1 0 1 (.occurrence (.author 7)))
                      (.knight 1 0 1 (.occurrence (.author 7))))) = none ∧
    eval oracle wFns 10 [] []
      (.require (.sub (.knight 1 0 1 (.occurrence (.author 7)))
                      (.knight 1 0 1 (.occurrence (.author 7))))) = .error .imprecise := by
  constructor <;> rfl

/-- W3: distinct quantity names are distinct unknowns: `q - r` is refused. -/
theorem w3_distinct_names :
    typeOf wFns 10 [] [] (.require (.sub wq wr)) = none ∧
    eval oracle wFns 10 [] [] (.require (.sub wq wr)) = .error .imprecise := by
  constructor <;> rfl

/-- Zd: a syntactic multiplication by the literal `0` is a proved zero
    coefficient; the term stays as a trace but does not block `require`. -/
theorem zd_scale_zero :
    typeOf wFns 10 [] [] (.require (.scale 0 wq)) = some .num ∧
    eval oracle wFns 10 [] [] (.require (.scale 0 wq)) = .ok (.num 0) := by
  constructor <;> rfl

/-- Kernel witness for `0.1*q + 0.2*q - 0.3*q` cleared by `L = 10`
    (`1*q + 2*q - 3*q`), where IEEE-754 float addition drifts by `5.55e-17`
    but exact integer-cleared `SCCore` proves `Zc` release and evaluates to `0`. -/
theorem w_decimal_lcm_cancel :
    typeOf wFns 10 [] []
      (.require (.sub (.add (.scale 1 wq) (.scale 2 wq)) (.scale 3 wq))) = some .num ∧
    eval oracle wFns 10 [] []
      (.require (.sub (.add (.scale 1 wq) (.scale 2 wq)) (.scale 3 wq))) = .ok (.num 0) := by
  constructor <;> rfl

/-! ## 12. ADR-032 decisions 22 and 25: scalar checking and lowering

These rules classify checked scalar operands of the core above. The lowering
result distinguishes a compiler refusal from a guard to run at runtime.
The numeric implementation of a declared truncation method is abstracted.
-/

/-- Madaros diagnostics for D22, and the D25 refusal whose code is TBD. -/
inductive EpistemicDiagnostic where
  | truncation          -- E350
  | missingReason       -- E351
  | exactAfterDiscard   -- E352
  | unknownMethod       -- E353
  | declaredZero        -- D25, code TBD
  | exactWithSources    -- existing unqualified requireExact refusal
  deriving DecidableEq, Repr

/-- D22 typed DISCARD TRACE. A reason is mandatory (Madaros E351), and the
    trace is retained so that `requireExact` can refuse it (Madaros E352). -/
structure DiscardTrace where
  reason : String
  nonempty : reason ≠ ""

/-- D22 provenance for scalar operands. The discard case carries the E352
    evidence separately from the source sets used by E350. -/
inductive ScalarTy where
  | exact
  | tracked (a k : SSet) (f : Option LinF)
  | discarded (trace : DiscardTrace)

/-- D22 scalar view of an A1 checker result, used for Madaros E350 checks. -/
def ScalarTy.ofCore : Ty → Option ScalarTy
  | .num => some .exact
  | .kn a k f => some (.tracked a k f)
  | .pair _ _ => none

/-- D22/D25 source sets for shadow lowering and Madaros E350/E352.
    Exact and discarded operands both have empty A and K sets. -/
def ScalarTy.sourceSets : ScalarTy → SSet × SSet
  | .tracked a k _ => (a, k)
  | .exact | .discarded _ => (.known [], .known [])

/-- D22 static source form for shadow lowering and Madaros E350.
    `none` denotes Unknown. Aleatory support comes from A because the
    core's `LinF` records only Knightian coefficients. -/
def SSet.sourceForm : SSet → Option (List Src)
  | .known ss => some ss
  | .unknown => none

/-- D22 evidence of a statically present source for Madaros E350. -/
def SSet.hasSource : SSet → Bool
  | .known (_ :: _) => true
  | _ => false

/-- D22 checks both A and K for Madaros E350 and variance-shadow lowering.
    A source with coefficient zero still counts. -/
def ScalarTy.hasSource (t : ScalarTy) : Bool :=
  t.sourceSets.1.hasSource || t.sourceSets.2.hasSource

/-- D22 statically selects a variance shadow if any operand carries a known
    A or K source. Unknown alone does not certify a shadow (Madaros E350
    separately guards truncation of Unknown operands). -/
def emitShadow (operands : List ScalarTy) : Bool :=
  operands.any ScalarTy.hasSource

/-- D22 shadow emission requires an operand with a source. Its Aleatory form
    differs from `some []` or its Knightian set differs from the empty set.
    Madaros E350 uses the same static test for source presence. -/
theorem shadow_only_if_sourced (operands : List ScalarTy)
    (h : emitShadow operands = true) :
    ∃ t ∈ operands, t.hasSource = true ∧
      (t.sourceSets.1.sourceForm ≠ some [] ∨ t.sourceSets.2 ≠ .known []) := by
  obtain ⟨t, ht, hs⟩ := List.any_eq_true.mp h
  refine ⟨t, ht, hs, ?_⟩
  cases hA : t.sourceSets.1 with
  | unknown => simp [SSet.sourceForm]
  | known a =>
    cases a with
    | cons _ _ => simp [SSet.sourceForm]
    | nil =>
      right
      intro hK
      simp [ScalarTy.hasSource, hA, hK, SSet.hasSource] at hs

/-- Madaros E350/E353 distinguish an omitted method from a name resolved to a
    declared method and a name that failed resolution. -/
inductive TruncationMethod where
  | omitted
  | declared
  | unknown (name : String)
  deriving DecidableEq, Repr

/-- Madaros E350 is either discharged statically or checked on runtime terms. -/
inductive TruncationPlan where
  | accept
  | checkTerms
  deriving DecidableEq, Repr

/-- D22 admission rule for each operand of integer division, floor, trunc,
    round, and integer casts. Madaros E350 refuses a statically sourced
    operand with no method. E353 refuses an unresolved method name. -/
def checkTruncation (t : ScalarTy) (method : TruncationMethod) :
    Except EpistemicDiagnostic TruncationPlan :=
  match method with
  | .declared => .ok .accept
  | .unknown _ => .error .unknownMethod
  | .omitted =>
      if t.hasSource then .error .truncation
      else if t.sourceSets.1 = .unknown ∨ t.sourceSets.2 = .unknown then .ok .checkTerms
      else .ok .accept

/-- Madaros E350 checks actual term presence for an Unknown source set,
    including terms with a zero coefficient. -/
def TruncationPlan.run (p : TruncationPlan) (ts : List Term) :
    Except EpistemicDiagnostic Unit :=
  match p, ts with
  | .checkTerms, _ :: _ => .error .truncation
  | _, _ => .ok ()

/-- Madaros E350 is the static refusal precisely for a known source and
    an omitted method. An unresolved method has the distinct E353 diagnostic. -/
theorem truncation_refused_iff (t : ScalarTy) (method : TruncationMethod) :
    checkTruncation t method = .error .truncation ↔
      t.hasSource = true ∧ method = .omitted := by
  cases method with
  | declared => simp [checkTruncation]
  | unknown _ => simp [checkTruncation]
  | omitted =>
    by_cases h : t.hasSource = true
    · simp [checkTruncation, h]
    · by_cases hu : t.sourceSets.1 = .unknown ∨ t.sourceSets.2 = .unknown <;>
        simp [checkTruncation, h, hu]

/-- Madaros E350 compiles Unknown without a known source or method to a guard.
    The guard accepts exactly the empty runtime term list. -/
theorem unknown_truncation_checks_terms (t : ScalarTy) (h : t.hasSource = false)
    (hu : t.sourceSets.1 = .unknown ∨ t.sourceSets.2 = .unknown) (ts : List Term) :
    checkTruncation t .omitted = .ok .checkTerms ∧
      (TruncationPlan.checkTerms.run ts = .error .truncation ↔ ts ≠ []) := by
  constructor
  · simp [checkTruncation, h, hu]
  · cases ts <;> simp [TruncationPlan.run]

/-- D22 scalar value at the lowering boundary. A discard carries a typed
    trace (Madaros E351/E352) and has no term payload. -/
inductive ScalarValue where
  | core (v : Val)
  | discarded (center : Int) (trace : DiscardTrace)

/-- D22 term projection for the Madaros E350 runtime guard. -/
def ScalarValue.terms : ScalarValue → List Term
  | .core v => SCCore.terms v
  | .discarded _ _ => []

/-- D22 elaboration of `drop_uncertainty` on a checked scalar's center.
    Madaros E351 refuses a missing or empty reason. -/
def dropUncertainty (center : Int) (reason : String) :
    Except EpistemicDiagnostic (ScalarTy × ScalarValue) :=
  if h : reason = "" then .error .missingReason
  else
    let trace : DiscardTrace := ⟨reason, h⟩
    .ok (.discarded trace, .discarded center trace)

/-- D22 precise admission at the scalar boundary. A discard is accepted
    here and remains available for the Madaros E352 exact check. -/
def ScalarTy.requireOK : ScalarTy → Bool
  | .tracked _ k f => reqOK k f
  | .exact | .discarded _ => true

/-- D22 exact admission at the scalar boundary (Madaros E352 after discard). -/
def ScalarTy.checkExact : ScalarTy → Except EpistemicDiagnostic Unit
  | .exact => .ok ()
  | .tracked (.known []) (.known []) _ => .ok ()
  | .tracked _ _ _ => .error .exactWithSources
  | .discarded _ => .error .exactAfterDiscard

/-- D22's Madaros E351/E352 trace contributes no static source or runtime term. -/
theorem discard_trace_not_source (center : Int) (trace : DiscardTrace) :
    (ScalarTy.discarded trace).sourceSets = (.known [], .known []) ∧
      (ScalarValue.discarded center trace).terms = [] := by
  exact ⟨rfl, rfl⟩

/-- D22's Madaros E352 discard trace is distinct from the core's definitional
    zero (Zd), even when the discarded center is zero. -/
theorem discard_not_zd (center : Int) (trace : DiscardTrace) :
    ScalarValue.discarded center trace ≠ .core (.num 0) := by
  intro h
  cases h

/-- D22 `require` admits the discard trace distinguished by Madaros E352. -/
theorem require_accepts_discard (trace : DiscardTrace) :
    (ScalarTy.discarded trace).requireOK = true := rfl

/-- Madaros E352 refuses exact admission of a D22 discard trace. -/
theorem requireExact_refuses_discard (trace : DiscardTrace) :
    (ScalarTy.discarded trace).checkExact = .error .exactAfterDiscard := rfl

/-- D22 truncation after discard needs neither a method nor a Madaros E350 guard. -/
theorem truncation_accepts_discard (trace : DiscardTrace) :
    checkTruncation (.discarded trace) .omitted = .ok .accept := rfl

/-- Madaros E351 refuses `drop_uncertainty` without a reason. -/
theorem discard_missing_reason_refused (center : Int) :
    dropUncertainty center "" = .error .missingReason := rfl

/-- D22 retains the reason accepted by Madaros E351 in both the type and
    value for the Madaros E352 check. -/
theorem discard_preserves_reason (center : Int) (reason : String) (h : reason ≠ "") :
    dropUncertainty center reason =
      .ok (.discarded ⟨reason, h⟩, .discarded center ⟨reason, h⟩) := by
  simp [dropUncertainty, h]

/-- Madaros E353 refuses an unresolved method irrespective of source sets. -/
theorem unknown_method_refused (t : ScalarTy) (name : String) :
    checkTruncation t (.unknown name) = .error .unknownMethod := rfl

/-- D25 elaboration of a declared measurement. Literal standard uncertainty
    zero is refused before emitting the core constructor `Expr.gauss`
    (Madaros code TBD).
    The integer 0 represents the literal 0.0 in this integer fragment. -/
def measure (center : Int) (name : Nat) (sd : Int) : Except EpistemicDiagnostic Expr :=
  if sd = 0 then .error .declaredZero else .ok (.add (.lit center) (.gauss name sd))

/-- D25 an exact literal has empty source sets (Madaros D25 diagnostic TBD). -/
theorem exact_empty_sources (center : Int) :
    ((typeOf [] 1 [] [] (.lit center)).bind ScalarTy.ofCore).map ScalarTy.sourceSets =
      some (.known [], .known []) := rfl

/-- D25 a successfully elaborated measurement has a nonempty static source set
    (Madaros declared-zero diagnostic TBD). -/
theorem measure_nonempty_sources (center : Int) (name : Nat) (sd : Int) (e : Expr)
    (h : measure center name sd = .ok e) :
    ((typeOf [] 2 [] [] e).bind ScalarTy.ofCore).map ScalarTy.sourceSets =
      some (.known [.quantity name], .known []) ∧
    eval oracle [] 2 [] [] e =
      .ok (.kn center [{ src := .quantity name, lo := -sd, hi := sd, c := 1, kn := false }]) := by
  by_cases hz : sd = 0
  · simp [measure, hz] at h
  · simp [measure, hz] at h
    subst e
    exact ⟨rfl, by simp [eval, addV]⟩

/-- D25 a literal zero declared uncertainty is refused (Madaros code TBD). -/
theorem declared_zero_uncertainty_refused (center : Int) (name : Nat) :
    measure center name 0 = .error .declaredZero := rfl

/-! ## Generic items (ADR-033)

Evaluation is by instantiation. An application substitutes its type arguments
simultaneously and replaces the callee's path tail by the extended caller path.
Internally site n is encoded as n+1, leaving 0 for the symbolic path tail.
An argument substituted for a rigid leaf is returned verbatim. -/
namespace Generic

inductive GTy where
  | num
  | discarded (reason : String)
  | kn (a k : SSet) (f : Option LinF)
  | pair (a b : GTy)
  | rigid (name : String)
  | sealed (name : String)
  deriving DecidableEq, Repr, Inhabited

def sealType : GTy → GTy
  | .kn .. => .kn .unknown .unknown none
  | .pair a b => .pair (sealType a) (sealType b)
  | .rigid n => .sealed n
  | t => t

def replaceTail (path : List Nat) : List Nat → List Nat
  | [] => []
  | 0 :: _ => path
  | s :: ss => s :: replaceTail path ss

def mapPath (p : List Nat) : Src → Src
  | .fresh n ss => .fresh n (replaceTail p ss)
  | s => s

def mapSet (p : List Nat) : SSet → SSet
  | .known xs => .known (xs.map (mapPath p))
  | .unknown => .unknown

def subst (σ : String → GTy) (p : List Nat) : GTy → GTy
  | .rigid n => σ n
  | .sealed n => sealType (σ n)
  | .pair a b => .pair (subst σ p a) (subst σ p b)
  | .kn a k f => .kn (mapSet p a) (mapSet p k) (f.map (·.map fun (s,c) => (mapPath p s,c)))
  | t => t

inductive Head where
  | num | discarded (reason : String) | knowledge | pair (a b : Head)
  deriving DecidableEq, Repr, Inhabited

def head? : GTy → Option Head
  | .num => some .num
  | .discarded s => some (.discarded s)
  | .kn .. => some .knowledge
  | .pair a b => return .pair (← head? a) (← head? b)
  | _ => none

abbrev Params := List (String × List String)
abbrev Dicts := List (String × Head)

def precise (Δ : Params) : GTy → Bool
  | .num | .discarded _ | .kn _ (.known []) _ => true
  | .rigid n => ((Δ.lookup n).getD []).contains "Precise"
  | _ => false

def evidence (Δ : Params) (ds : Dicts) (t : GTy) (b : String) : Bool :=
  if b == "Precise" then precise Δ t else
  match t with
  | .rigid n => ((Δ.lookup n).getD []).contains b
  | _ => (head? t).any fun h => ds.contains (b,h)

def setEq : SSet → SSet → Bool
  | .known xs, .known ys => xs.all ys.contains && ys.all xs.contains
  | .unknown, .unknown => true
  | _, _ => false

def typeEq : GTy → GTy → Bool
  | .kn a k f, .kn b j g => setEq a b && setEq k j && f == g
  | .pair a b, .pair c d => typeEq a c && typeEq b d
  | a,b => a == b

def requireType (Δ : Params) : GTy → Except String GTy
  | .num | .discarded _ => .ok .num
  | .kn _ k f => if reqOK k f then .ok .num else .error "E314"
  | .rigid n => if precise Δ (.rigid n) then .ok .num else .error "E314"
  | .sealed _ => .error "E314"
  | .pair .. => .error "E315"

theorem precise_require {t : GTy} (h : precise [] t = true) :
    requireType [] t = .ok .num := by
  cases t <;> simp_all [precise, requireType]
  case kn a k f =>
    cases k <;> try contradiction
    case known xs => cases xs <;> simp_all [precise, reqOK]

def allPrecise (Δ : Params) : GTy → Bool
  | .pair a b => allPrecise Δ a && allPrecise Δ b
  | t => precise Δ t

def Closing (Δ : Params) (σ : String → GTy) : Prop :=
  ∀ n, precise Δ (.rigid n) = true → precise [] (σ n) = true

theorem precise_subst_require {Δ σ} (h : Closing Δ σ) {n}
    (hn : precise Δ (.rigid n) = true) (p) :
    requireType [] (subst σ p (.rigid n)) = .ok .num :=
  precise_require (h n hn)

theorem allPrecise_subst {Δ σ} (h : Closing Δ σ) (p) (t : GTy)
    (ht : allPrecise Δ t = true) : allPrecise [] (subst σ p t) = true := by
  induction t with
  | pair a b ia ib =>
    simp only [allPrecise, Bool.and_eq_true] at ht
    exact Bool.and_eq_true_iff.mpr ⟨ia ht.1, ib ht.2⟩
  | rigid n =>
    have hh := h n ht
    change allPrecise [] (σ n) = true
    cases he : σ n <;> rw [he] at hh <;> first | exact hh | contradiction
  | kn a k f =>
    cases k with
    | unknown => contradiction
    | known xs => cases xs <;> first | rfl | contradiction
  | sealed n => contradiction
  | _ => rfl

structure Template where
  params : Params
  input : GTy
  result : GTy
  deriving Inhabited

def bindArgs (Δ : Params) (ds : Dicts) : Params → List GTy → Except String (String → GTy)
  | [], [] => .ok GTy.rigid
  | (name,bounds)::ps, t::ts => do
    unless bounds.all (evidence Δ ds t) do throw "E315"
    let σ ← bindArgs Δ ds ps ts
    return fun n => if n == name then t else σ n
  | _, _ => .error "E315"

def templateArgs (Δ : Params) (ds : Dicts) (fn : Template) (args : List GTy) :
    Except String (String → GTy) := do
  unless fn.params.length == args.length do throw "E315"
  bindArgs Δ ds fn.params args

theorem bindArgs_closing {ds ps args σ} (h : bindArgs [] ds ps args = .ok σ) : Closing ps σ := by
  induction ps generalizing args σ with
  | nil => intro n hn; simp [precise] at hn
  | cons param ps ih =>
    obtain ⟨name,bs⟩ := param
    cases args with
    | nil => contradiction
    | cons t ts =>
      cases hb : bs.all (evidence [] ds t) with
      | false => simp [bindArgs,hb,bind,Except.bind] at h
      | true =>
        cases he : bindArgs [] ds ps ts with
        | error err => simp [bindArgs,hb,he,bind,Except.bind,Pure.pure,Except.pure] at h
        | ok rest =>
          simp [bindArgs,hb,he,bind,Except.bind,Pure.pure,Except.pure] at h
          subst σ
          intro n hn
          by_cases hn' : n = name
          · subst n
            simp [precise] at hn
            simpa [evidence] using List.all_eq_true.mp hb "Precise" hn
          · have hne : (n == name) = false := beq_eq_false_iff_ne.mpr hn'
            simp [hn']
            apply ih he n
            simpa [precise,List.lookup_cons,hne] using hn

theorem application_closing {ds fn args σ}
    (h : templateArgs [] ds fn args = .ok σ) : Closing fn.params σ := by
  by_cases he : fn.params.length = args.length
  · apply bindArgs_closing
    simpa [templateArgs,he,bind,Except.bind,Pure.pure,Except.pure] using h
  · simp [templateArgs,he,bind,Except.bind] at h

def applyTemplate (fn : Template) (σ : String → GTy) (site : Nat) (p : List Nat)
    (arg : GTy) : Except String GTy := do
  let path := (site+1)::p
  unless typeEq (subst σ path fn.input) arg do throw "E315"
  return subst σ path fn.result

inductive Unary where
  | fst | snd | require | exact | opaque | scale (c : Int)
  | drop (reason : Option String) | trunc (method : Option String)
  deriving Repr, Inhabited

inductive Binary where
  | pair | add | sub | mul (node : Nat) | independentAdd | runtimeMix
  deriving Repr, Inhabited

inductive TermExpr where
  | lit (n : Int)
  | knight (n : Nat) (lo hi : Int) (id : Ident)
  | gauss (n : Nat) (sd : Int)
  | var (x : String)
  | letE (x : String) (a b : TermExpr)
  | unary (op : Unary) (a : TermExpr)
  | binary (op : Binary) (a b : TermExpr)
  | app (fn : String) (site : Nat) (args : List GTy) (a : TermExpr)
  | method (bound name : String) (dispatch : Option GTy) (arg : TermExpr)
  deriving Repr, Inhabited

abbrev Check := Except String

def orTypeError (o : Option α) : Check α := match o with | some x => .ok x | none => .error "E315"

def ofCore : Ty → GTy
  | .num => .num
  | .kn a k f => .kn a k f
  | .pair a b => .pair (ofCore a) (ofCore b)

def coreScalar : GTy → Check Ty
  | .num => .ok .num
  | .kn a k f => .ok (.kn a k f)
  | _ => .error "E315"

def boundaryScalar : GTy → Check ScalarTy
  | .num => .ok .exact
  | .kn a k f => .ok (.tracked a k f)
  | .discarded s => if h : s ≠ "" then .ok (.discarded ⟨s,h⟩) else .error "E351"
  | _ => .error "E315"

def unaryType (Δ : Params) (op : Unary) (a : GTy) : Check GTy := do
  match op with
  | .fst | .snd =>
    let .pair x y := a | throw "E315"
    return match op with | .fst => x | _ => y
  | .opaque => return .kn .unknown .unknown none
  | .require => requireType Δ a
  | .exact =>
    match a with
    | .num | .kn (.known []) (.known []) _ => return .num
    | .pair .. => throw "E315"
    | .discarded _ => throw "E352"
    | _ => throw "E230"
  | .scale c => return ofCore (← orTypeError (tyScale c (← coreScalar a)))
  | .drop reason =>
    let _ ← boundaryScalar a
    let some s := reason | throw "E351"
    if s.isEmpty then throw "E351"
    return .discarded s
  | .trunc method =>
    let scalar ← boundaryScalar a
    let m := match method with
      | none => TruncationMethod.omitted
      | some "declared" => .declared
      | some n => .unknown n
    match checkTruncation scalar m with
    | .ok _ => return a
    | .error .unknownMethod => throw "E353"
    | .error _ => throw "E350"

def binaryType (p : List Nat) (op : Binary) (a b : GTy) : Check GTy := do
  match op with
  | .pair => return .pair a b
  | .runtimeMix =>
    let .kn .. := a | throw "E315"
    unless b == .num do throw "E315"
    throw "E313"
  | .independentAdd =>
    let .kn (.known xs) _ _ := a | throw "E230"
    let .kn (.known ys) _ _ := b | throw "E230"
    if xs.any ys.contains then throw "E230"
    return ofCore (← orTypeError (tyAdd (← coreScalar a) (← coreScalar b)))
  | .add | .sub | .mul _ =>
    let x ← coreScalar a
    let y ← coreScalar b
    return ofCore (← orTypeError (match op with
      | .mul n => tyMul n p x y
      | .sub => (tyScale (-1) y).bind (tyAdd x)
      | _ => tyAdd x y))

inductive Contract where
  | omitted | noK | exact | preservesNoK
  deriving DecidableEq, Repr, Inhabited

inductive ResultSig where
  | ordinary (type : GTy)
  | tracked (contract : Contract)
  deriving Repr, Inhabited

structure MethodSig where
  input : GTy
  result : ResultSig
  deriving Repr, Inhabited

abbrev Bound := List (String × MethodSig)

def top : GTy := .kn .unknown .unknown none

def representative (emptyK : Bool) : Head → GTy
  | .knowledge => .kn .unknown (if emptyK then .known [] else .unknown) none
  | .num => .num
  | .discarded s => .discarded s
  | .pair a b => .pair (representative emptyK a) (representative emptyK b)

def hasKnowledge : Head → Bool
  | .knowledge => true
  | .pair a b => hasKnowledge a || hasKnowledge b
  | _ => false

def selfType (t : GTy) : GTy → GTy
  | .rigid "Self" => t
  | .pair a b => .pair (selfType t a) (selfType t b)
  | u => u

def setBelow : SSet → SSet → Bool
  | _, .unknown => true
  | .known a, .known b => a.all b.contains
  | .unknown, .known _ => false

def below : GTy → GTy → Bool
  | .kn a k f, .kn b j g => setBelow a b && setBelow k j && (g.isNone || f == g)
  | .pair a b, .pair c d => below a c && below b d
  | .num, .num => true
  | .discarded a, .discarded b => a == b
  | _, _ => false

inductive Value where
  | num (c : Int)
  | discarded (c : Int) (reason : String)
  | kn (c : Int) (ts : List Term)
  | pair (v w : Value)

def HasTy : Value → GTy → Prop
  | .num _, .num => True
  | .discarded _ s, .discarded r => s = r
  | .kn c ts, .kn a k f => SCCore.HasTy (.kn c ts) (.kn a k f)
  | .pair v w, .pair t u => HasTy v t ∧ HasTy w u
  | _, _ => False

theorem setBelow_mem {a b} (h : setBelow a b = true) (s) (hs : inSet a s) : inSet b s := by
  cases b with
  | unknown => trivial
  | known ys =>
    cases a with
    | unknown => contradiction
    | known xs =>
      simp [setBelow] at h
      exact h s hs

theorem widen_preserves {v : Value} {t r} (hv : HasTy v t) (hr : below t r = true) :
    HasTy v r := by
  induction v generalizing t r with
  | num c => cases t <;> cases r <;> first | trivial | contradiction
  | discarded c s =>
    cases t <;> cases r <;> try contradiction
    simp_all [HasTy, below]
  | pair v w ih jh =>
    cases t <;> cases r <;> try contradiction
    simp only [below, Bool.and_eq_true] at hr
    exact ⟨ih hv.1 hr.1, jh hv.2 hr.2⟩
  | kn c ts =>
    cases t <;> cases r <;> try contradiction
    rename_i a k f b j g
    simp only [below, Bool.and_eq_true] at hr
    obtain ⟨mem, form⟩ := hasTy_kn_iff.mp hv
    refine hasTy_kn_iff.mpr ⟨fun z hz => inset_mono (setBelow_mem hr.1.1)
      (setBelow_mem hr.1.2) (mem z hz), ?_⟩
    intro l hl
    subst g
    exact form l (by simpa using hr.2)

/-- The actual expression is evaluated before this identity node at dictionary entry. -/
structure Widen where
  actual : GTy
  binder : GTy
  allowed : below actual binder = true

def Widen.eval (_ : Widen) (v : Value) := v

def view (condition : Bool) : Contract → GTy
  | .omitted => top
  | .noK => .kn .unknown (.known []) (some [])
  | .exact => .kn (.known []) (.known []) (some [])
  | .preservesNoK => if condition then .kn .unknown (.known []) (some []) else top

def checkContract (condition : Bool) (c : Contract) : GTy → Bool
  | .kn a k _ =>
    match c with
    | .omitted => true
    | .noK => k == .known []
    | .exact => a == .known [] && k == .known []
    | .preservesNoK => !condition || k == .known []
  | _ => false

theorem contract_view_sound {v t c cond} (hv : HasTy v t)
    (hc : checkContract cond c t = true) : HasTy v (view cond c) := by
  cases t <;> try contradiction
  rename_i a k f
  cases v <;> try contradiction
  rename_i center ts
  have htop : HasTy (.kn center ts) top := widen_preserves hv (by rfl)
  have noK (hk : k = .known []) :
      HasTy (.kn center ts) (.kn .unknown (.known []) (some [])) := by
    subst k
    apply hasTy_kn_iff.mpr
    refine ⟨fun t ht => ?_, ?_⟩
    · exact inset_mono (fun _ _ => trivial) (fun _ h => h) ((hasTy_kn_iff.mp hv).1 t ht)
    · intro l hl
      cases hl
      exact knForm_nil_of_any ts (no_kn_of_empty hv)
  cases c with
  | omitted => exact htop
  | noK => exact noK (by simpa [checkContract] using hc)
  | preservesNoK =>
    cases cond
    · exact htop
    · exact noK (by simpa [checkContract] using hc)
  | exact =>
    simp [checkContract] at hc
    obtain ⟨rfl,rfl⟩ := hc
    have hn := nil_of_hasTy_empty hv
    subst ts
    exact hasTy_kn_iff.mpr ⟨by simp, by simp [knForm]⟩

theorem injected_K_refused (a : SSet) (s : Src) (ss : List Src) (f : Option LinF) :
    checkContract b .noK (.kn a (.known (s::ss)) f) = false ∧
    checkContract true .preservesNoK (.kn a (.known (s::ss)) f) = false := by
  simp [checkContract]

/-- Self positions admit refinements of the head representative. The other
    leaves retain exact equality, including their ordered form. -/
def resultMatches (h : Head) : GTy → GTy → Bool
  | .rigid "Self", t => below t (representative false h)
  | .pair a b, .pair c d => resultMatches h a c && resultMatches h b d
  | t,u => typeEq t u

def wildcardMatches : GTy → GTy → Bool
  | .rigid "Self", .kn .. => true
  | .pair a b, .pair c d => wildcardMatches a c && wildcardMatches b d
  | t,u => typeEq t u

/-- A checked template retains the frozen truncation plan and the open operand
    type at each dispatch. No use site re-runs the template checker. -/
inductive Plan where
  | core (e : Expr) (a b : Plan)
  | unitArg
  | var (x : String)
  | bind (x : String) (a b : Plan)
  | pair (a b : Plan)
  | proj (first : Bool) (a : Plan)
  | drop (reason : String) (a : Plan)
  | trunc (check : TruncationPlan) (a : Plan)
  | app (fn : String) (site : Nat) (args : List GTy) (a : Plan)
  | method (bn mn : String) (receiver actual result : GTy) (a : Plan)
  deriving Inhabited

structure ImplPlan where
  input : GTy
  body : Plan
  alternate : Option (GTy × Plan)
  deriving Inhabited

def unaryPlan (op : Unary) (t : GTy) (a : Plan) : Plan :=
  match op with
  | .fst => .proj true a
  | .snd => .proj false a
  | .drop r => .drop (r.getD "") a
  | .trunc method =>
    let residual := match t with
      | .kn x k _ => x == .unknown || k == .unknown
      | _ => false
    .trunc (if method.isNone && residual then .checkTerms else .accept) a
  | .opaque => .core (.opq 0 (.var 0)) a .unitArg
  | .require => .core (.require (.var 0)) a .unitArg
  | .exact => .core (.requireExact (.var 0)) a .unitArg
  | .scale c => .core (.scale c (.var 0)) a .unitArg

def binaryPlan (op : Binary) (a b : Plan) : Option Plan :=
  match op with
  | .pair => some (.pair a b)
  | .sub => some (.core (.sub (.var 0) (.var 1)) a b)
  | .mul n => some (.core (.mulk n (.var 0) (.var 1)) a b)
  | .add | .independentAdd => some (.core (.add (.var 0) (.var 1)) a b)
  | .runtimeMix => none

structure ModuleEnv where
  funcs : List (String × Template) := []
  dicts : Dicts := []
  bounds : List (String × Bound) := []
  templates : List (String × (String × Plan)) := []
  methods : List ((String × Head × String) × ImplPlan) := []

def wellScoped (Δ : Params) : GTy → Bool
  | .rigid n => (Δ.lookup n).isSome
  | .sealed _ => false
  | .pair a b => wellScoped Δ a && wellScoped Δ b
  | .discarded s => !s.isEmpty
  | _ => true

def elaborate (m : ModuleEnv) (Δ : Params) (Γ : List (String × GTy)) (p : List Nat) :
    TermExpr → Check (GTy × Plan)
  | .lit n => .ok (.num,.core (.lit n) .unitArg .unitArg)
  | .gauss n sd => .ok (.kn (.known [.quantity n]) (.known []) (some []),
      .core (.gauss n sd) .unitArg .unitArg)
  | .knight n lo hi id =>
    if lo ≤ hi then .ok (.kn (.known []) (.known [id.src n]) (some [(id.src n,1)]),
      .core (.knight n lo hi id) .unitArg .unitArg)
    else .error "E314"
  | .var n => do return (← orTypeError (Γ.lookup n),.var n)
  | .letE n a b => do
    let (t,x) ← elaborate m Δ Γ p a
    let (u,y) ← elaborate m Δ ((n,t)::Γ) p b
    return (u,.bind n x y)
  | .unary op a => do
    let (t,x) ← elaborate m Δ Γ p a
    return (← unaryType Δ op t, unaryPlan op t x)
  | .binary op a b => do
    let (t,x) ← elaborate m Δ Γ p a
    let (u,y) ← elaborate m Δ Γ p b
    return (← binaryType p op t u, ← orTypeError (binaryPlan op x y))
  | .app n site args a => do
    let fn ← orTypeError (m.funcs.lookup n)
    unless args.all (wellScoped Δ) do throw "E315"
    let σ ← templateArgs Δ m.dicts fn args
    let (t,x) ← elaborate m Δ Γ p a
    return (← applyTemplate fn σ site p t,.app n site args x)

  | .method bn mn dispatch a => do
    let methods ← orTypeError (m.bounds.lookup bn)
    let sig ← orTypeError (methods.lookup mn)
    match dispatch with
    | some t =>
      unless wellScoped Δ t && evidence Δ m.dicts t bn do throw "E315"
    | none =>
      unless m.dicts.contains (bn,.knowledge) do throw "E315"
    let (arg,x) ← elaborate m Δ Γ p a
    let receiver := dispatch.getD top
    match dispatch with
    | some t =>
      unless typeEq (selfType t sig.input) arg do throw "E315"
    | none =>
      unless wildcardMatches sig.input arg do throw "E315"
    let result := match sig.result with
      | .ordinary t => sealType (selfType receiver t)
      | .tracked c => view (allPrecise Δ arg) c
    return (result,.method bn mn receiver arg result x)


def infer (m : ModuleEnv) (Δ : Params) (Γ : List (String × GTy)) (p : List Nat)
    (e : TermExpr) : Check GTy := Prod.fst <$> elaborate m Δ Γ p e

def abstractItem (m : ModuleEnv) (name : String) (Δ : Params) (x : String)
    (input : GTy) (body : TermExpr) : Check ModuleEnv := do
  if (m.funcs.lookup name).isSome then throw "E315"
  unless (Δ.map Prod.fst).Nodup && wellScoped Δ input do throw "E315"
  unless Δ.all (fun (_, bs) => bs.all fun b => b == "Precise" || (m.bounds.lookup b).isSome)
    do throw "E315"
  let (result,plan) ← elaborate m Δ [(x,input)] [0] body
  return {m with funcs := (name,⟨Δ,input,result⟩)::m.funcs,
                 templates := (name,x,plan)::m.templates}

def registerBound (m : ModuleEnv) (name : String) (methods : Bound) : Check ModuleEnv := do
  let scope : Params := [("Self",[])]
  if name == "Precise" || (m.bounds.lookup name).isSome then throw "E315"
  unless !methods.isEmpty && (methods.map Prod.fst).Nodup do throw "E315"
  for (_,sig) in methods do
    unless wellScoped scope sig.input do throw "E315"
    if let .ordinary t := sig.result then
      unless wellScoped scope t do throw "E315"
  return {m with bounds := (name,methods)::m.bounds}

def checkImplMethod (m : ModuleEnv) (h : Head) (sig : MethodSig) (body : TermExpr) :
    Check ImplPlan := do
  let input := selfType (representative false h) sig.input
  let (result,plan) ← elaborate m [] [("x",input)] [0] body
  match sig.result with
  | .ordinary t => unless resultMatches h t result do throw "E315"
  | .tracked c =>
    unless checkContract (allPrecise [] input) c result do throw "E315"
    if c == .preservesNoK && hasKnowledge h then
      let input' := selfType (representative true h) sig.input
      let .ok (result',alt) := elaborate m [] [("x",input')] [0] body | throw "E315"
      unless checkContract (allPrecise [] input') c result' do throw "E315"
      return ⟨input,plan,some (input',alt)⟩
  return ⟨input,plan,none⟩

def registerImpl (m : ModuleEnv) (bn : String) (h : Head) (bodies : List (String × TermExpr)) :
    Check ModuleEnv := do
  let sigs ← orTypeError (m.bounds.lookup bn)
  if m.dicts.contains (bn,h) then throw "E315"
  unless bodies.length == sigs.length && (bodies.map Prod.fst).Nodup do throw "E315"
  unless bodies.all (fun (name,_) => (sigs.lookup name).isSome) do throw "E315"
  let mut plans := m.methods
  for (mn,body) in bodies do
    let plan ← checkImplMethod m h (← orTypeError (sigs.lookup mn)) body
    plans := ((bn,h,mn),plan)::plans
  return {m with dicts := (bn,h)::m.dicts, methods := plans}

/-- Closed code. A method entry is the only translation that emits widen.
    The separate export annotation records the caller's frozen contract. -/
inductive Instance where
  | zero
  | var (n : String)
  | bind (n : String) (a b : Instance)
  | core (p : List Nat) (op : Expr) (a b : Instance)
  | pair (a b : Instance)
  | proj (first : Bool) (a : Instance)
  | drop (reason : String) (a : Instance)
  | trunc (plan : TruncationPlan) (a : Instance)
  | widen (entry : Widen) (a : Instance)
  | expose (result : GTy) (a : Instance)

def instantiate (m : ModuleEnv) : Nat → (String → GTy) → List Nat → Plan → Check Instance
  | 0, _, _, _ => .error "fuel"
  | fuel+1, σ, p, plan => do
    let inst := instantiate m fuel σ p
    match plan with
    | .unitArg => return .zero
    | .var n => return .var n
    | .core e a b => return .core p e (← inst a) (← inst b)
    | .bind n a b => return .bind n (← inst a) (← inst b)
    | .pair a b => return .pair (← inst a) (← inst b)
    | .proj first a => return .proj first (← inst a)
    | .drop reason a => return .drop reason (← inst a)
    | .trunc check a => return .trunc check (← inst a)
    | .app fn site args a =>
      let t ← orTypeError (m.funcs.lookup fn)
      let (x,b) ← orTypeError (m.templates.lookup fn)
      let actuals := args.map (subst σ p)
      let env := (t.params.map Prod.fst).zip actuals
      let σ' := fun n => (env.lookup n).getD (.rigid n)
      let path := (site+1)::p
      return .expose (subst σ' path t.result)
        (.bind x (← inst a) (← instantiate m fuel σ' path b))
    | .method bn mn receiver actual result a =>
      let h ← orTypeError (head? (subst σ p receiver))
      let impl ← orTypeError (m.methods.lookup (bn,h,mn))
      let t := subst σ p actual
      let (r,b) := if allPrecise [] t then impl.alternate.getD (impl.input,impl.body)
        else (impl.input,impl.body)
      let arg ← inst a
      let arg ← if hasKnowledge h then do
        if he : below t r = true then pure (.widen ⟨t,r,he⟩ arg) else throw "E315"
        else pure arg
      return .expose (subst σ p result)
        (.bind "x" arg (← instantiate m fuel GTy.rigid p b))

def eraseVal : Value → Val
  | .num c | .discarded c _ => .num c
  | .kn c ts => .kn c ts
  | .pair a b => .pair (eraseVal a) (eraseVal b)

def eraseTy : GTy → Ty
  | .kn a k f => .kn a k f
  | .pair a b => .pair (eraseTy a) (eraseTy b)
  | _ => .num

def liftVal : Val → Value
  | .num c => .num c
  | .kn c ts => .kn c ts
  | .pair a b => .pair (liftVal a) (liftVal b)

theorem erase_hasTy {v t} (hv : HasTy v t) : SCCore.HasTy (eraseVal v) (eraseTy t) := by
  induction v generalizing t with
  | pair _ _ ia ib =>
    cases t <;> try contradiction
    exact ⟨ia hv.1,ib hv.2⟩
  | _ => cases t <;> first | contradiction | trivial | exact hv

theorem lift_hasTy {v t} (hv : SCCore.HasTy v t) : HasTy (liftVal v) (ofCore t) := by
  induction v generalizing t with
  | pair _ _ ia ib =>
    cases t <;> try contradiction
    exact ⟨ia hv.1,ib hv.2⟩
  | _ => cases t <;> first | contradiction | trivial | exact hv

theorem erase_lift (v : Val) : eraseVal (liftVal v) = v := by
  induction v <;> simp_all [eraseVal,liftVal]

inductive RunError where
  | core (err : Err)
  | truncation
  deriving DecidableEq, Repr

abbrev Run := Except RunError
abbrev Oracle := Nat → Val → Val

def runPrim (o : Oracle) (p : List Nat) (e : Expr) (a b : Value) : Run Value :=
  match SCCore.eval o [] 4 [(0,eraseVal a),(1,eraseVal b)] p e with
  | .error er => .error (.core er)
  | .ok v => .ok (liftVal v)

def eval (o : Oracle) (ρ : List (String × Value)) : Instance → Run Value
  | .zero => return .num 0
  | .var n => match ρ.lookup n with | some v => .ok v | _ => .error (.core .stuck)
  | .core p op a b => do runPrim o p op (← eval o ρ a) (← eval o ρ b)
  | .bind n a b => do eval o ((n,← eval o ρ a)::ρ) b
  | .pair a b => do return .pair (← eval o ρ a) (← eval o ρ b)
  | .proj first a => do
    let .pair x y ← eval o ρ a | throw (.core .stuck)
    return if first then x else y
  | .drop reason a => do
    match ← eval o ρ a with
    | .num c | .discarded c _ | .kn c _ => return .discarded c reason
    | .pair .. => throw (.core .stuck)
  | .trunc plan a => do
    let v ← eval o ρ a
    match plan.run (terms (eraseVal v)) with
    | .ok _ => return v
    | .error _ => throw .truncation
  | .widen w a => do return w.eval (← eval o ρ a)
  | .expose _ a => eval o ρ a

/-- The executed path to a residual guard. A right operand or let body is
    reachable only after its predecessor returns a value. -/
def GuardReached (o : Oracle) (ρ : List (String × Value)) : Instance → Prop
  | .zero | .var _ => False
  | .core _ _ a b | .pair a b =>
    GuardReached o ρ a ∨ (∃ v, eval o ρ a = .ok v) ∧ GuardReached o ρ b
  | .bind n a b =>
    GuardReached o ρ a ∨ ∃ v, eval o ρ a = .ok v ∧ GuardReached o ((n,v)::ρ) b
  | .proj _ a | .drop _ a | .widen _ a | .expose _ a => GuardReached o ρ a
  | .trunc p a => GuardReached o ρ a ∨
    ∃ v, eval o ρ a = .ok v ∧ p = .checkTerms ∧ terms (eraseVal v) ≠ []

theorem bind_truncation_iff (r : Run α) (k : α → Run β) :
    (r >>= k) = .error .truncation ↔
      r = .error .truncation ∨ ∃ v, r = .ok v ∧ k v = .error .truncation := by
  cases r <;> simp [bind, Except.bind]

theorem eval_truncation_iff (o : Oracle) (ρ : List (String × Value)) (c : Instance) :
    eval o ρ c = .error .truncation ↔ GuardReached o ρ c := by
  induction c generalizing ρ with
  | zero => simp [eval,GuardReached,Pure.pure,Except.pure]
  | var n => simp only [eval,GuardReached]; split <;> simp
  | bind n a b ia ib => simp only [eval,GuardReached,bind_truncation_iff,ia,ib]
  | core p op a b ia ib =>
    have hp (v w : Value) : runPrim o p op v w ≠ .error .truncation := by
      unfold runPrim
      split <;> simp
    simp [eval,GuardReached,bind_truncation_iff,hp,ia,ib,exists_and_right]
  | pair a b ia ib =>
    simp [eval,GuardReached,bind_truncation_iff,ia,ib,Pure.pure,Except.pure,exists_and_right]
  | proj first a ih =>
    simp only [eval,GuardReached,bind_truncation_iff,ih]
    apply or_iff_left_of_imp
    rintro ⟨v,_,h⟩
    cases v <;> cases h
  | drop reason a ih =>
    simp only [eval,GuardReached,bind_truncation_iff,ih]
    apply or_iff_left_of_imp
    rintro ⟨v,_,h⟩
    cases v <;> cases h
  | trunc plan a ih =>
    simp only [eval,GuardReached,bind_truncation_iff,ih]
    apply or_congr_right
    apply exists_congr
    intro v
    apply and_congr_right'
    cases plan <;> cases terms (eraseVal v) <;> simp [TruncationPlan.run,Pure.pure,Except.pure] <;> rfl
  | widen w a ih => simp [eval,GuardReached,bind_truncation_iff,ih,Pure.pure,Except.pure]
  | expose _ a ih => exact ih ρ

/-- Closed typing at an export. Empty K can establish an empty form even when
    the inferred raw form was unknown. The entry order itself is unchanged. -/
inductive Export : GTy → GTy → Prop where
  | widen {t u} : below t u = true → Export t u
  | contract {t c b} : checkContract b c t = true → Export t (view b c)
  | pair {a b c d} : Export a c → Export b d → Export (.pair a b) (.pair c d)

theorem export_preserves {v t u} (h : Export t u) (hv : HasTy v t) : HasTy v u := by
  induction h generalizing v with
  | widen h => exact widen_preserves hv h
  | contract h => exact contract_view_sound hv h
  | pair _ _ ih jh =>
    cases v <;> try contradiction
    exact ⟨ih hv.1,jh hv.2⟩

abbrev Decls := List (Nat × Int × Int)
abbrev Ctx := List (String × GTy)

/-- Typing derivations for instantiated SC. The primitive premise is the
    original executable SC judgement at the two child types. Instantiation
    preserving this judgement for every accepted module is ADR-033(e). -/
inductive Typed (occ : Decls) : Ctx → Instance → GTy → Prop where
  | zero : Typed occ Γ .zero .num
  | var : Γ.lookup n = some t → Typed occ Γ (.var n) t
  | core : Typed occ Γ a t → Typed occ Γ b u →
      SCCore.typeOf [] 4 [(0,eraseTy t),(1,eraseTy u)] p e = some r →
      (∀ k ∈ knights e, k ∈ occ) → Typed occ Γ (.core p e a b) (ofCore r)
  | bind : Typed occ Γ a t → Typed occ ((n,t)::Γ) b u → Typed occ Γ (.bind n a b) u
  | pair : Typed occ Γ a t → Typed occ Γ b u → Typed occ Γ (.pair a b) (.pair t u)
  | proj : Typed occ Γ a (.pair t u) → Typed occ Γ (.proj f a) (if f then t else u)
  | drop : Typed occ Γ a t → (boundaryScalar t).isOk → s ≠ "" →
      Typed occ Γ (.drop s a) (.discarded s)
  | trunc : Typed occ Γ a t → Typed occ Γ (.trunc plan a) t
  | widen : Typed occ Γ a t → below t w.actual = true → Typed occ Γ (.widen w a) w.binder
  | expose : Typed occ Γ a t → Export t u → Typed occ Γ (.expose u a) u

def Good (occ : Decls) (t : GTy) (v : Value) := HasTy v t ∧ NamedOK occ (eraseVal v)

def GoodEnv (occ : Decls) (Γ : Ctx) (ρ : List (String × Value)) :=
  ∀ n t, Γ.lookup n = some t → ∃ v, ρ.lookup n = some v ∧ Good occ t v

def Safe (P : α → Prop) : Run α → Prop
  | .ok x => P x
  | .error (.core .fuel) | .error .truncation => True
  | .error _ => False

theorem safe_bind {r : Run α} {k : α → Run β} {P : α → Prop} {Q : β → Prop}
    (h : Safe P r) (hk : ∀ v, P v → Safe Q (k v)) : Safe Q (r >>= k) := by
  cases r with
  | ok v => exact hk v h
  | error e => cases e with
    | truncation => trivial
    | core e => cases e <;> first | trivial | contradiction

theorem goodEnv_cons {occ Γ ρ n t v} (he : GoodEnv occ Γ ρ) (hv : Good occ t v) :
    GoodEnv occ ((n,t)::Γ) ((n,v)::ρ) := by
  intro x u hx
  by_cases h : x = n
  · subst x
    simp at hx
    subst u
    exact ⟨v,by simp,hv⟩
  · have hn : (x == n) = false := beq_eq_false_iff_ne.mpr h
    simpa [List.lookup_cons,hn] using he x u (by simpa [List.lookup_cons,hn] using hx)

theorem instance_sound {occ Γ code t} (ht : Typed occ Γ code t) (hc : Consistent occ)
    (o : Oracle) (ho : OrcOK o) {ρ} (henv : GoodEnv occ Γ ρ) :
    Safe (Good occ t) (eval o ρ code) := by
  induction ht generalizing ρ with
  | zero => exact ⟨trivial,by intro z hz; contradiction⟩
  | var hx =>
    obtain ⟨v,hρ,hv⟩ := henv _ _ hx
    simpa [eval,hρ,Safe] using hv
  | core _ _ hprim hocc ia ib =>
    apply safe_bind (ia henv)
    intro a ha
    apply safe_bind (ib henv)
    intro b hb
    have he := SCCore.EnvRel.cons (x := 0) (erase_hasTy ha.1) ha.2
      (.cons (x := 1) (erase_hasTy hb.1) hb.2 .nil)
    rcases SCCore.sc_sound o ho [] occ hc (by simp) 4 _ _ _ _ _ he hocc hprim with h | ⟨v,h,hv,hn⟩
    · simp [runPrim,h,Safe]
    · exact (by simpa [runPrim,h,Safe,Good,erase_lift] using And.intro (lift_hasTy hv) hn)
  | bind _ _ ia ib => exact safe_bind (ia henv) fun _ hv => ib (goodEnv_cons henv hv)
  | pair _ _ ia ib =>
    apply safe_bind (ia henv)
    intro a ha
    apply safe_bind (ib henv)
    intro b hb
    refine ⟨⟨ha.1,hb.1⟩,?_⟩
    intro z hz
    rcases List.mem_append.mp hz with h | h
    · exact ha.2 z h
    · exact hb.2 z h
  | @proj _ _ _ _ flag _ ih =>
    apply safe_bind (ih henv)
    intro v hv
    cases v <;> try exact False.elim hv.1
    rename_i a b
    cases flag <;> refine ⟨?_,?_⟩
    · exact hv.1.2
    · intro z hz; exact hv.2 z (List.mem_append_right _ hz)
    · exact hv.1.1
    · intro z hz; exact hv.2 z (List.mem_append_left _ hz)
  | @drop _ _ t _ _ hs _ ih =>
    apply safe_bind (ih henv)
    intro v hv
    cases v <;> try exact ⟨rfl,by intro z hz; contradiction⟩
    rename_i a b
    have hval := hv.1
    cases t <;> contradiction
  | trunc _ ih =>
    apply safe_bind (ih henv)
    intro v hv
    split <;> first | exact hv | trivial
  | widen _ hactual ih =>
    apply safe_bind (ih henv)
    intro v hv
    exact ⟨widen_preserves (widen_preserves hv.1 hactual) (Widen.allowed _),hv.2⟩
  | @expose _ a _ _ _ h ih =>
    have aux := ih henv
    unfold eval
    cases he : eval o ρ a with
    | ok v => rw [he] at aux; exact ⟨export_preserves h aux.1,aux.2⟩
    | error e => rw [he] at aux; cases e with
      | truncation => trivial
      | core e => cases e <;> first | trivial | contradiction


theorem frozen_contract_sound {Δ σ} (closing : Closing Δ σ) {p input c v t}
    (hv : HasTy v t)
    (hi : checkContract (allPrecise [] (subst σ p input)) c t = true) :
    HasTy v (view (allPrecise Δ input) c) := by
  cases c with
  | omitted | exact | noK =>
    cases t <;> try contradiction
    exact contract_view_sound hv hi
  | preservesNoK =>
    cases hb : allPrecise Δ input with
    | true =>
      rw [allPrecise_subst closing p input hb] at hi
      exact contract_view_sound hv hi
    | false =>
      cases t <;> try contradiction
      exact widen_preserves hv (by rfl)

theorem impl_noK_refused {m h sigInput body a s ss f plan}
    (ht : elaborate m [] [("x",selfType (representative false h) sigInput)] [0] body =
      .ok (.kn a (.known (s::ss)) f,plan)) :
    checkImplMethod m h ⟨sigInput,.tracked .noK⟩ body = .error "E315" := by
  simp [checkImplMethod,ht,Except.bind,bind,checkContract] <;> rfl

theorem impl_conditional_top_refused {m h sigInput body a s ss f plan}
    (premise : allPrecise [] (selfType (representative false h) sigInput) = true)
    (ht : elaborate m [] [("x",selfType (representative false h) sigInput)] [0] body =
      .ok (.kn a (.known (s::ss)) f,plan)) :
    checkImplMethod m h ⟨sigInput,.tracked .preservesNoK⟩ body = .error "E315" := by
  simp [checkImplMethod,ht,premise,Except.bind,bind,checkContract] <;> rfl

theorem impl_preservesNoK_refused {m h sigInput body a s ss f plan result topPlan}
    (hk : hasKnowledge h = true)
    (ht : elaborate m [] [("x",selfType (representative false h) sigInput)] [0] body =
      .ok (result,topPlan))
    (premise : allPrecise [] (selfType (representative true h) sigInput) = true)
    (hi : elaborate m [] [("x",selfType (representative true h) sigInput)] [0] body =
      .ok (.kn a (.known (s::ss)) f,plan)) :
    checkImplMethod m h ⟨sigInput,.tracked .preservesNoK⟩ body = .error "E315" := by
  simp [checkImplMethod,ht,Except.bind,bind,hk,hi,premise,checkContract]
  repeat' split <;> try rfl

theorem opaque_refused_at_require (m Δ Γ p a t) :
    infer m Δ Γ p (.unary .require (.unary .opaque a)) ≠ .ok t := by
  simp only [infer,elaborate]
  cases elaborate m Δ Γ p a with
  | error e => simp [Functor.map,Except.map,bind,Except.bind]
  | ok v => cases v; simp [Functor.map,Except.map,bind,Except.bind,unaryType,requireType,reqOK,
      Pure.pure,Except.pure]

theorem safe_never_core_error {P : α → Prop} {r : Run α} (h : Safe P r)
    {e : Err} (he : e ≠ .fuel) : r ≠ .error (.core e) := by
  intro hr
  subst r
  cases e <;> contradiction

/-- Executable validation of a closed derivation. Its proof component is erased
    by Lean. It checks a previously selected body at the dictionary binder,
    including the frozen export node and residual plan. -/
def exportProof (t u : GTy) : Option (PLift (Export t u)) :=
  if h : below t u = true then some ⟨.widen h⟩ else
  match t,u with
  | .pair a b, .pair c d => do
    let x ← exportProof a c
    let y ← exportProof b d
    return ⟨.pair x.down y.down⟩
  | t,u => do
    let tryContract (c : Contract) := do
      if hc : checkContract true c t = true then
        if hu : view true c = u then some ⟨hu ▸ Export.contract hc⟩ else none
      else none
    tryContract .noK <|> tryContract .exact

def verifyInstance (occ : Decls) (Γ : Ctx) :
    (e : Instance) → Option { t // Typed occ Γ e t }
  | .zero => return ⟨.num,.zero⟩
  | .var n => do
    match h : Γ.lookup n with
    | some t => return ⟨t,.var h⟩
    | none => none
  | .bind n a b => do
    let ⟨t,ht⟩ ← verifyInstance occ Γ a
    let ⟨u,hu⟩ ← verifyInstance occ ((n,t)::Γ) b
    return ⟨u,.bind ht hu⟩
  | .core p op a b => do
    let ⟨t,ht⟩ ← verifyInstance occ Γ a
    let ⟨u,hu⟩ ← verifyInstance occ Γ b
    match h : SCCore.typeOf [] 4 [(0,eraseTy t),(1,eraseTy u)] p op with
    | none => none
    | some r =>
      if hk : ∀ k ∈ knights op, k ∈ occ then return ⟨ofCore r,.core ht hu h hk⟩
      else none
  | .pair a b => do
    let ⟨t,ht⟩ ← verifyInstance occ Γ a
    let ⟨u,hu⟩ ← verifyInstance occ Γ b
    return ⟨.pair t u,.pair ht hu⟩
  | .proj _first a => do
    let ⟨.pair _ _,ht⟩ ← verifyInstance occ Γ a | none
    return ⟨_,.proj ht⟩
  | .drop s a => do
    let ⟨t,ht⟩ ← verifyInstance occ Γ a
    if hs : (boundaryScalar t).isOk ∧ s ≠ "" then return ⟨_,.drop ht hs.1 hs.2⟩
    else none
  | .trunc _ a => do
    let ⟨t,ht⟩ ← verifyInstance occ Γ a
    return ⟨t,.trunc ht⟩
  | .widen w a => do
    let ⟨t,ht⟩ ← verifyInstance occ Γ a
    if he : below t w.actual = true then return ⟨_,.widen ht he⟩ else none
  | .expose u a => do
    let ⟨t,ht⟩ ← verifyInstance occ Γ a
    let proof ← exportProof t u
    return ⟨u,.expose ht proof.down⟩

structure CheckedRun (occ : Decls) (t : GTy) where
  code : Instance
  typed : Typed occ [] code t

def instanceOf (m : ModuleEnv) (fuel : Nat) (e : TermExpr) : Check (GTy × Instance) := do
  let (t,plan) ← elaborate m [] [] [] e
  return (t,.expose t (← instantiate m fuel GTy.rigid [] plan))

def certify (occ : Decls) (t : GTy) (code : Instance) : Check (CheckedRun occ t) := do
  let some ⟨u,hu⟩ := verifyInstance occ [] code | throw "E315"
  if he : u = t then return ⟨code,he ▸ hu⟩ else throw "E315"

def prepareRun (m : ModuleEnv) (occ : Decls) (fuel : Nat) (e : TermExpr) :
    Check ((t : GTy) × CheckedRun occ t) := do
  let (t,code) ← instanceOf m fuel e
  return ⟨t,← certify occ t code⟩

/-- Executable judgement for a closed, instantiated derivation. The wire
    judgement checks all open templates even if the entry never calls them. -/
def typeOf (m : ModuleEnv) (occ : Decls) (fuel : Nat) (e : TermExpr) : Check GTy :=
  Sigma.fst <$> prepareRun m occ fuel e

def run (o : Oracle) (m : ModuleEnv) (fuel : Nat) (e : TermExpr) : Run Value :=
  match instanceOf m fuel e with
  | .ok (_,code) => eval o [] code
  | .error "fuel" => .error (.core .fuel)
  | .error _ => .error (.core .stuck)

theorem certify_code {occ t code r} (h : certify occ t code = .ok r) : r.code = code := by
  unfold certify at h
  split at h <;> try contradiction
  split at h <;> try contradiction
  cases h
  rfl

theorem certified_run_safe {m occ fuel e t} (ht : typeOf m occ fuel e = .ok t) (hc : Consistent occ)
    (o : Oracle) (ho : OrcOK o) : Safe (Good occ t) (run o m fuel e) := by
  cases hi : instanceOf m fuel e with
  | error err => simp [typeOf,prepareRun,hi,bind,Except.bind,Functor.map,Except.map] at ht
  | ok pair =>
    obtain ⟨u,code⟩ := pair
    cases hr : certify occ u code with
    | error err => simp [typeOf,prepareRun,hi,hr,bind,Except.bind,Functor.map,Except.map] at ht
    | ok cert =>
      simp [typeOf,prepareRun,hi,hr,bind,Except.bind,Functor.map,Except.map,Pure.pure,Except.pure] at ht
      subst t
      simp only [run,hi]
      rw [← certify_code hr]
      exact instance_sound cert.typed hc o ho (by intro n t h; simp at h)

/-- R7. The third outcome carries the instantiated code and evidence that
    evaluation reached a checkTerms guard with a nonempty runtime term list. -/
theorem sc_sound {m occ fuel e t} (ht : typeOf m occ fuel e = .ok t) (hc : Consistent occ)
    (o : Oracle) (ho : OrcOK o) :
    run o m fuel e = .error (.core .fuel) ∨
    (∃ v, run o m fuel e = .ok v ∧ Good occ t v) ∨
    (run o m fuel e = .error .truncation ∧
      ∃ code, instanceOf m fuel e = .ok (t,code) ∧ GuardReached o [] code) := by
  have hs := certified_run_safe ht hc o ho
  cases hr : run o m fuel e with
  | ok v => rw [hr] at hs; exact Or.inr (Or.inl ⟨v,rfl,hs⟩)
  | error er =>
    rw [hr] at hs
    cases er with
    | core er => cases er <;> first | exact Or.inl rfl | contradiction
    | truncation =>
      refine Or.inr (Or.inr ⟨rfl,?_⟩)
      cases hi : instanceOf m fuel e with
      | error err => simp [typeOf,prepareRun,hi,bind,Except.bind,Functor.map,Except.map] at ht
      | ok pair =>
        obtain ⟨u,code⟩ := pair
        cases hv : certify occ u code <;>
          simp [typeOf,prepareRun,hi,hv,bind,Except.bind,Functor.map,Except.map,
            Pure.pure,Except.pure] at ht
        subst t
        exact ⟨code,rfl,(eval_truncation_iff _ _ _).mp (by simpa [run,hi] using hr)⟩

theorem require_never_imprecise {m occ fuel a t} (hc : Consistent occ)
    (o : Oracle) (ho : OrcOK o) (ht : typeOf m occ fuel (.unary .require a) = .ok t) :
    run o m fuel (.unary .require a) ≠ .error (.core .imprecise) :=
  safe_never_core_error (certified_run_safe ht hc o ho) (by decide)

theorem requireExact_never_imprecise {m occ fuel a t} (hc : Consistent occ)
    (o : Oracle) (ho : OrcOK o) (ht : typeOf m occ fuel (.unary .exact a) = .ok t) :
    run o m fuel (.unary .exact a) ≠ .error (.core .imprecise) :=
  safe_never_core_error (certified_run_safe ht hc o ho) (by decide)

theorem consistent_never_conflict {m occ fuel e t} (hc : Consistent occ)
    (o : Oracle) (ho : OrcOK o) (ht : typeOf m occ fuel e = .ok t) :
    run o m fuel e ≠ .error (.core .conflict) :=
  safe_never_core_error (certified_run_safe ht hc o ho) (by decide)

theorem sc_sound_of_guard_success {m occ fuel e t} (ht : typeOf m occ fuel e = .ok t)
    (hc : Consistent occ) (o : Oracle) (ho : OrcOK o) (hg : run o m fuel e ≠ .error .truncation) :
    run o m fuel e = .error (.core .fuel) ∨ ∃ v, run o m fuel e = .ok v ∧ Good occ t v := by
  have h := certified_run_safe ht hc o ho
  cases he : run o m fuel e with
  | ok v => rw [he] at h; exact Or.inr ⟨v,rfl,h⟩
  | error er =>
    rw [he] at h hg
    cases er with
    | truncation => contradiction
    | core er => cases er <;> first | exact Or.inl rfl | contradiction

/-- The accepted residual-truncation witness reaches E350. Both the judgement
    and the execution reduce in the kernel. -/
def residualWitness : Check (GTy × Run Value) := do
  let m ← registerBound {} "Cut" [("m",⟨.rigid "Self",.tracked .omitted⟩)]
  let m ← registerImpl m "Cut" .knowledge [("m",.unary (.trunc none) (.var "x"))]
  let e := TermExpr.method "Cut" "m" none (.unary (.scale 0) (.knight 2 0 1 .quantity))
  let ⟨t,r⟩ ← prepareRun m [(2,0,1)] 12 e
  return (t,eval oracle [] r.code)

theorem residual_trunc_counterexample :
    residualWitness = .ok (top,.error .truncation) := by rfl

/-! ### ADR-033 Obligation (e): Monomorphization preserves source liveness & refusals -/

theorem mapPath_releasing (p : List Nat) (s : Src) :
    (mapPath p s).releasing = s.releasing := by
  cases s <;> rfl

theorem mapPath_of_releasing {p : List Nat} {s : Src} (h : s.releasing = true) :
    mapPath p s = s := by
  cases s <;> simp [Src.releasing, mapPath] at h ⊢

abbrev mapForm (p : List Nat) (l : LinF) : LinF :=
  l.map (fun e => (mapPath p e.1, e.2))

theorem mapForm_append (p : List Nat) (a b : LinF) :
    mapForm p (a ++ b) = mapForm p a ++ mapForm p b := by
  simp [mapForm, List.map_append]

theorem filter_rel_mapForm (p : List Nat) (l : LinF) :
    (mapForm p l).filter (fun e => e.1.releasing) = l.filter (fun e => e.1.releasing) := by
  induction l with
  | nil => simp [mapForm]
  | cons e r ih =>
    unfold mapForm at ih ⊢
    cases hr : e.1.releasing
    · simp [List.filter_cons, mapPath_releasing, hr, ih]
    · simp [List.filter_cons, mapPath_releasing, hr, mapPath_of_releasing hr, ih]

theorem filter_nonrel_mapForm (p : List Nat) (l : LinF) :
    (mapForm p l).filter (fun e => !e.1.releasing) =
      mapForm p (l.filter (fun e => !e.1.releasing)) := by
  induction l with
  | nil => simp [mapForm]
  | cons e r ih =>
    unfold mapForm at ih ⊢
    cases hr : e.1.releasing <;> simp [List.filter_cons, mapPath_releasing, hr, ih]

theorem mapForm_id_of_all_rel (p : List Nat) (m : LinF)
    (hm : ∀ x ∈ m, x.1.releasing = true) : mapForm p m = m := by
  induction m with
  | nil => simp [mapForm]
  | cons e r ih =>
    have he : e.1.releasing = true := hm e (by simp)
    have hr := ih (fun x hx => hm x (by simp [hx]))
    unfold mapForm at hr ⊢
    simp [List.map_cons, mapPath_of_releasing he, hr]

/-- Path-tail instantiation (`mapPath p`) commutes structurally with `normF`:
    releasing sources (`quantity` and `io`) are path-invariant, and
    non-releasing residues preserve their order and coefficients. -/
theorem normF_mapPath (p : List Nat) (l : LinF) :
    normF (mapForm p l) = mapForm p (normF l) := by
  unfold normF
  rw [filter_rel_mapForm, filter_nonrel_mapForm, mapForm_append]
  have hall : ∀ x ∈ ((l.filter (fun e => e.1.releasing)).foldl (fun acc e => insertR e acc) []).filter
      (fun e => e.2 != 0), x.1.releasing = true := by
    intro x hx
    rw [List.mem_filter] at hx
    exact foldl_rel (l.filter (fun e => e.1.releasing)) []
      (fun y hy => by simpa using (List.mem_filter.mp hy).2) (by simp) x hx.1
  rw [mapForm_id_of_all_rel p _ hall]

theorem any_nonzero_mapForm (p : List Nat) (l : LinF) :
    (mapForm p l).any (fun e => e.2 != 0) = l.any (fun e => e.2 != 0) := by
  induction l with
  | nil => simp [mapForm]
  | cons e r ih =>
    unfold mapForm at ih ⊢
    simp only [List.map_cons, List.any_cons, ih]

/-- Path-tail instantiation preserves Knightian liveness identically. -/
theorem live_mapPath_eq (p : List Nat) (l : LinF) :
    live (mapForm p l) = live l := by
  unfold live
  rw [normF_mapPath, any_nonzero_mapForm]

theorem mapSet_eq_empty_iff (p : List Nat) (k : SSet) :
    mapSet p k = .known [] ↔ k = .known [] := by
  cases k with
  | unknown => simp [mapSet]
  | known xs => cases xs <;> simp [mapSet]

theorem reqOK_mapPath_eq (p : List Nat) (k : SSet) (f : Option LinF) :
    reqOK (mapSet p k) (f.map (mapForm p)) = reqOK k f := by
  unfold reqOK
  have h1 : decide (mapSet p k = .known []) = decide (k = .known []) :=
    decide_eq_decide.mpr (mapSet_eq_empty_iff p k)
  rw [h1]
  cases f with
  | none => rfl
  | some l => simp [live_mapPath_eq]

/-- ADR-033(e): template instantiation preserves exact `require` acceptance
    and `E314` refusal on every tracked `Knowledge` type. -/
theorem adr033_e_require_tracked_eq (Δ : Params) (σ : String → GTy)
    (p : List Nat) (a k : SSet) (f : Option LinF) :
    requireType [] (subst σ p (.kn a k f)) = requireType Δ (.kn a k f) := by
  simp only [subst, requireType]
  change (if reqOK (mapSet p k) (f.map (mapForm p)) then Except.ok GTy.num else Except.error "E314") =
    (if reqOK k f then Except.ok GTy.num else Except.error "E314")
  rw [reqOK_mapPath_eq]

/-- ADR-033(e): template instantiation preserves exact `requireExact`
    acceptance and `E230` refusal on every tracked `Knowledge` type. -/
theorem adr033_e_requireExact_tracked_eq (Δ : Params) (σ : String → GTy)
    (p : List Nat) (a k : SSet) (f : Option LinF) :
    unaryType [] .exact (subst σ p (.kn a k f)) = unaryType Δ .exact (.kn a k f) := by
  simp only [subst, unaryType]
  cases a <;> cases k <;> simp [mapSet]
  case known.known xs ys => cases xs <;> cases ys <;> simp [mapSet]

/-- ADR-033(e): under any closing type-argument substitution, every
    `require` accepted in the template remains accepted at instantiation. -/
theorem adr033_e_require_closing_preserved {Δ : Params} {σ : String → GTy}
    (h : Closing Δ σ) (p : List Nat) (t : GTy)
    (ht : requireType Δ t = .ok .num) :
    requireType [] (subst σ p t) = .ok .num := by
  cases t with
  | num => exact ht
  | discarded _ => exact ht
  | pair _ _ => simp [requireType] at ht
  | sealed _ => simp [requireType] at ht
  | rigid n =>
    simp only [requireType] at ht
    by_cases hp : precise Δ (.rigid n) = true
    · exact precise_subst_require h hp p
    · simp [hp] at ht
  | kn a k f =>
    rw [adr033_e_require_tracked_eq Δ σ p a k f]
    exact ht

end Generic
end SCCore
