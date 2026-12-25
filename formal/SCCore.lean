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

  E11 (ADR-033 decision 9; spec `docs/compiler/SC_GENERIC_SHAPE_P1.md` §8):
  generic items (`GItem`: item-level `tabs` arity, `where` obligations),
  use-site explicit application (`.gcall site f args a`, the elaborated
  `e [τ]`), bound-method holes (`.mcall tv m a`, minimal P `PreservesNoK`
  only), type substitution, and obligation (e) (monomorphization preserves
  typing and source sets). `Ty.tvar`: a free type variable (caller params,
  substitutable). A call instantiates by substituting the explicit
  arguments into the body before typing it, so caller and callee indices
  never share a namespace frame; no expression binds a type variable
  (abstraction is item-level only), so substitution never captures.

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
  /-- E11: a free type variable, bound by the nearest enclosing item `tabs`
      (spec §8.3). Sets range over `Src`, never over type variables. -/
  | tvar (α : Nat)
  deriving DecidableEq, Repr

/-- E11: type substitution (monomorphization acts on types). Sets and forms
    range over `Src`, so they are untouched: only the `tvar`/pair skeleton
    substitutes. -/
def substTy (σ : Nat → Ty) : Ty → Ty
  | .num => .num
  | .kn a k f => .kn a k f
  | .pair t u => .pair (substTy σ t) (substTy σ u)
  | .tvar α => σ α

/-- E11: well-scopedness of a type against a `tabs` arity (`nv`): every free
    variable is bound. Scope refusal lives in E12 (Core Lint); here it is a
    predicate with a preservation lemma. -/
def WFT : Nat → Ty → Prop
  | _, .num => True
  | _, .kn _ _ _ => True
  | nv, .pair t u => WFT nv t ∧ WFT nv u
  | nv, .tvar α => α < nv

theorem substTy_WFT {nv nv' : Nat} (σ : Nat → Ty)
    (hσ : ∀ α, α < nv → WFT nv' (σ α)) {τ : Ty} (h : WFT nv τ) :
    WFT nv' (substTy σ τ) := by
  induction τ with
  | num => exact trivial
  | kn _ _ _ => exact trivial
  | pair t u iht ihu => exact ⟨iht h.1, ihu h.2⟩
  | tvar α => exact hσ α h

/-- E11: substitution composition. -/
theorem substTy_comp (ς₂ ς₁ : Nat → Ty) (τ : Ty) :
    substTy ς₂ (substTy ς₁ τ) = substTy (fun α => substTy ς₂ (ς₁ α)) τ := by
  induction τ with
  | num => rfl
  | kn _ _ _ => rfl
  | pair t u iht ihu => simp [substTy, iht, ihu]
  | tvar α => rfl

/-- E11: `substTy` is the identity on well-scoped types when the substitution
    fixes every bound index. In particular a substitution never captures:
    there is no expression-level type binder to capture under (spec §8.3),
    so fixing the free indices fixes the type. -/
theorem substTy_scoped {nv : Nat} (σ : Nat → Ty)
    (hσ : ∀ α, α < nv → σ α = .tvar α) {τ : Ty} (h : WFT nv τ) :
    substTy σ τ = τ := by
  induction τ with
  | num => rfl
  | kn _ _ _ => rfl
  | pair t u iht ihu => simp [substTy, iht h.1, ihu h.2]
  | tvar α => exact hσ α h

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

/-- E11: the minimal contract language (spec §8.1): exactly one contract.
    `preservesNoK` on a bound method: if no operand carries a Knightian
    source, neither does the result. Future contracts are new constructors
    with their own typing rules (E12+). -/
inductive Contract where
  | preservesNoK
  deriving DecidableEq, Repr

/-- E11: one `where` obligation: type variable `tv` satisfies contract `c`. -/
structure GBound where
  tv : Nat
  c : Contract
  deriving DecidableEq, Repr

/-- E11: lookup of a bound method's contract in the `where` clause. -/
def boundOf : List GBound → Nat → Option Contract
  | [], _ => none
  | b :: bs, tv => if b.tv = tv then some b.c else boundOf bs tv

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
  /-- E11: elaborated use-site `e [τ, …]` (spec §1): call of generic item `f`
      with explicit type arguments `args` and value argument `a`. Types are
      erased at run time; `args` never reach `eval`. -/
  | gcall (site f : Nat) (args : List Ty) (a : Expr)
  /-- E11: bound-method hole (spec §8.2): method `m` of the bound on `tv`
      applied to `a`. `tv` indexes the `where` clause (rigid under
      substitution); `m` indexes the bound's method set. -/
  | mcall (tv m : Nat) (a : Expr)
  deriving DecidableEq, Repr

/-- E11: a generic item: item-level `tabs` (`nparams` binders, spec §1) with
    its `where` obligations and body (one value argument at variable 0).
    Monomorphization substitutes the `nparams` indices; lowering happens
    after. -/
structure GItem where
  nparams : Nat
  bounds : List GBound
  body : Expr
  deriving DecidableEq, Repr

/-- E11: item well-formedness (scope): every `where` entry constrains one of
    the item's own `tabs` parameters. -/
def GItem.WF (g : GItem) : Prop := ∀ b ∈ g.bounds, b.tv < g.nparams

/-- E11: expression substitution (monomorphization acts on `tvar`/pair
    skeletons and `gcall` arguments). `mcall` indices are rigid: the bound
    they name is resolved at linking, not by substitution. -/
def substExpr (σ : Nat → Ty) : Expr → Expr
  | .lit v => .lit v
  | .knight n lo hi id => .knight n lo hi id
  | .gauss n sd => .gauss n sd
  | .var x => .var x
  | .let_ x e b => .let_ x (substExpr σ e) (substExpr σ b)
  | .add a b => .add (substExpr σ a) (substExpr σ b)
  | .sub a b => .sub (substExpr σ a) (substExpr σ b)
  | .scale c a => .scale c (substExpr σ a)
  | .mulk node a b => .mulk node (substExpr σ a) (substExpr σ b)
  | .pair a b => .pair (substExpr σ a) (substExpr σ b)
  | .fst a => .fst (substExpr σ a)
  | .snd a => .snd (substExpr σ a)
  | .call site f a => .call site f (substExpr σ a)
  | .opq f a => .opq f (substExpr σ a)
  | .require a => .require (substExpr σ a)
  | .requireExact a => .requireExact (substExpr σ a)
  | .gcall site f args a => .gcall site f (args.map (substTy σ)) (substExpr σ a)
  | .mcall tv m a => .mcall tv m (substExpr σ a)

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
  | .gcall _ _ _ a => knights a
  | .mcall _ _ a => knights a

/-- E11: substitution only touches type positions, which `knights` ignores. -/
theorem knights_substExpr (ς : Nat → Ty) (e : Expr) :
    knights (substExpr ς e) = knights e := by
  induction e with
  | lit _ => rfl
  | knight _ _ _ _ => rfl
  | gauss _ _ => rfl
  | var _ => rfl
  | let_ _ _ _ ihe ihb => simp [substExpr, knights, ihe, ihb]
  | add _ _ ihe ihb => simp [substExpr, knights, ihe, ihb]
  | sub _ _ ihe ihb => simp [substExpr, knights, ihe, ihb]
  | scale _ _ ihe => simp [substExpr, knights, ihe]
  | mulk _ _ _ ihe ihb => simp [substExpr, knights, ihe, ihb]
  | pair _ _ ihe ihb => simp [substExpr, knights, ihe, ihb]
  | fst _ ihe => simp [substExpr, knights, ihe]
  | snd _ ihe => simp [substExpr, knights, ihe]
  | call _ _ _ ihe => simp [substExpr, knights, ihe]
  | opq _ _ ihe => simp [substExpr, knights, ihe]
  | require _ ihe => simp [substExpr, knights, ihe]
  | requireExact _ ihe => simp [substExpr, knights, ihe]
  | gcall _ _ _ _ ihe => simp [substExpr, knights, ihe]
  | mcall _ _ _ ihe => simp [substExpr, knights, ihe]

/-- E11: substitution composition on argument lists. -/
theorem map_substTy_comp (args : List Ty) (σ ς : Nat → Ty) :
    ((args.map (substTy ς)).map (substTy σ)) =
      args.map (substTy (fun α => substTy σ (ς α))) := by
  induction args with
  | nil => rfl
  | cons a r ih => simp [ih, substTy_comp]

/-- E11: substitution composition on expressions. -/
theorem substExpr_comp (σ ς : Nat → Ty) (e : Expr) :
    substExpr σ (substExpr ς e) = substExpr (fun α => substTy σ (ς α)) e := by
  induction e with
  | lit _ => rfl
  | knight _ _ _ _ => rfl
  | gauss _ _ => rfl
  | var _ => rfl
  | let_ _ _ _ ihe ihb => simp [substExpr, ihe, ihb]
  | add _ _ ihe ihb => simp [substExpr, ihe, ihb]
  | sub _ _ ihe ihb => simp [substExpr, ihe, ihb]
  | scale _ _ ihe => simp [substExpr, ihe]
  | mulk _ _ _ ihe ihb => simp [substExpr, ihe, ihb]
  | pair _ _ ihe ihb => simp [substExpr, ihe, ihb]
  | fst _ ihe => simp [substExpr, ihe]
  | snd _ ihe => simp [substExpr, ihe]
  | call _ _ _ ihe => simp [substExpr, ihe]
  | opq _ _ ihe => simp [substExpr, ihe]
  | require _ ihe => simp [substExpr, ihe]
  | requireExact _ ihe => simp [substExpr, ihe]
  | gcall _ _ _ _ ihe =>
    simp only [substExpr, map_substTy_comp, ihe, substTy_comp]
  | mcall _ _ _ ihe => simp [substExpr, ihe]

/-- E11: `map` commutes with indexed lookup. -/
theorem map_getElem_opt (args : List Ty) (f : Ty → Ty) (i : Nat) :
    ((args.map f)[i]?) = (args[i]?).map f := by
  induction args generalizing i with
  | nil => simp
  | cons a r ih => cases i with
    | zero => simp
    | succ j => simp [ih]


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

/-- E11: substitution on environments. -/
def substΓ (σ : Nat → Ty) (Γ : List (Nat × Ty)) : List (Nat × Ty) :=
  Γ.map (fun p => (p.1, substTy σ p.2))

theorem lookup_substΓ (σ : Nat → Ty) (Γ : List (Nat × Ty)) (x : Nat) :
    lookupE x (substΓ σ Γ) = (lookupE x Γ).map (substTy σ) := by
  induction Γ with
  | nil => rfl
  | cons y rest ih =>
    simp only [substΓ, List.map_cons]
    by_cases h : x = y.1
    · subst h; simp [lookupE]
    · simp only [lookupE, if_neg h]
      exact ih

/-- Big-step evaluation with fuel. `fns` is the function table (body of
    function `f` at index `f`, argument bound to variable 0); `orc` gives the
    value of an opaque call.
    E11: `μ` is the bound-method oracle (mirroring `orc` for `opq`): `μ m v`
    is the result of bound method `m` on `v`. `gfns` is the generic item
    table. Types are erased: `gcall` ignores `args`, and `mcall` ignores
    `tv`, at run time. -/
def eval (μ : Nat → Val → Val) (gfns : List GItem) (orc : Nat → Val → Val) (fns : List Expr) :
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
        match eval μ gfns orc fns fuel ρ p e1 with
        | .error er => .error er
        | .ok v => eval μ gfns orc fns fuel ((x, v) :: ρ) p b
    | .add a b =>
        match eval μ gfns orc fns fuel ρ p a, eval μ gfns orc fns fuel ρ p b with
        | .ok va, .ok vb => addV va vb
        | .error er, _ => .error er
        | _, .error er => .error er
    | .sub a b =>
        match eval μ gfns orc fns fuel ρ p a, eval μ gfns orc fns fuel ρ p b with
        | .ok va, .ok vb =>
            match scaleV (-1) vb with
            | .ok nb => addV va nb
            | .error er => .error er
        | .error er, _ => .error er
        | _, .error er => .error er
    | .scale k a =>
        match eval μ gfns orc fns fuel ρ p a with
        | .ok v => scaleV k v
        | .error er => .error er
    | .mulk node a b =>
        match eval μ gfns orc fns fuel ρ p a, eval μ gfns orc fns fuel ρ p b with
        | .ok va, .ok vb => mulV node p va vb
        | .error er, _ => .error er
        | _, .error er => .error er
    | .pair a b =>
        match eval μ gfns orc fns fuel ρ p a, eval μ gfns orc fns fuel ρ p b with
        | .ok va, .ok vb => .ok (.pair va vb)
        | .error er, _ => .error er
        | _, .error er => .error er
    | .fst a =>
        match eval μ gfns orc fns fuel ρ p a with
        | .ok (.pair v _) => .ok v
        | .ok _ => .error .stuck
        | .error er => .error er
    | .snd a =>
        match eval μ gfns orc fns fuel ρ p a with
        | .ok (.pair _ w) => .ok w
        | .ok _ => .error .stuck
        | .error er => .error er
    | .call site f a =>
        match eval μ gfns orc fns fuel ρ p a with
        | .error er => .error er
        | .ok va =>
          match fns[f]? with
          | some body => eval μ gfns orc fns fuel [(0, va)] (site :: p) body
          | none => .error .stuck
    | .opq f a =>
        match eval μ gfns orc fns fuel ρ p a with
        | .error er => .error er
        | .ok va => .ok (orc f va)
    | .require a =>
        match eval μ gfns orc fns fuel ρ p a with
        | .error er => .error er
        | .ok (.num v) => .ok (.num v)
        | .ok (.kn c ts) => if live (knForm ts) then .error .imprecise else .ok (.num c)
        | .ok (.pair _ _) => .error .stuck
    | .requireExact a =>
        match eval μ gfns orc fns fuel ρ p a with
        | .error er => .error er
        | .ok (.num v) => .ok (.num v)
        | .ok (.kn c ts) => if ts.isEmpty then .ok (.num c) else .error .imprecise
        | .ok (.pair _ _) => .error .stuck
    -- E11: elaborated `e [τ]` use site: types erased, body evaluated with
    -- the value argument bound, exactly like `.call`.
    | .gcall site f _args a =>
        match eval μ gfns orc fns fuel ρ p a with
        | .error er => .error er
        | .ok va =>
          match gfns[f]? with
          | some item => eval μ gfns orc fns fuel [(0, va)] (site :: p) item.body
          | none => .error .stuck
    -- E11: bound-method hole: the method is unknown code, modelled as an
    -- oracle call (mirroring `.opq`).
    | .mcall _ m a =>
        match eval μ gfns orc fns fuel ρ p a with
        | .error er => .error er
        | .ok va => .ok (μ m va)

/-- E11: types are erased at run time: substituting types never changes
    evaluation. `substExpr` only touches type positions (`gcall` arguments),
    which `eval` ignores. -/
theorem eval_substExpr_irrel (μ : Nat → Val → Val) (gfns : List GItem)
    (orc : Nat → Val → Val) (fns : List Expr) (ς : Nat → Ty) :
    ∀ (fuel : Nat) (ρ : List (Nat × Val)) (p : List Nat) (e : Expr),
    eval μ gfns orc fns fuel ρ p (substExpr ς e) =
      eval μ gfns orc fns fuel ρ p e := by
  intro fuel ρ p e
  induction fuel generalizing ρ p e with
  | zero => simp [eval, substExpr]
  | succ fuel ih =>
    cases e with
    | lit v => simp [substExpr, eval]
    | knight n lo hi id => simp [substExpr, eval]
    | gauss n sd => simp [substExpr, eval]
    | var x => simp [substExpr, eval]
    | let_ x e1 b =>
      simp only [substExpr, eval, ih _ _ e1, ih _ _ b]
    | add a b =>
      simp only [substExpr, eval, ih _ _ a, ih _ _ b]
    | sub a b =>
      simp only [substExpr, eval, ih _ _ a, ih _ _ b]
    | scale c a =>
      simp only [substExpr, eval, ih _ _ a]
    | mulk node a b =>
      simp only [substExpr, eval, ih _ _ a, ih _ _ b]
    | pair a b =>
      simp only [substExpr, eval, ih _ _ a, ih _ _ b]
    | fst a =>
      simp only [substExpr, eval, ih _ _ a]
    | snd a =>
      simp only [substExpr, eval, ih _ _ a]
    | call site f a =>
      simp only [substExpr, eval, ih _ _ a]
    | opq f a =>
      simp only [substExpr, eval, ih _ _ a]
    | require a =>
      simp only [substExpr, eval, ih _ _ a]
    | requireExact a =>
      simp only [substExpr, eval, ih _ _ a]
    | gcall site f args a =>
      simp only [substExpr, eval, ih _ _ a]
    | mcall tv m a =>
      simp only [substExpr, eval, ih _ _ a]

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

/-- E11: substitution commutes with `tyAdd` on well-typed inputs (the
    `tvar` inputs are ill-typed, hence vacuous). -/
theorem tyAdd_subst (σ : Nat → Ty) {ta tb τ : Ty} (ht : tyAdd ta tb = some τ) :
    tyAdd (substTy σ ta) (substTy σ tb) = some (substTy σ τ) := by
  cases ta with
  | num =>
    cases tb with
    | num => simp [tyAdd] at ht; subst ht; simp [tyAdd, substTy]
    | kn a k f => simp [tyAdd] at ht; subst ht; simp [tyAdd, substTy]
    | pair _ _ => simp [tyAdd] at ht
    | tvar _ => simp [tyAdd] at ht
  | kn a k f =>
    cases tb with
    | num => simp [tyAdd] at ht; subst ht; simp [tyAdd, substTy]
    | kn a' k' f' => simp [tyAdd] at ht; subst ht; simp [tyAdd, substTy]
    | pair _ _ => simp [tyAdd] at ht
    | tvar _ => simp [tyAdd] at ht
  | pair _ _ => cases tb <;> simp [tyAdd] at ht
  | tvar _ => cases tb <;> simp [tyAdd] at ht

def tyScale (c : Int) : Ty → Option Ty
  | .num => some .num
  | .kn a k f => some (.kn a k (f.map (scaleF c)))
  | .pair _ _ => none
  | .tvar _ => none

/-- E11: substitution commutes with `tyScale` on well-typed inputs. -/
theorem tyScale_subst (c : Int) (σ : Nat → Ty) {t τ : Ty}
    (ht : tyScale c t = some τ) :
    tyScale c (substTy σ t) = some (substTy σ τ) := by
  cases t with
  | num => simp [tyScale] at ht; subst ht; simp [tyScale, substTy]
  | kn a k f => simp [tyScale] at ht; subst ht; simp [tyScale, substTy]
  | pair _ _ => simp [tyScale] at ht
  | tvar _ => simp [tyScale] at ht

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

/-- E11: substitution commutes with `tyMul` on well-typed inputs. Sets are
    `Src`-based, hence fixed by substitution; the `if` condition is. -/
theorem tyMul_subst (node : Nat) (p : List Nat) (σ : Nat → Ty) {ta tb τ : Ty}
    (ht : tyMul node p ta tb = some τ) :
    tyMul node p (substTy σ ta) (substTy σ tb) = some (substTy σ τ) := by
  cases ta with
  | num =>
    cases tb with
    | num => simp [tyMul] at ht; subst ht; simp [tyMul, substTy]
    | kn a k f => simp [tyMul] at ht; subst ht; simp [tyMul, substTy]
    | pair _ _ => simp [tyMul] at ht
    | tvar _ => simp [tyMul] at ht
  | kn a k f =>
    cases tb with
    | num => simp [tyMul] at ht; subst ht; simp [tyMul, substTy]
    | kn a' k' f' =>
      simp only [tyMul] at ht
      by_cases hall : (a = .known [] ∧ a' = .known [] ∧ k = .known [] ∧ k' = .known [])
      · simp [hall] at ht; subst ht; simp [tyMul, substTy, hall]
      · simp [hall] at ht; subst ht; simp [tyMul, substTy, hall]
    | pair _ _ => simp [tyMul] at ht
    | tvar _ => simp [tyMul] at ht
  | pair _ _ => cases tb <;> simp [tyMul] at ht
  | tvar _ => cases tb <;> simp [tyMul] at ht

/-- The checker's `require` test: the Knightian set is empty, or the static
    form is tracked and not live. -/
def reqOK (k : SSet) (f : Option LinF) : Bool :=
  decide (k = .known []) || (match f with | some l => !live l | none => false)

/-- E11: `gfns` is the generic item table, `Δ` the enclosing item's `where`
    clause. `gcall` checks arity and types the argument-instantiated body
    under the item's bounds; `mcall` requires a declared bound and applies
    the hole rule `holeTy`. -/
def mkSub (args : List Ty) (n : Nat) (i : Nat) : Ty :=
  (args[i]?).getD (.tvar i)

/-- E11: the clean sub-case of the hole rule is decidable. -/
def holeClean : SSet → Option LinF → Bool
  | .known [], some l => !live l
  | _, _ => false

theorem holeClean_eq {k : SSet} {f : Option LinF} (h : holeClean k f = true) :
    ∃ l, k = .known [] ∧ f = some l ∧ live l = false := by
  cases k with
  | unknown => simp [holeClean] at h
  | known s =>
    cases s with
    | cons _ _ => simp [holeClean] at h
    | nil =>
      cases f with
      | none => simp [holeClean] at h
      | some l =>
        simp only [holeClean] at h
        exact ⟨l, rfl, rfl, by simpa using h⟩

theorem holeClean_of {l : LinF} (h : live l = false) :
    holeClean (.known []) (some l) = true := by
  simp [holeClean, h]

/-- E11: the hole result for `PreservesNoK` (spec §8.2). Clean operand →
    clean hole; anything else → fully open hole. Total: a pair operand is a
    conservative open hole, not a refusal. -/
def holeTy : Ty → Ty
  | .num => .kn .unknown (.known []) (some [])
  | .kn _ k f =>
      if holeClean k f then .kn .unknown (.known []) (some [])
      else .kn .unknown .unknown none
  | .tvar _ => .kn .unknown .unknown none
  | .pair _ _ => .kn .unknown .unknown none

def typeOf (gfns : List GItem) (fns : List Expr) :
    Nat → List (Nat × Ty) → List GBound → List Nat → Expr → Option Ty
  | 0, _, _, _, _ => none
  | fuel + 1, Γ, Δ, p, e =>
    match e with
    | .lit _ => some .num
    | .knight n lo hi id =>
        if lo ≤ hi then
          some (.kn (.known []) (.known [id.src n]) (some [(id.src n, 1)]))
        else none
    | .gauss n _ => some (.kn (.known [.quantity n]) (.known []) (some []))
    | .var x => lookupE x Γ
    | .let_ x e1 b =>
        match typeOf gfns fns fuel Γ Δ p e1 with
        | none => none
        | some t => typeOf gfns fns fuel ((x, t) :: Γ) Δ p b
    | .add a b =>
        match typeOf gfns fns fuel Γ Δ p a, typeOf gfns fns fuel Γ Δ p b with
        | some ta, some tb => tyAdd ta tb
        | _, _ => none
    | .sub a b =>
        match typeOf gfns fns fuel Γ Δ p a, typeOf gfns fns fuel Γ Δ p b with
        | some ta, some tb =>
            match tyScale (-1) tb with
            | some tb' => tyAdd ta tb'
            | none => none
        | _, _ => none
    | .scale c a =>
        match typeOf gfns fns fuel Γ Δ p a with
        | some ta => tyScale c ta
        | none => none
    | .mulk node a b =>
        match typeOf gfns fns fuel Γ Δ p a, typeOf gfns fns fuel Γ Δ p b with
        | some ta, some tb => tyMul node p ta tb
        | _, _ => none
    | .pair a b =>
        match typeOf gfns fns fuel Γ Δ p a, typeOf gfns fns fuel Γ Δ p b with
        | some ta, some tb => some (.pair ta tb)
        | _, _ => none
    | .fst a =>
        match typeOf gfns fns fuel Γ Δ p a with
        | some (.pair t _) => some t
        | _ => none
    | .snd a =>
        match typeOf gfns fns fuel Γ Δ p a with
        | some (.pair _ u) => some u
        | _ => none
    | .call site f a =>
        match typeOf gfns fns fuel Γ Δ p a with
        | none => none
        | some ta =>
          match fns[f]? with
          | some body => typeOf gfns fns fuel [(0, ta)] Δ (site :: p) body
          | none => none
    | .opq _ a =>
        match typeOf gfns fns fuel Γ Δ p a with
        | none => none
        | some _ => some (.kn .unknown .unknown none)
    | .require a =>
        match typeOf gfns fns fuel Γ Δ p a with
        | some .num => some .num
        | some (.kn _ k f) => if reqOK k f then some .num else none
        | _ => none
    | .requireExact a =>
        match typeOf gfns fns fuel Γ Δ p a with
        | some .num => some .num
        | some (.kn (.known []) (.known []) _) => some .num
        | _ => none
    -- E11: elaborated `e [τ]` use site. Arity is checked (E315 class);
    -- the argument-instantiated body is typed under the item's bounds.
    | .gcall site f args a =>
        match typeOf gfns fns fuel Γ Δ p a with
        | none => none
        | some ta =>
          match gfns[f]? with
          | none => none
          | some item =>
            if args.length != item.nparams then none
            else typeOf gfns fns fuel [(0, ta)] item.bounds (site :: p)
              (substExpr (mkSub args item.nparams) item.body)
    -- E11: hole rule (spec §8.2). The bound must be declared (E315 class);
    -- the result is `holeTy` of the operand type: clean iff the contract
    -- guarantees it.
    | .mcall tv _m a =>
        match boundOf Δ tv with
        | none => none
        | some .preservesNoK =>
          match typeOf gfns fns fuel Γ Δ p a with
          | none => none
          | some ta => some (holeTy ta)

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

/-- E11: typing is preserved under type substitution at the value level:
    substituting free indices cannot break `HasTy` (sets and forms are
    `Src`-based; `tvar` positions are uninhabited, hence vacuous). -/
theorem HasTy_subst (σ : Nat → Ty) {v : Val} {t : Ty} (h : HasTy v t) :
    HasTy v (substTy σ t) := by
  cases v with
  | num a =>
    cases t with
    | num => exact trivial
    | kn _ _ _ => exact absurd h (by simp [HasTy])
    | pair _ _ => exact absurd h (by simp [HasTy])
    | tvar _ => exact absurd h (by simp [HasTy])
  | kn c ts =>
    cases t with
    | num => exact absurd h (by simp [HasTy])
    | kn _ _ _ => simpa [substTy] using h
    | pair _ _ => exact absurd h (by simp [HasTy])
    | tvar _ => exact absurd h (by simp [HasTy])
  | pair v w =>
    cases t with
    | num => exact absurd h (by simp [HasTy])
    | kn _ _ _ => exact absurd h (by simp [HasTy])
    | pair _ _ =>
      obtain ⟨h1, h2⟩ := h
      exact ⟨HasTy_subst σ h1, HasTy_subst σ h2⟩
    | tvar _ => exact absurd h (by simp [HasTy])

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

/-- E11: the runtime content of `PreservesNoK` (spec §8.2). A bound method
    returns a Knowledge value whose named terms are propagated from the
    operand or fresh, and — the contract — introduces no Knightian term
    when the operand's Knightian form is quiet. -/
def MethOK (μ : Nat → Val → Val) : Prop :=
  ∀ m v, ∃ c ts, μ m v = .kn c ts ∧
    (∀ t ∈ ts, t ∈ terms v ∨ ∃ nd q, t.src = .fresh nd q) ∧
    (live (knForm (terms v)) = false → ∀ t ∈ ts, t.kn = false)

/-- E11: the constant method oracle (returns exact `0`): the witness oracle
    for hole examples. -/
def μ0 : Nat → Val → Val := fun _ _ => .kn 0 []

theorem MethOK_μ0 : MethOK μ0 := by
  intro m v
  exact ⟨0, [], rfl, by simp [terms], by simp⟩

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
    | tvar _ => exact absurd hv (by simp [HasTy])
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
    | tvar _ => exact absurd hv (by simp [HasTy])
  | pair _ _ =>
    cases t with
    | pair _ _ => simp [tyScale] at ht
    | num => exact absurd hv (by simp [HasTy])
    | kn _ _ _ => exact absurd hv (by simp [HasTy])
    | tvar _ => exact absurd hv (by simp [HasTy])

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
    | tvar _ => exact absurd ha (by simp [HasTy])
  | num x =>
    cases ta with
    | kn _ _ _ => exact absurd ha (by simp [HasTy])
    | pair _ _ => exact absurd ha (by simp [HasTy])
    | tvar _ => exact absurd ha (by simp [HasTy])
    | num =>
      cases vb with
      | num y =>
        cases tb with
        | num =>
          simp [tyAdd] at ht; subst ht
          exact ⟨_, rfl, trivial, by intro t ht; simp [terms] at ht⟩
        | kn _ _ _ => exact absurd hb (by simp [HasTy])
        | pair _ _ => exact absurd hb (by simp [HasTy])
        | tvar _ => exact absurd hb (by simp [HasTy])
      | kn d us =>
        cases tb with
        | kn a k f =>
          simp [tyAdd] at ht; subst ht
          exact ⟨_, rfl, hb, hnb⟩
        | num => exact absurd hb (by simp [HasTy])
        | pair _ _ => exact absurd hb (by simp [HasTy])
        | tvar _ => exact absurd hb (by simp [HasTy])
      | pair _ _ =>
        cases tb with
        | pair _ _ => simp [tyAdd] at ht
        | num => exact absurd hb (by simp [HasTy])
        | kn _ _ _ => exact absurd hb (by simp [HasTy])
        | tvar _ => exact absurd hb (by simp [HasTy])
  | kn c ts =>
    cases ta with
    | num => exact absurd ha (by simp [HasTy])
    | pair _ _ => exact absurd ha (by simp [HasTy])
    | tvar _ => exact absurd ha (by simp [HasTy])
    | kn a k f =>
      cases vb with
      | num y =>
        cases tb with
        | num =>
          simp [tyAdd] at ht; subst ht
          exact ⟨_, rfl, ha, hna⟩
        | kn _ _ _ => exact absurd hb (by simp [HasTy])
        | tvar _ => exact absurd hb (by simp [HasTy])
        | pair _ _ => exact absurd hb (by simp [HasTy])
      | pair _ _ =>
        cases tb with
        | pair _ _ => simp [tyAdd] at ht
        | num => exact absurd hb (by simp [HasTy])
        | kn _ _ _ => exact absurd hb (by simp [HasTy])
        | tvar _ => exact absurd hb (by simp [HasTy])
      | kn d us =>
        cases tb with
        | num => exact absurd hb (by simp [HasTy])
        | pair _ _ => exact absurd hb (by simp [HasTy])
        | tvar _ => exact absurd hb (by simp [HasTy])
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
    | tvar _ => exact absurd ha (by simp [HasTy])
  | num x =>
    cases ta with
    | kn _ _ _ => exact absurd ha (by simp [HasTy])
    | pair _ _ => exact absurd ha (by simp [HasTy])
    | tvar _ => exact absurd ha (by simp [HasTy])
    | num =>
      cases vb with
      | num y =>
        cases tb with
        | num =>
          simp [tyMul] at ht; subst ht
          exact ⟨_, rfl, trivial, by intro t ht; simp [terms] at ht⟩
        | kn _ _ _ => exact absurd hb (by simp [HasTy])
        | pair _ _ => exact absurd hb (by simp [HasTy])
        | tvar _ => exact absurd hb (by simp [HasTy])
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
        | tvar _ => exact absurd hb (by simp [HasTy])
      | pair _ _ =>
        cases tb with
        | pair _ _ => simp [tyMul] at ht
        | num => exact absurd hb (by simp [HasTy])
        | kn _ _ _ => exact absurd hb (by simp [HasTy])
        | tvar _ => exact absurd hb (by simp [HasTy])
  | kn c ts =>
    cases ta with
    | num => exact absurd ha (by simp [HasTy])
    | pair _ _ => exact absurd ha (by simp [HasTy])
    | tvar _ => exact absurd ha (by simp [HasTy])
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
        | tvar _ => exact absurd hb (by simp [HasTy])
      | pair _ _ =>
        cases tb with
        | pair _ _ => simp [tyMul] at ht
        | num => exact absurd hb (by simp [HasTy])
        | kn _ _ _ => exact absurd hb (by simp [HasTy])
        | tvar _ => exact absurd hb (by simp [HasTy])
      | kn d us =>
        cases tb with
        | num => exact absurd hb (by simp [HasTy])
        | pair _ _ => exact absurd hb (by simp [HasTy])
        | tvar _ => exact absurd hb (by simp [HasTy])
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

/-- E11: the method oracle's result always satisfies the fully open hole:
    unknown sets absorb everything, the untracked form demands nothing, and
    named terms are propagated (covered by the operand) or fresh. -/
theorem holeV_open {occ : List (Nat × Int × Int)} (μ : Nat → Val → Val) (m : Nat)
    (hMeth : MethOK μ) {va : Val} (hna : NamedOK occ va) :
    ∃ c ts, μ m va = .kn c ts ∧ HasTy (.kn c ts) (.kn .unknown .unknown none) ∧
      NamedOK occ (.kn c ts) := by
  obtain ⟨c, ts, horc, hprop, _⟩ := hMeth m va
  refine ⟨c, ts, horc, hasTy_kn_iff.mpr ⟨?_, ?_⟩, ?_⟩
  · intro t _
    cases hk : t.kn <;> simp [hk, inSet]
  · intro l hl; simp at hl
  · intro t ht hk n hs
    simp only [terms] at ht
    rcases hprop t ht with h | ⟨nd, q, hq⟩
    · exact hna t h hk n hs
    · rw [hq] at hs; simp [Src.name?] at hs

/-- E11: when the operand's Knightian form is quiet, the oracle introduces no
    Knightian term (the runtime content of `PreservesNoK`), so its result
    satisfies the clean hole: empty K set and tracked-empty form. -/
theorem holeV_clean {occ : List (Nat × Int × Int)} (μ : Nat → Val → Val) (m : Nat)
    (hMeth : MethOK μ) {va : Val} (hna : NamedOK occ va)
    (hq : live (knForm (terms va)) = false) :
    ∃ c ts, μ m va = .kn c ts ∧
      HasTy (.kn c ts) (.kn .unknown (.known []) (some [])) ∧
      NamedOK occ (.kn c ts) := by
  obtain ⟨c, ts, horc, hprop, hquiet⟩ := hMeth m va
  have hnn : ∀ t ∈ ts, t.kn = false := hquiet hq
  refine ⟨c, ts, horc, hasTy_kn_iff.mpr ⟨?_, ?_⟩, ?_⟩
  · intro t ht
    have hnf : t.kn = false := hnn t ht
    simp [hnf, inSet]
  · intro l hl
    simp at hl; subst hl
    have hfil : ts.filter (fun t => t.kn) = [] :=
      filter_nil_of_all _ ts (fun t ht => hnn t ht)
    simp [knForm, hfil]
  · intro t ht hk n hs
    simp only [terms] at ht
    rcases hprop t ht with h | ⟨nd, q, hq2⟩
    · exact hna t h hk n hs
    · rw [hq2] at hs; simp [Src.name?] at hs

/-- E11: value-level soundness of the hole rule. The oracle result satisfies
    `holeTy` of the operand type: clean exactly when the operand is
    concretely Knightian-clean (the contract discharges), open otherwise.
    A `tvar` operand is impossible for a value, hence vacuous. -/
theorem holeV_ok {occ : List (Nat × Int × Int)} (μ : Nat → Val → Val) (m : Nat)
    (hMeth : MethOK μ) {va : Val} {ta t : Ty}
    (ha : HasTy va ta) (hna : NamedOK occ va) (ht : holeTy ta = t) :
    ∃ c ts, μ m va = .kn c ts ∧ HasTy (.kn c ts) t ∧ NamedOK occ (.kn c ts) := by
  cases ta with
  | num =>
    simp [holeTy] at ht; subst ht
    cases va with
    | num v =>
      have hq : live (knForm (terms (.num v))) = false := by
        simp [terms, knForm, live_nil]
      exact holeV_clean μ m hMeth hna hq
    | kn _ _ => exact absurd ha (by simp [HasTy])
    | pair _ _ => exact absurd ha (by simp [HasTy])
  | kn a k f =>
    cases va with
    | num _ => exact absurd ha (by simp [HasTy])
    | pair _ _ => exact absurd ha (by simp [HasTy])
    | kn c' ts' =>
      obtain ⟨ha1, ha2⟩ := hasTy_kn_iff.mp ha
      by_cases hc : holeClean k f = true
      · obtain ⟨l, rfl, rfl, hq0⟩ := holeClean_eq hc
        simp [holeTy, hc] at ht; subst ht
        have hq : live (knForm (terms (.kn c' ts'))) = false := by
          simp only [terms]
          rw [ha2 l rfl]; exact hq0
        exact holeV_clean μ m hMeth hna hq
      · have hc' : holeClean k f = false := eq_false_of_ne_true hc
        simp [holeTy, hc'] at ht; subst ht
        exact holeV_open μ m hMeth hna
  | pair _ _ =>
    simp [holeTy] at ht; subst ht
    exact holeV_open μ m hMeth hna
  | tvar _ =>
    simp [holeTy] at ht; subst ht
    cases va with
    | num _ => exact absurd ha (by simp [HasTy])
    | kn _ _ => exact absurd ha (by simp [HasTy])
    | pair _ _ => exact absurd ha (by simp [HasTy])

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
theorem sc_sound (μ : Nat → Val → Val) (hMeth : MethOK μ) (gfns : List GItem)
    (orc : Nat → Val → Val) (hOrc : OrcOK orc)
    (fns : List Expr) (occ : List (Nat × Int × Int)) (hc : Consistent occ)
    (hfns : ∀ body ∈ fns, ∀ k ∈ knights body, k ∈ occ)
    (hgfns : ∀ item ∈ gfns, ∀ k ∈ knights item.body, k ∈ occ) :
    ∀ fuel Γ Δ ρ p e t, EnvRel occ Γ ρ → (∀ k ∈ knights e, k ∈ occ) →
      typeOf gfns fns fuel Γ Δ p e = some t →
      (eval μ gfns orc fns fuel ρ p e = .error .fuel ∨
        ∃ v, eval μ gfns orc fns fuel ρ p e = .ok v ∧ HasTy v t ∧ NamedOK occ v) := by
  intro fuel
  induction fuel with
  | zero => intro Γ Δ ρ p e t _ _ ht; simp [typeOf] at ht
  | succ fuel ih =>
    intro Γ Δ ρ p e t hΓ hk ht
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
      cases h1 : typeOf gfns fns fuel Γ Δ p e1 with
      | none => simp [h1] at ht
      | some t1 =>
        simp only [h1] at ht
        have hk1 : ∀ k ∈ knights e1, k ∈ occ := fun k h => hk k (by simp [knights, h])
        have hkb : ∀ k ∈ knights b, k ∈ occ := fun k h => hk k (by simp [knights, h])
        rcases ih Γ Δ ρ p e1 t1 hΓ hk1 h1 with he | ⟨v1, he, hv1, hn1⟩
        · exact Or.inl (by simp [eval, he])
        · have := ih ((x, t1) :: Γ) Δ ((x, v1) :: ρ) p b t (EnvRel.cons hv1 hn1 hΓ) hkb ht
          simpa [eval, he] using this
    | add a b =>
      simp only [typeOf] at ht
      have hka : ∀ k ∈ knights a, k ∈ occ := fun k h => hk k (by simp [knights, h])
      have hkb : ∀ k ∈ knights b, k ∈ occ := fun k h => hk k (by simp [knights, h])
      cases h1 : typeOf gfns fns fuel Γ Δ p a with
      | none => simp [h1] at ht
      | some ta =>
        cases h2 : typeOf gfns fns fuel Γ Δ p b with
        | none => simp [h1, h2] at ht
        | some tb =>
          simp only [h1, h2] at ht
          rcases ih Γ Δ ρ p a ta hΓ hka h1 with ea | ⟨va, ea, hva, hna⟩
          · exact Or.inl (by simp [eval, ea])
          · rcases ih Γ Δ ρ p b tb hΓ hkb h2 with eb | ⟨vb, eb, hvb, hnb⟩
            · exact Or.inl (by simp [eval, ea, eb])
            · obtain ⟨v, hv, hty, hn⟩ := addV_ok hc hva hna hvb hnb ht
              have he : eval μ gfns orc fns (fuel + 1) ρ p (.add a b) = .ok v := by
                simp [eval, ea, eb, hv]
              exact Or.inr ⟨v, he, hty, hn⟩
    | sub a b =>
      simp only [typeOf] at ht
      have hka : ∀ k ∈ knights a, k ∈ occ := fun k h => hk k (by simp [knights, h])
      have hkb : ∀ k ∈ knights b, k ∈ occ := fun k h => hk k (by simp [knights, h])
      cases h1 : typeOf gfns fns fuel Γ Δ p a with
      | none => simp [h1] at ht
      | some ta =>
        cases h2 : typeOf gfns fns fuel Γ Δ p b with
        | none => simp [h1, h2] at ht
        | some tb =>
          simp only [h1, h2] at ht
          cases h3 : tyScale (-1) tb with
          | none => simp [h3] at ht
          | some tb' =>
            simp only [h3] at ht
            rcases ih Γ Δ ρ p a ta hΓ hka h1 with ea | ⟨va, ea, hva, hna⟩
            · exact Or.inl (by simp [eval, ea])
            · rcases ih Γ Δ ρ p b tb hΓ hkb h2 with eb | ⟨vb, eb, hvb, hnb⟩
              · exact Or.inl (by simp [eval, ea, eb])
              · obtain ⟨nb, hnbv, hnbt, hnbn⟩ := scaleV_ok (occ := occ) (-1) hvb hnb h3
                obtain ⟨v, hv, hty, hn⟩ := addV_ok hc hva hna hnbt hnbn ht
                have he : eval μ gfns orc fns (fuel + 1) ρ p (.sub a b) = .ok v := by
                  simp [eval, ea, eb, hnbv, hv]
                exact Or.inr ⟨v, he, hty, hn⟩
    | scale k a =>
      simp only [typeOf] at ht
      have hka : ∀ k ∈ knights a, k ∈ occ := fun k' h => hk k' (by simp [knights, h])
      cases h1 : typeOf gfns fns fuel Γ Δ p a with
      | none => simp [h1] at ht
      | some ta =>
        simp only [h1] at ht
        rcases ih Γ Δ ρ p a ta hΓ hka h1 with ea | ⟨va, ea, hva, hna⟩
        · exact Or.inl (by simp [eval, ea])
        · obtain ⟨v, hv, hty, hn⟩ := scaleV_ok (occ := occ) k hva hna ht
          exact Or.inr ⟨v, by simp [eval, ea, hv], hty, hn⟩
    | mulk node a b =>
      simp only [typeOf] at ht
      have hka : ∀ k ∈ knights a, k ∈ occ := fun k h => hk k (by simp [knights, h])
      have hkb : ∀ k ∈ knights b, k ∈ occ := fun k h => hk k (by simp [knights, h])
      cases h1 : typeOf gfns fns fuel Γ Δ p a with
      | none => simp [h1] at ht
      | some ta =>
        cases h2 : typeOf gfns fns fuel Γ Δ p b with
        | none => simp [h1, h2] at ht
        | some tb =>
          simp only [h1, h2] at ht
          rcases ih Γ Δ ρ p a ta hΓ hka h1 with ea | ⟨va, ea, hva, hna⟩
          · exact Or.inl (by simp [eval, ea])
          · rcases ih Γ Δ ρ p b tb hΓ hkb h2 with eb | ⟨vb, eb, hvb, hnb⟩
            · exact Or.inl (by simp [eval, ea, eb])
            · obtain ⟨v, hv, hty, hn⟩ := mulV_ok hc node p hva hna hvb hnb ht
              exact Or.inr ⟨v, by simp [eval, ea, eb, hv], hty, hn⟩
    | pair a b =>
      simp only [typeOf] at ht
      have hka : ∀ k ∈ knights a, k ∈ occ := fun k h => hk k (by simp [knights, h])
      have hkb : ∀ k ∈ knights b, k ∈ occ := fun k h => hk k (by simp [knights, h])
      cases h1 : typeOf gfns fns fuel Γ Δ p a with
      | none => simp [h1] at ht
      | some ta =>
        cases h2 : typeOf gfns fns fuel Γ Δ p b with
        | none => simp [h1, h2] at ht
        | some tb =>
          simp [h1, h2] at ht; subst ht
          rcases ih Γ Δ ρ p a ta hΓ hka h1 with ea | ⟨va, ea, hva, hna⟩
          · exact Or.inl (by simp [eval, ea])
          · rcases ih Γ Δ ρ p b tb hΓ hkb h2 with eb | ⟨vb, eb, hvb, hnb⟩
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
      cases h1 : typeOf gfns fns fuel Γ Δ p a with
      | none => simp [h1] at ht
      | some ta =>
        cases ta with
        | num => simp [h1] at ht
        | kn _ _ _ => simp [h1] at ht
        | tvar _ => simp [h1] at ht
        | pair t1 t2 =>
          simp [h1] at ht; subst ht
          rcases ih Γ Δ ρ p a _ hΓ hka h1 with ea | ⟨va, ea, hva, hna⟩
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
      cases h1 : typeOf gfns fns fuel Γ Δ p a with
      | none => simp [h1] at ht
      | some ta =>
        cases ta with
        | num => simp [h1] at ht
        | kn _ _ _ => simp [h1] at ht
        | tvar _ => simp [h1] at ht
        | pair t1 t2 =>
          simp [h1] at ht; subst ht
          rcases ih Γ Δ ρ p a _ hΓ hka h1 with ea | ⟨va, ea, hva, hna⟩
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
      cases h1 : typeOf gfns fns fuel Γ Δ p a with
      | none => simp [h1] at ht
      | some ta =>
        simp only [h1] at ht
        cases hf : fns[f]? with
        | none => simp [hf] at ht
        | some body =>
          simp only [hf] at ht
          have hkbody : ∀ k ∈ knights body, k ∈ occ :=
            hfns body (List.mem_of_getElem? hf)
          rcases ih Γ Δ ρ p a ta hΓ hka h1 with ea | ⟨va, ea, hva, hna⟩
          · exact Or.inl (by simp [eval, ea])
          · have := ih [(0, ta)] Δ [(0, va)] (site :: p) body t
              (EnvRel.cons hva hna EnvRel.nil) hkbody ht
            simpa [eval, ea, hf] using this
    | opq f a =>
      simp only [typeOf] at ht
      have hka : ∀ k ∈ knights a, k ∈ occ := fun k h => hk k (by simp [knights, h])
      cases h1 : typeOf gfns fns fuel Γ Δ p a with
      | none => simp [h1] at ht
      | some ta =>
        simp [h1] at ht; subst ht
        rcases ih Γ Δ ρ p a ta hΓ hka h1 with ea | ⟨va, ea, _, _⟩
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
      cases h1 : typeOf gfns fns fuel Γ Δ p a with
      | none => simp [h1] at ht
      | some ta =>
        rcases ih Γ Δ ρ p a ta hΓ hka h1 with ea | ⟨va, ea, hva, hna⟩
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
          | tvar _ => simp [h1] at ht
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
      cases h1 : typeOf gfns fns fuel Γ Δ p a with
      | none => simp [h1] at ht
      | some ta =>
        rcases ih Γ Δ ρ p a ta hΓ hka h1 with ea | ⟨va, ea, hva, hna⟩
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
          | tvar _ => simp [h1] at ht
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
    | gcall site f args a =>
      simp only [typeOf] at ht
      have hka : ∀ k ∈ knights a, k ∈ occ := fun k h => hk k (by simp [knights, h])
      cases h1 : typeOf gfns fns fuel Γ Δ p a with
      | none => simp [h1] at ht
      | some ta =>
        simp only [h1] at ht
        cases hf : gfns[f]? with
        | none => simp [hf] at ht
        | some item =>
          simp only [hf] at ht
          by_cases har : args.length != item.nparams
          · rw [if_pos har] at ht; simp at ht
          · rw [if_neg har] at ht
            rcases ih Γ Δ ρ p a ta hΓ hka h1 with ea | ⟨va, ea, hva, hna⟩
            · exact Or.inl (by simp [eval, ea])
            · have hkbody : ∀ k ∈ knights (substExpr (mkSub args item.nparams) item.body),
                  k ∈ occ := by
                rw [knights_substExpr]
                exact hgfns item (List.mem_of_getElem? hf)
              have hbody := ih [(0, ta)] item.bounds [(0, va)] (site :: p)
                (substExpr (mkSub args item.nparams) item.body) t
                (EnvRel.cons hva hna EnvRel.nil) hkbody ht
              have hev : eval μ gfns orc fns (fuel + 1) ρ p (.gcall site f args a) =
                  eval μ gfns orc fns fuel [(0, va)] (site :: p)
                    (substExpr (mkSub args item.nparams) item.body) := by
                simp only [eval, ea, hf, eval_substExpr_irrel]
              rcases hbody with ef | ⟨v, ef, hvb, hnb⟩
              · exact Or.inl (by rw [hev]; exact ef)
              · exact Or.inr ⟨v, by rw [hev]; exact ef, hvb, hnb⟩
    | mcall tv m a =>
      have hka : ∀ k ∈ knights a, k ∈ occ := fun k h => hk k (by simp [knights, h])
      cases hbnd : boundOf Δ tv with
      | none => simp [typeOf, hbnd] at ht
      | some c =>
        cases c with
        | preservesNoK =>
          simp only [typeOf, hbnd] at ht
          cases h1 : typeOf gfns fns fuel Γ Δ p a with
          | none => simp [h1] at ht
          | some ta =>
            simp [h1] at ht
            subst ht
            rcases ih Γ Δ ρ p a ta hΓ hka h1 with ea | ⟨va, ea, hva, hna⟩
            · exact Or.inl (by simp [eval, ea])
            · obtain ⟨c, ts, hmu, hty, hn⟩ := holeV_ok μ m hMeth hva hna rfl
              exact Or.inr ⟨.kn c ts, by simp [eval, ea, hmu], hty, hn⟩

/-! ## 8. Corollaries: the refusals, stated directly -/

/-- (b, E230) A `require` the checker accepts never fails as imprecise. -/
theorem require_never_imprecise (μ : Nat → Val → Val) (hMeth : MethOK μ)
    (gfns : List GItem) (orc : Nat → Val → Val) (hOrc : OrcOK orc)
    (fns : List Expr) (occ : List (Nat × Int × Int)) (hc : Consistent occ)
    (hfns : ∀ body ∈ fns, ∀ k ∈ knights body, k ∈ occ)
    (hgfns : ∀ item ∈ gfns, ∀ k ∈ knights item.body, k ∈ occ)
    (fuel : Nat) (Δ : List GBound) (p : List Nat) (a : Expr) (t : Ty)
    (hk : ∀ k ∈ knights a, k ∈ occ)
    (ht : typeOf gfns fns fuel [] Δ p (.require a) = some t) :
    eval μ gfns orc fns fuel [] p (.require a) ≠ .error .imprecise := by
  rcases sc_sound μ hMeth gfns orc hOrc fns occ hc hfns hgfns fuel [] Δ [] p
      (.require a) t EnvRel.nil (by simpa [knights] using hk) ht with h | ⟨v, h, _, _⟩
  · rw [h]; intro h'; cases h'
  · rw [h]; intro h'; cases h'

/-- (b, exact) A `requireExact` the checker accepts never fails as imprecise. -/
theorem requireExact_never_imprecise (μ : Nat → Val → Val) (hMeth : MethOK μ)
    (gfns : List GItem) (orc : Nat → Val → Val) (hOrc : OrcOK orc)
    (fns : List Expr) (occ : List (Nat × Int × Int)) (hc : Consistent occ)
    (hfns : ∀ body ∈ fns, ∀ k ∈ knights body, k ∈ occ)
    (hgfns : ∀ item ∈ gfns, ∀ k ∈ knights item.body, k ∈ occ)
    (fuel : Nat) (Δ : List GBound) (p : List Nat) (a : Expr) (t : Ty)
    (hk : ∀ k ∈ knights a, k ∈ occ)
    (ht : typeOf gfns fns fuel [] Δ p (.requireExact a) = some t) :
    eval μ gfns orc fns fuel [] p (.requireExact a) ≠ .error .imprecise := by
  rcases sc_sound μ hMeth gfns orc hOrc fns occ hc hfns hgfns fuel [] Δ [] p
      (.requireExact a) t EnvRel.nil (by simpa [knights] using hk) ht with h | ⟨v, h, _, _⟩
  · rw [h]; intro h'; cases h'
  · rw [h]; intro h'; cases h'

/-- (b, E314) A program whose named-bound table is consistent never meets two
    runtime terms of one named Knightian source with different bounds. -/
theorem consistent_never_conflict (μ : Nat → Val → Val) (hMeth : MethOK μ)
    (gfns : List GItem) (orc : Nat → Val → Val) (hOrc : OrcOK orc)
    (fns : List Expr) (occ : List (Nat × Int × Int)) (hc : Consistent occ)
    (hfns : ∀ body ∈ fns, ∀ k ∈ knights body, k ∈ occ)
    (hgfns : ∀ item ∈ gfns, ∀ k ∈ knights item.body, k ∈ occ)
    (fuel : Nat) (Δ : List GBound) (p : List Nat) (e : Expr) (t : Ty)
    (hk : ∀ k ∈ knights e, k ∈ occ)
    (ht : typeOf gfns fns fuel [] Δ p e = some t) :
    eval μ gfns orc fns fuel [] p e ≠ .error .conflict := by
  rcases sc_sound μ hMeth gfns orc hOrc fns occ hc hfns hgfns fuel [] Δ [] p e t
    EnvRel.nil hk ht with h | ⟨v, h, _, _⟩
  · rw [h]; intro h'; cases h'
  · rw [h]; intro h'; cases h'

/-- (b, Unknown) An opaque (recursive / extern) result never satisfies a
    precise requirement: the checker refuses it. -/
theorem opaque_refused_at_require (gfns : List GItem) (fns : List Expr) (fuel : Nat)
    (Γ : List (Nat × Ty)) (Δ : List GBound)
    (p : List Nat) (f : Nat) (a : Expr) :
    typeOf gfns fns (fuel + 2) Γ Δ p (.require (.opq f a)) = none := by
  simp only [typeOf]
  cases typeOf gfns fns fuel Γ Δ p a <;> simp [reqOK]

/-- Per-field projection: the type of `fst e` is exactly the type of the first
    field, not a join over the aggregate. -/
theorem proj_carries_field_set (gfns : List GItem) (fns : List Expr) (fuel : Nat)
    (Γ : List (Nat × Ty)) (Δ : List GBound)
    (p : List Nat) (e : Expr) (t u : Ty)
    (h : typeOf gfns fns fuel Γ Δ p e = some (.pair t u)) :
    typeOf gfns fns (fuel + 1) Γ Δ p (.fst e) = some t ∧
      typeOf gfns fns (fuel + 1) Γ Δ p (.snd e) = some u := by
  constructor <;> simp [typeOf, h]

/-! ### 8.1 A1.3: when the checker refuses `require`, and no invented cancellation -/

/-- (A1.6.1, theorem b restated) For an expression the checker types as a
    Knowledge value with Knightian set `K` and static form `f`, the checker
    refuses `require` exactly when `K` is not provably empty and the form is
    untracked or live on the normal form. Only quantity and `io` identities
    contribute a releasing `Zc` (`live` drops only releasing, merged-to-zero
    entries). -/
theorem require_refused_iff (gfns : List GItem) (fns : List Expr) (fuel : Nat)
    (Γ : List (Nat × Ty)) (Δ : List GBound)
    (p : List Nat) (a : Expr) (A K : SSet) (f : Option LinF)
    (h : typeOf gfns fns fuel Γ Δ p a = some (.kn A K f)) :
    typeOf gfns fns (fuel + 1) Γ Δ p (.require a) = none ↔
      (K ≠ .known [] ∧ (f = none ∨ ∃ l, f = some l ∧ live l = true)) := by
  simp only [typeOf, h]
  cases f with
  | none => by_cases hK : K = .known [] <;> simp [reqOK, hK]
  | some l =>
    by_cases hK : K = .known [] <;> cases hl : live l <;> simp [reqOK, hK, hl]

/-- A1.4/A1.3 for every name and every author key: `require` of an
    author-keyed Knightian source is refused (the form is non-releasing and
    non-zero), and so is the difference of the same author source with itself. -/
theorem author_knight_refused (gfns : List GItem) (fns : List Expr)
    (n a : Nat) (lo hi : Int) (hle : lo ≤ hi) :
    typeOf gfns fns 5 [] [] [] (.require (.knight n lo hi (.occurrence (.author a)))) = none := by
  simp [typeOf, hle, reqOK, live, normF, Ident.src, Src.releasing]

theorem author_sub_self_refused (gfns : List GItem) (fns : List Expr)
    (n a : Nat) (lo hi : Int) (hle : lo ≤ hi) :
    typeOf gfns fns 5 [] [] []
      (.require (.sub (.knight n lo hi (.occurrence (.author a)))
                      (.knight n lo hi (.occurrence (.author a))))) = none := by
  simp [typeOf, hle, reqOK, live, normF, tyScale, tyAdd, appF, scaleF, Ident.src,
    Src.releasing, SSet.join]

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
example : eval μ0 [] oracle wFns 10 [] [] (.sub (.call 1 0 k3) (.call 2 0 k3)) =
    .ok (.kn 0 [{ src := .quantity 3, lo := 0, hi := 1, c := 1, kn := true },
                { src := .quantity 3, lo := 0, hi := 1, c := -1, kn := true }]) := by rfl

/-- Two calls that create fresh residues do not cancel: the residues of
    `sq(k)` at call sites 1 and 2 are distinct sources. -/
example : Src.fresh 7 [1] ≠ Src.fresh 7 [2] := by decide

/-- The A and K sets are kept apart: a Knightian and an aleatory source. -/
example : typeOf [] wFns 10 [] [] [] (.add k3 g5) =
    some (.kn (.known [.quantity 5]) (.known [.quantity 3]) (some [(.quantity 3, 1)])) := by rfl

/-- `require` refuses a Knightian value and accepts an aleatory one (a GUM
    uncertainty is a precise bound); `requireExact` refuses both. -/
example : typeOf [] wFns 10 [] [] [] (.require k3) = none := by rfl
example : typeOf [] wFns 10 [] [] [] (.require g5) = some .num := by rfl
example : typeOf [] wFns 10 [] [] [] (.requireExact g5) = none := by rfl
example : typeOf [] wFns 10 [] [] [] (.requireExact (.lit 4)) = some .num := by rfl

/-- The square of an aleatory value has an aleatory residue only: its K set
    stays empty, so `require` still accepts it. -/
example : typeOf [] wFns 10 [] [] [] (.require (.call 1 1 g5)) = some .num := by rfl

/-- The square of a Knightian value puts its residue in the K set too. -/
example : typeOf [] wFns 10 [] [] [] (.require (.call 1 1 k3)) = none := by rfl

/-- Per-field projection: field 0 is Knightian, field 1 is a literal; the
    projection of field 1 satisfies `require`, field 0 does not. -/
def rec01 : Expr := .pair k3 (.lit 7)
example : typeOf [] wFns 10 [] [] [] (.require (.snd rec01)) = some .num := by rfl
example : typeOf [] wFns 10 [] [] [] (.require (.fst rec01)) = none := by rfl
example : eval μ0 [] oracle wFns 10 [] [] (.require (.snd rec01)) = .ok (.num 7) := by rfl

/-- An imported named source with the same bounds agrees; with conflicting
    bounds the table is refused (E314). -/
example : consistentB [(3, 0, 1), (3, 0, 1)] = true := by decide
example : consistentB [(3, 0, 1), (3, 2, 3)] = false := by decide

/-- Reversed bounds are refused by the checker. -/
example : typeOf [] wFns 10 [] [] [] (.knight 3 2 1 .quantity) = none := by rfl

/-! Source-driven residue (2026-12-04): a product of two term-free Knowledge
    values is exact in the type and creates no residue at run time. -/
example : typeOf [] wFns 10 [(0, .kn (.known []) (.known []) (some []))] [] []
      (.mulk 5 (.var 0) (.var 0)) = some (.kn (.known []) (.known []) (some [])) := by rfl
example : eval μ0 [] oracle wFns 10 [(0, .kn 3 [])] [] (.mulk 5 (.var 0) (.var 0)) =
    .ok (.kn 9 []) := by rfl
/-- Any source reaching an operand still produces the residue in A. -/
example : typeOf [] wFns 10 [(0, .kn (.known [.quantity 2]) (.known []) (some []))] [] []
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
    typeOf [] wFns 10 [] [] [] (.require (.let_ 0 wq (.sub (.var 0) (.var 0)))) = some .num ∧
    eval μ0 [] oracle wFns 10 [] [] (.require (.let_ 0 wq (.sub (.var 0) (.var 0)))) =
      .ok (.num 0) := by
  constructor <;> rfl

/-- W2 (quantity): two SEPARATE `knight q 0 1 quantity` subtracted are one
    unknown shared by name: accepted, evaluates to `0`. -/
theorem w2_quantity_shared :
    typeOf [] wFns 10 [] [] [] (.require (.sub wq wq)) = some .num ∧
    eval μ0 [] oracle wFns 10 [] [] (.require (.sub wq wq)) = .ok (.num 0) := by
  constructor <;> rfl

/-- W2 (io, distinct): two occurrences with different `io` keys (the same
    digest, rows 1 and 2) are two unknowns: refused. -/
theorem w2_io_distinct :
    typeOf [] wFns 10 [] [] []
      (.require (.sub (.knight 1 0 1 (.occurrence (.io 9 1)))
                      (.knight 1 0 1 (.occurrence (.io 9 2))))) = none ∧
    eval μ0 [] oracle wFns 10 [] []
      (.require (.sub (.knight 1 0 1 (.occurrence (.io 9 1)))
                      (.knight 1 0 1 (.occurrence (.io 9 2))))) = .error .imprecise := by
  constructor <;> rfl

/-- W2 (io, same): the same `io` key on both sides is the same observation:
    accepted, evaluates to `0`. -/
theorem w2_io_same :
    typeOf [] wFns 10 [] [] []
      (.require (.sub (.knight 1 0 1 (.occurrence (.io 9 1)))
                      (.knight 1 0 1 (.occurrence (.io 9 1))))) = some .num ∧
    eval μ0 [] oracle wFns 10 [] []
      (.require (.sub (.knight 1 0 1 (.occurrence (.io 9 1)))
                      (.knight 1 0 1 (.occurrence (.io 9 1))))) = .ok (.num 0) := by
  constructor <;> rfl

/-- W2 (author, same): the same `author` key on both sides never releases:
    refused. -/
theorem w2_author_same :
    typeOf [] wFns 10 [] [] []
      (.require (.sub (.knight 1 0 1 (.occurrence (.author 7)))
                      (.knight 1 0 1 (.occurrence (.author 7))))) = none ∧
    eval μ0 [] oracle wFns 10 [] []
      (.require (.sub (.knight 1 0 1 (.occurrence (.author 7)))
                      (.knight 1 0 1 (.occurrence (.author 7))))) = .error .imprecise := by
  constructor <;> rfl

/-- W3: distinct quantity names are distinct unknowns: `q - r` is refused. -/
theorem w3_distinct_names :
    typeOf [] wFns 10 [] [] [] (.require (.sub wq wr)) = none ∧
    eval μ0 [] oracle wFns 10 [] [] (.require (.sub wq wr)) = .error .imprecise := by
  constructor <;> rfl

/-- Zd: a syntactic multiplication by the literal `0` is a proved zero
    coefficient; the term stays as a trace but does not block `require`. -/
theorem zd_scale_zero :
    typeOf [] wFns 10 [] [] [] (.require (.scale 0 wq)) = some .num ∧
    eval μ0 [] oracle wFns 10 [] [] (.require (.scale 0 wq)) = .ok (.num 0) := by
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
  | .tvar _ => none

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
    ((typeOf [] [] 1 [] [] [] (.lit center)).bind ScalarTy.ofCore).map ScalarTy.sourceSets =
      some (.known [], .known []) := rfl

/-- D25 a successfully elaborated measurement has a nonempty static source set
    (Madaros declared-zero diagnostic TBD). -/
theorem measure_nonempty_sources (center : Int) (name : Nat) (sd : Int) (e : Expr)
    (h : measure center name sd = .ok e) :
    ((typeOf [] [] 2 [] [] [] e).bind ScalarTy.ofCore).map ScalarTy.sourceSets =
      some (.known [.quantity name], .known []) ∧
    eval μ0 [] oracle [] 2 [] [] e =
      .ok (.kn center [{ src := .quantity name, lo := -sd, hi := sd, c := 1, kn := false }]) := by
  by_cases hz : sd = 0
  · simp [measure, hz] at h
  · simp [measure, hz] at h
    subst e
    exact ⟨rfl, by simp [eval, addV]⟩

/-- D25 a literal zero declared uncertainty is refused (Madaros code TBD). -/
theorem declared_zero_uncertainty_refused (center : Int) (name : Nat) :
    measure center name 0 = .error .declaredZero := rfl

/-! ## 13. E11: generic scope and obligation (e) -/

/-- E11: well-scopedness of an expression against a `tabs` arity (`nv`) with
    `where` clause `Δ` (spec §8.3): every free type variable is bound by
    `tabs`, every hole receiver by `where`. Scope refusal lives in E12
    (Core Lint); here it is a predicate that the substitution lemmas need. -/
def WFE : Nat → List GBound → Expr → Prop
  | _, _, .lit _ => True
  | _, _, .knight _ _ _ _ => True
  | _, _, .gauss _ _ => True
  | _, _, .var _ => True
  | nv, Δ, .let_ _ e b => WFE nv Δ e ∧ WFE nv Δ b
  | nv, Δ, .add a b => WFE nv Δ a ∧ WFE nv Δ b
  | nv, Δ, .sub a b => WFE nv Δ a ∧ WFE nv Δ b
  | nv, Δ, .scale _ a => WFE nv Δ a
  | nv, Δ, .mulk _ a b => WFE nv Δ a ∧ WFE nv Δ b
  | nv, Δ, .pair a b => WFE nv Δ a ∧ WFE nv Δ b
  | nv, Δ, .fst a => WFE nv Δ a
  | nv, Δ, .snd a => WFE nv Δ a
  | nv, Δ, .call _ _ a => WFE nv Δ a
  | nv, Δ, .opq _ a => WFE nv Δ a
  | nv, Δ, .require a => WFE nv Δ a
  | nv, Δ, .requireExact a => WFE nv Δ a
  | nv, Δ, .gcall _ _ args a => (∀ t ∈ args, WFT nv t) ∧ WFE nv Δ a
  | nv, Δ, .mcall tv _ a => tv < Δ.length ∧ WFE nv Δ a

/-- E11: `substTy` agrees on well-scoped types when the substitutions agree
    on every bound index. -/
theorem substTy_congr_WFT {nv : Nat} {σ ς : Nat → Ty}
    (h : ∀ α, α < nv → σ α = ς α) :
    ∀ {τ : Ty}, WFT nv τ → substTy σ τ = substTy ς τ := by
  intro τ
  induction τ with
  | num => intro; rfl
  | kn _ _ _ => intro; rfl
  | pair t u iht ihu => intro hw; obtain ⟨h1, h2⟩ := hw; simp [substTy, iht h1, ihu h2]
  | tvar α => intro hw; exact h α hw

/-- E11: `substExpr` agrees on well-scoped expressions when the substitutions
    agree on every bound index. In particular a substitution that fixes all
    of an item's indices leaves its body untouched: capture is impossible
    because no expression binds a type variable (spec §8.3). -/
theorem substExpr_congr_WFE {nv : Nat} {σ ς : Nat → Ty}
    (h : ∀ α, α < nv → σ α = ς α) {Δ : List GBound} :
    ∀ {e : Expr}, WFE nv Δ e → substExpr σ e = substExpr ς e := by
  intro e
  induction e with
  | lit _ => intro; rfl
  | knight _ _ _ _ => intro; rfl
  | gauss _ _ => intro; rfl
  | var _ => intro; rfl
  | let_ _ _ _ ihe ihb => intro hw; obtain ⟨h1, h2⟩ := hw; simp only [substExpr, ihe h1, ihb h2]
  | add _ _ ihe ihb => intro hw; obtain ⟨h1, h2⟩ := hw; simp only [substExpr, ihe h1, ihb h2]
  | sub _ _ ihe ihb => intro hw; obtain ⟨h1, h2⟩ := hw; simp only [substExpr, ihe h1, ihb h2]
  | scale _ _ ihe => intro hw; simp only [substExpr, ihe hw]
  | mulk _ _ _ ihe ihb => intro hw; obtain ⟨h1, h2⟩ := hw; simp only [substExpr, ihe h1, ihb h2]
  | pair _ _ ihe ihb => intro hw; obtain ⟨h1, h2⟩ := hw; simp only [substExpr, ihe h1, ihb h2]
  | fst _ ihe => intro hw; simp only [substExpr, ihe hw]
  | snd _ ihe => intro hw; simp only [substExpr, ihe hw]
  | call _ _ _ ihe => intro hw; simp only [substExpr, ihe hw]
  | opq _ _ ihe => intro hw; simp only [substExpr, ihe hw]
  | require _ ihe => intro hw; simp only [substExpr, ihe hw]
  | requireExact _ ihe => intro hw; simp only [substExpr, ihe hw]
  | gcall _ _ args _ ihe =>
    intro hw
    obtain ⟨hargs, ha⟩ := hw
    have hmap : args.map (substTy σ) = args.map (substTy ς) :=
      List.map_congr_left (fun t ht => substTy_congr_WFT h (hargs t ht))
    simp only [substExpr, hmap, ihe ha]
  | mcall _ _ _ ihe => intro hw; obtain ⟨h1, h2⟩ := hw; simp only [substExpr, ihe h2]

/-- E11: the identity substitution leaves every type untouched. -/
theorem substTy_id : ∀ (τ : Ty), substTy (fun α => .tvar α) τ = τ
  | .num => rfl
  | .kn _ _ _ => rfl
  | .pair t u => by simp [substTy, substTy_id t, substTy_id u]
  | .tvar _ => rfl

/-- E11: the identity substitution leaves every expression untouched. -/
theorem substExpr_id : ∀ (e : Expr), substExpr (fun α => .tvar α) e = e
  | .lit _ => rfl
  | .knight _ _ _ _ => rfl
  | .gauss _ _ => rfl
  | .var _ => rfl
  | .let_ _ e b => by simp [substExpr, substExpr_id e, substExpr_id b]
  | .add a b => by simp [substExpr, substExpr_id a, substExpr_id b]
  | .sub a b => by simp [substExpr, substExpr_id a, substExpr_id b]
  | .scale _ a => by simp [substExpr, substExpr_id a]
  | .mulk _ a b => by simp [substExpr, substExpr_id a, substExpr_id b]
  | .pair a b => by simp [substExpr, substExpr_id a, substExpr_id b]
  | .fst a => by simp [substExpr, substExpr_id a]
  | .snd a => by simp [substExpr, substExpr_id a]
  | .call _ _ a => by simp [substExpr, substExpr_id a]
  | .opq _ a => by simp [substExpr, substExpr_id a]
  | .require a => by simp [substExpr, substExpr_id a]
  | .requireExact a => by simp [substExpr, substExpr_id a]
  | .gcall _ _ args a => by
      have hmap : args.map (substTy fun α => .tvar α) = args := by
        induction args with
        | nil => rfl
        | cons t _ ih => simp [substTy_id t, ih]
      simp [substExpr, hmap, substExpr_id a]
  | .mcall _ _ a => by simp [substExpr, substExpr_id a]

/-- E11: a substitution that fixes every bound index leaves a well-scoped
    expression untouched. -/
theorem substExpr_WFE {nv : Nat} {σ : Nat → Ty}
    (hσ : ∀ α, α < nv → σ α = .tvar α) {Δ : List GBound} {e : Expr}
    (hw : WFE nv Δ e) : substExpr σ e = e := by
  have h := substExpr_congr_WFE (ς := fun α => .tvar α) (fun α hα => hσ α hα) hw
  simpa [substExpr_id] using h

/-- E11: `σ` fills the hole at `α` (spec §8.4): it replaces an abstract
    receiver by a concretely Knightian-clean type, discharging the hole by
    design. Filling is linking, not silent refinement. -/
def FillsHole (σ : Nat → Ty) (α : Nat) : Prop :=
  σ α = .num ∨ ∃ A l, σ α = .kn A (.known []) (some l) ∧ live l = false

/-- E11, obligation (e): monomorphization preserves typing and source sets.
    Substituting the item's type parameters preserves typing at the
    substituted type, with identical source sets and surviving refusals —
    for substitutions that fill no hole. A substitution that maps an
    abstract hole receiver to a concretely clean type fills the hole by
    design (the "filled at instantiation" half of decision 10); that
    refinement is linking, covered by `hole_fill_var`, not silent. -/
theorem mono_subst (gfns : List GItem) (fns : List Expr)
    (σ : Nat → Ty) (hNF : ∀ α, ¬ FillsHole σ α)
    (hsfns : ∀ b ∈ fns, WFE 0 [] b)
    (hsgfns : ∀ g ∈ gfns, WFE g.nparams g.bounds g.body) :
    ∀ (fuel : Nat) (Γ : List (Nat × Ty)) (Δ : List GBound) (p : List Nat)
      (e : Expr) (τ : Ty),
    typeOf gfns fns fuel Γ Δ p e = some τ →
    typeOf gfns fns fuel (substΓ σ Γ) Δ p (substExpr σ e) =
      some (substTy σ τ) := by
  intro fuel
  induction fuel with
  | zero => intro Γ Δ p e τ ht; simp [typeOf] at ht
  | succ fuel ih =>
    intro Γ Δ p e τ ht
    cases e with
    | lit v => simp [typeOf] at ht; subst ht; simp [typeOf, substExpr, substTy]
    | knight n lo hi id =>
      by_cases hle : lo ≤ hi
      · simp [typeOf, hle] at ht; subst ht
        simp only [typeOf, substExpr, substTy, if_pos hle]
      · simp [typeOf, hle] at ht
    | gauss n sd =>
      simp [typeOf] at ht; subst ht; simp [typeOf, substExpr, substTy]
    | var x =>
      simp only [typeOf] at ht
      simp only [typeOf, substExpr, lookup_substΓ, ht, Option.map_some]
    | let_ x e1 b =>
      simp only [typeOf] at ht
      cases h1 : typeOf gfns fns fuel Γ Δ p e1 with
      | none => simp [h1] at ht
      | some t1 =>
        simp only [h1] at ht
        have ih1 := ih Γ Δ p e1 t1 h1
        have ih2 := ih ((x, t1) :: Γ) Δ p b τ ht
        simp only [substΓ, List.map_cons] at ih2
        simp only [typeOf, substExpr, ih1]
        exact ih2
    | add a b =>
      simp only [typeOf] at ht
      cases h1 : typeOf gfns fns fuel Γ Δ p a with
      | none => simp [h1] at ht
      | some ta =>
        simp only [h1] at ht
        cases h2 : typeOf gfns fns fuel Γ Δ p b with
        | none => simp [h2] at ht
        | some tb =>
          simp only [h2] at ht
          have ih1 := ih Γ Δ p a ta h1
          have ih2 := ih Γ Δ p b tb h2
          simp only [typeOf, substExpr, ih1, ih2]
          exact tyAdd_subst σ ht
    | sub a b =>
      simp only [typeOf] at ht
      cases h1 : typeOf gfns fns fuel Γ Δ p a with
      | none => simp [h1] at ht
      | some ta =>
        simp only [h1] at ht
        cases h2 : typeOf gfns fns fuel Γ Δ p b with
        | none => simp [h2] at ht
        | some tb =>
          simp only [h2] at ht
          cases h3 : tyScale (-1) tb with
          | none => simp [h3] at ht
          | some tb' =>
            simp only [h3] at ht
            have ih1 := ih Γ Δ p a ta h1
            have ih2 := ih Γ Δ p b tb h2
            have hs := tyScale_subst (-1) σ h3
            simp only [typeOf, substExpr, ih1, ih2, hs]
            exact tyAdd_subst σ ht
    | scale c a =>
      simp only [typeOf] at ht
      cases h1 : typeOf gfns fns fuel Γ Δ p a with
      | none => simp [h1] at ht
      | some ta =>
        simp only [h1] at ht
        have ih1 := ih Γ Δ p a ta h1
        simp only [typeOf, substExpr, ih1]
        exact tyScale_subst c σ ht
    | mulk node a b =>
      simp only [typeOf] at ht
      cases h1 : typeOf gfns fns fuel Γ Δ p a with
      | none => simp [h1] at ht
      | some ta =>
        simp only [h1] at ht
        cases h2 : typeOf gfns fns fuel Γ Δ p b with
        | none => simp [h2] at ht
        | some tb =>
          simp only [h2] at ht
          have ih1 := ih Γ Δ p a ta h1
          have ih2 := ih Γ Δ p b tb h2
          simp only [typeOf, substExpr, ih1, ih2]
          exact tyMul_subst node p σ ht
    | pair a b =>
      simp only [typeOf] at ht
      cases h1 : typeOf gfns fns fuel Γ Δ p a with
      | none => simp [h1] at ht
      | some ta =>
        simp only [h1] at ht
        cases h2 : typeOf gfns fns fuel Γ Δ p b with
        | none => simp [h2] at ht
        | some tb =>
          simp [h2] at ht; subst ht
          simp [typeOf, substExpr, substTy]
          have ih1 := ih Γ Δ p a ta h1
          have ih2 := ih Γ Δ p b tb h2
          simp only [typeOf, substExpr, ih1, ih2]
    | fst a =>
      simp only [typeOf] at ht
      cases h1 : typeOf gfns fns fuel Γ Δ p a with
      | none => simp [h1] at ht
      | some ta =>
        simp only [h1] at ht
        cases ta with
        | num => simp at ht
        | kn _ _ _ => simp at ht
        | tvar _ => simp at ht
        | pair t1 t2 =>
          simp at ht; subst ht
          have ih1 := ih Γ Δ p a (Ty.pair t1 t2) h1
          simp only [typeOf, substExpr, ih1, substTy]
    | snd a =>
      simp only [typeOf] at ht
      cases h1 : typeOf gfns fns fuel Γ Δ p a with
      | none => simp [h1] at ht
      | some ta =>
        simp only [h1] at ht
        cases ta with
        | num => simp at ht
        | kn _ _ _ => simp at ht
        | tvar _ => simp at ht
        | pair t1 t2 =>
          simp at ht; subst ht
          have ih1 := ih Γ Δ p a (Ty.pair t1 t2) h1
          simp only [typeOf, substExpr, ih1, substTy]
    | call site f a =>
      simp only [typeOf] at ht
      cases h1 : typeOf gfns fns fuel Γ Δ p a with
      | none => simp [h1] at ht
      | some ta =>
        simp only [h1] at ht
        cases hf : fns[f]? with
        | none => simp [hf] at ht
        | some body =>
          simp only [hf] at ht
          have ih1 := ih Γ Δ p a ta h1
          have hclosed : substExpr σ body = body :=
            substExpr_WFE (fun α hα => absurd hα (Nat.not_lt_zero α))
              (hsfns body (List.mem_of_getElem? hf))
          have ih2 := ih [(0, ta)] Δ (site :: p) body τ ht
          simp only [substΓ, List.map_cons, List.map_nil] at ih2
          rw [hclosed] at ih2
          simpa [typeOf, substExpr, ih1, hf] using ih2
    | opq f a =>
      simp only [typeOf] at ht
      cases h1 : typeOf gfns fns fuel Γ Δ p a with
      | none => simp [h1] at ht
      | some ta =>
        simp [h1] at ht; subst ht
        have ih1 := ih Γ Δ p a ta h1
        simp only [typeOf, substExpr, ih1, substTy]
    | require a =>
      simp only [typeOf] at ht
      cases h1 : typeOf gfns fns fuel Γ Δ p a with
      | none => simp [h1] at ht
      | some ta =>
        simp only [h1] at ht
        cases ta with
        | num =>
          simp at ht; subst ht
          have ih1 := ih Γ Δ p a Ty.num h1
          simp only [typeOf, substExpr, ih1, substTy]
        | kn A k f =>
          by_cases hr : reqOK k f = true
          · simp [hr] at ht; subst ht
            have ih1 := ih Γ Δ p a (Ty.kn A k f) h1
            simp only [typeOf, substExpr, ih1, substTy, hr, if_true]
          · simp [hr] at ht
        | tvar _ => simp at ht
        | pair _ _ => simp at ht
    | requireExact a =>
      simp only [typeOf] at ht
      cases h1 : typeOf gfns fns fuel Γ Δ p a with
      | none => simp [h1] at ht
      | some ta =>
        simp only [h1] at ht
        cases ta with
        | num =>
          simp at ht; subst ht
          have ih1 := ih Γ Δ p a Ty.num h1
          simp only [typeOf, substExpr, ih1, substTy]
        | tvar _ => simp at ht
        | pair _ _ => simp at ht
        | kn A k f =>
          cases A with
          | unknown => simp at ht
          | known S =>
            cases S with
            | cons _ _ => simp at ht
            | nil =>
              cases k with
              | unknown => simp at ht
              | known S' =>
                cases S' with
                | cons _ _ => simp at ht
                | nil =>
                  simp at ht; subst ht
                  have ih1 := ih Γ Δ p a (Ty.kn _ _ _) h1
                  simp only [typeOf, substExpr, ih1, substTy]
    | gcall site f args a =>
      simp only [typeOf] at ht
      cases h1 : typeOf gfns fns fuel Γ Δ p a with
      | none => simp [h1] at ht
      | some ta =>
        simp only [h1] at ht
        cases hf : gfns[f]? with
        | none => simp [hf] at ht
        | some item =>
          simp only [hf] at ht
          by_cases har : args.length != item.nparams
          · rw [if_pos har] at ht; simp at ht
          · rw [if_neg har] at ht
            have ih1 := ih Γ Δ p a ta h1
            have hscope : WFE item.nparams item.bounds item.body :=
              hsgfns item (List.mem_of_getElem? hf)
            have har2 : ¬ args.length ≠ item.nparams := by simpa using har
            have hlen : args.length = item.nparams := by simpa using har2
            have har' : ¬ (args.map (substTy σ)).length != item.nparams := by
              simpa [List.length_map, hlen] using har
            have hcomp : ∀ α, α < item.nparams →
                substTy σ (mkSub args item.nparams α) =
                mkSub (args.map (substTy σ)) item.nparams α := by
              intro α hα
              have hmem : α < args.length := hlen ▸ hα
              unfold mkSub
              rw [map_getElem_opt, List.getElem?_eq_getElem hmem]
              simp
            have hcongr : substExpr (mkSub (args.map (substTy σ)) item.nparams) item.body =
                substExpr σ (substExpr (mkSub args item.nparams) item.body) := by
              rw [substExpr_comp]
              exact substExpr_congr_WFE (fun α hα => (hcomp α hα).symm) hscope
            have ih2 := ih [(0, ta)] item.bounds (site :: p)
              (substExpr (mkSub args item.nparams) item.body) τ ht
            have henv : substΓ σ [(0, ta)] = [(0, substTy σ ta)] := rfl
            rw [henv] at ih2
            simp only [typeOf, substExpr, ih1, hf, har', hcongr]
            rw [if_neg (by decide)]
            exact ih2
    | mcall tv m a =>
      simp only [typeOf] at ht
      cases hbnd : boundOf Δ tv with
      | none => simp [hbnd] at ht
      | some c =>
        cases c with
        | preservesNoK =>
          simp only [typeOf, hbnd] at ht
          cases h1 : typeOf gfns fns fuel Γ Δ p a with
          | none => simp [h1] at ht
          | some ta =>
            simp [h1] at ht
            subst ht
            have ih1 := ih Γ Δ p a ta h1
            have hcomm : holeTy (substTy σ ta) = substTy σ (holeTy ta) := by
              cases ta with
              | num => rfl
              | kn a k f =>
                by_cases hc : holeClean k f = true
                · simp [holeTy, hc, substTy]
                · simp [holeTy, hc, substTy]
              | pair _ _ => simp only [holeTy, substTy]
              | tvar α =>
                generalize hs : σ α = s
                cases s with
                | num => exfalso; exact hNF α (Or.inl hs)
                | kn a k f =>
                  by_cases hc : holeClean k f = true
                  · exfalso
                    obtain ⟨l, rfl, rfl, hq⟩ := holeClean_eq hc
                    exact hNF α (Or.inr ⟨_, _, hs, hq⟩)
                  · simp [holeTy, hc, hs, substTy]
                | pair _ _ => simp [holeTy, hs, substTy]
                | tvar _ => simp [holeTy, hs, substTy]
            simp only [typeOf, substExpr, ih1, hbnd, hcomm]

/-- E11: generic-to-generic substitution never fills a hole, so it commutes
    unconditionally: composing generics preserves typing and sets. -/
theorem mono_generic_generic (gfns : List GItem) (fns : List Expr)
    (σ : Nat → Ty) (hs : ∀ α, ∃ β, σ α = .tvar β)
    (hsfns : ∀ b ∈ fns, WFE 0 [] b)
    (hsgfns : ∀ g ∈ gfns, WFE g.nparams g.bounds g.body) :
    ∀ (fuel : Nat) (Γ : List (Nat × Ty)) (Δ : List GBound) (p : List Nat)
      (e : Expr) (τ : Ty),
    typeOf gfns fns fuel Γ Δ p e = some τ →
    typeOf gfns fns fuel (substΓ σ Γ) Δ p (substExpr σ e) =
      some (substTy σ τ) :=
  mono_subst gfns fns σ
    (fun α h => by obtain ⟨β, hβ⟩ := hs α; simp [FillsHole, hβ] at h)
    hsfns hsgfns

/-- E11: filling a hole with a clean instantiation refines soundly (spec
    §8.4). The template with an abstract receiver has a fully open hole;
    instantiating the receiver with a concretely clean type discharges it.
    Both sides are kernel-checked; the general filling behavior is this
    lemma, not a silent exception to (e). -/
theorem hole_fill_var (gfns : List GItem) (fns : List Expr)
    (σ : Nat → Ty) {Γ : List (Nat × Ty)} {Δ : List GBound} {p : List Nat}
    {tv m x α : Nat} {A : SSet} {l : LinF}
    (hb : boundOf Δ tv = some .preservesNoK)
    (hg : lookupE x Γ = some (.tvar α))
    (hs : σ α = .kn A (.known []) (some l)) (hq : live l = false) :
    typeOf gfns fns 2 Γ Δ p (.mcall tv m (.var x)) =
      some (.kn .unknown .unknown none) ∧
    typeOf gfns fns 2 (substΓ σ Γ) Δ p (.mcall tv m (.var x)) =
      some (.kn .unknown (.known []) (some [])) := by
  have hlook : lookupE x (substΓ σ Γ) = some (.kn A (.known []) (some l)) := by
    simp [lookup_substΓ, hg, hs, substTy]
  constructor
  · simp [typeOf, hb, hg, holeTy]
  · simp [typeOf, hb, hlook, holeTy, holeClean_of hq]

/-! ## 14. E11: generic witnesses (kernel-checked, non-vacuous) -/

/-- E11: the identity generic item: one `tabs` binder, no bounds, the value
    argument returned. -/
def gId : GItem := ⟨1, [], .var 0⟩

theorem gId_WF : GItem.WF gId := by intro b hb; simp [gId] at hb

/-- E11: a well-scoped generic item with a `PreservesNoK` bound. -/
def gDup : GItem := ⟨1, [{ tv := 0, c := .preservesNoK }], .mcall 0 0 (.var 0)⟩

theorem gDup_WF : GItem.WF gDup := by
  intro b hb
  simp [gDup] at hb
  subst hb
  decide

/-- E11: explicit application of the identity item at `num`. -/
theorem gcall_id_num :
    typeOf [gId] [] 2 [] [] [] (.gcall 9 0 [.num] (.lit 5)) = some .num := rfl

/-- E11: generic-to-generic application threads the caller's variable
    through untouched. -/
theorem gcall_id_tvar :
    typeOf [gId] [] 2 [(0, .num)] [] [] (.gcall 9 0 [.tvar 3] (.var 0)) =
      some .num := rfl

/-- E11: arity mismatch is refused (E315 class). -/
theorem gcall_arity_refused :
    typeOf [gId] [] 2 [] [] [] (.gcall 9 0 [] (.lit 5)) = none := rfl

/-- E11: calling an unknown item is refused. -/
theorem gcall_unknown_refused :
    typeOf [gId] [] 2 [] [] [] (.gcall 9 4 [.num] (.lit 5)) = none := rfl

/-- E11: hole on a concretely clean operand is clean: `require` types. -/
theorem mcall_clean_ok :
    typeOf [gDup] [] 3 [] [{ tv := 0, c := .preservesNoK }] []
      (.mcall 0 7 (.gauss 5 1)) =
      some (.kn .unknown (.known []) (some [])) := rfl

theorem mcall_clean_require :
    typeOf [gDup] [] 4 [] [{ tv := 0, c := .preservesNoK }] []
      (.require (.mcall 0 7 (.gauss 5 1))) = some .num := rfl

/-- E11: hole on a Knightian-carrying operand stays open: `require` refused. -/
theorem mcall_dirty_open :
    typeOf [gDup] [] 3 [] [{ tv := 0, c := .preservesNoK }] []
      (.mcall 0 7 (.knight 3 1 2 .quantity)) =
      some (.kn .unknown .unknown none) := rfl

theorem mcall_dirty_require_refused :
    typeOf [gDup] [] 4 [] [{ tv := 0, c := .preservesNoK }] []
      (.require (.mcall 0 7 (.knight 3 1 2 .quantity))) = none := rfl

/-- E11: hole on an abstract receiver stays fully open: `require` refused
    (the contract cannot discharge the abstract). -/
theorem mcall_abstract_open :
    typeOf [gDup] [] 3 [(0, .tvar 0)] [{ tv := 0, c := .preservesNoK }] []
      (.mcall 0 7 (.var 0)) = some (.kn .unknown .unknown none) := rfl

theorem mcall_abstract_require_refused :
    typeOf [gDup] [] 4 [(0, .tvar 0)] [{ tv := 0, c := .preservesNoK }] []
      (.require (.mcall 0 7 (.var 0))) = none := rfl

/-- E11: hole on a pair operand is a conservative open hole. -/
theorem mcall_pair_open :
    typeOf [gDup] [] 3 [] [{ tv := 0, c := .preservesNoK }] []
      (.mcall 0 7 (.pair (.lit 1) (.lit 2))) =
      some (.kn .unknown .unknown none) := rfl

/-- E11: calling through an undeclared bound is refused (E315 class). -/
theorem mcall_unbound_refused :
    typeOf [gDup] [] 2 [] [] [] (.mcall 0 7 (.lit 1)) = none := rfl

/-- E11: the filled instance accepts `require` through the discharged hole. -/
theorem fill_flip_require :
    typeOf [gDup] [] 4
      (substΓ (fun _ => .kn (.known []) (.known []) (some [])) [(0, .tvar 0)])
      [{ tv := 0, c := .preservesNoK }] []
      (.require (.mcall 0 7 (.var 0))) = some .num := rfl

/-- E11: the fill flip, kernel-checked: the abstract template refuses
    `require`, the clean-filled instance accepts it. -/
theorem fill_flip_ok :
    typeOf [gDup] [] 4 [(0, .tvar 0)] [{ tv := 0, c := .preservesNoK }] []
      (.require (.mcall 0 7 (.var 0))) = none ∧
    typeOf [gDup] [] 4
      (substΓ (fun _ => .kn (.known []) (.known []) (some [])) [(0, .tvar 0)])
      [{ tv := 0, c := .preservesNoK }] []
      (.require (.mcall 0 7 (.var 0))) = some .num :=
  ⟨mcall_abstract_require_refused, fill_flip_require⟩

end SCCore
