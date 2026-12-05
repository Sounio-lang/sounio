/-
Provenance labels checked on Sporos bytecode: the authority of L1's labels
(decision 23, 2026-12-03). `Sporos.Asm1.check1` infers the same labels on the
text, as a diagnostic; this checker works on the program the VM runs, so its
soundness theorem can be stated against `Sporos.step` alone.

A label is a lower bound on a value's provenance: bit `L_MEASURED` says the value
carries at least one origin at a `sensor` instruction, `L_INPUT` at a `getb`,
`L_CLOCK` at a `clock`, `L_LITERAL` at a `lit`. A mask is a set of such bits.

The analysis, word by word, is a forward data flow over instruction indices:
* entry: the data stack holds the inputs (the arena base on top, mask 0, then
  the declared parameter masks, last parameter first); locals hold zero (mask 0);
* a primitive's results get the union of its operands' masks and its own class
  (`sensor`, `getb`, `clock`); stack shuffles, `pick`, `tor`/`fromr`/`rfetch`,
  `locget`/`locset` move a value with its own mask; `lit` pushes `L_LITERAL`;
  `str` pushes two values with mask 0;
* at a jump target the masks of the incoming states are intersected;
* a `call` moves the callee word's own `ins` and `outs`, as `Sporos.step` does;
  a signed callee requires its declared parameter masks of its explicit inputs
  and pushes its declared result masks; a `ret` requires the word's own;
* the signatures must agree with the words (`sigOk`): the analysis never
  assumes an arity the VM does not use.
Every rule mirrors `Sporos.execPrim` and `Sporos.step` (provenance only grows:
a result's provenance contains its operands'), which is what the soundness
theorem uses (`Sporos.LabelsSound`, `labels_sound`). The fixed point is reached
by sweeps (masks only lose bits) and is trusted only through `postFix`.
-/
import Sporos.Core

namespace Sporos.Labels

open Sporos

def L_MEASURED : Nat := 1
def L_INPUT : Nat := 2
def L_CLOCK : Nat := 4
def L_LITERAL : Nat := 8

/-- The class of an instruction, as the label of the origins it creates. -/
def instrClass : Instr → Nat
  | .prim .sensor => L_MEASURED
  | .prim .getb => L_INPUT
  | .prim .clock => L_CLOCK
  | .lit _ => L_LITERAL
  | _ => 0

/-- Declared masks of a word: explicit parameters (first parameter first) and
results (first result first). -/
abbrev Sig := List Nat × List Nat

structure LS where
  ds : List Nat
  rs : List Nat
  locs : List Nat
deriving DecidableEq, Repr

def meetL : List Nat → List Nat → Option (List Nat)
  | [], [] => some []
  | a :: as, b :: bs => (meetL as bs).map ((a &&& b) :: ·)
  | _, _ => none

def meetS (s t : LS) : Option LS := do
  pure ⟨← meetL s.ds t.ds, ← meetL s.rs t.rs, ← meetL s.locs t.locs⟩

/-- Masks of a primitive's results, top first, from its operands, top first. -/
def primMasks (p : Prim) (args : List Nat) : Option (List Nat) :=
  let m := args.foldl (· ||| ·) 0 ||| instrClass (.prim p)
  match p, args with
  | .dup, [a] => some [a, a]
  | .drop, [_] => some []
  | .swap, [c, a] => some [a, c]
  | .over, [c, a] => some [a, c, a]
  | .rot, [c, d, a] => some [a, c, d]
  | .nip, [c, _] => some [c]
  | .tuck, [c, a] => some [c, a, c]
  | .provget, [a] | .confget, [a] => some [m, a]
  | .demand, [_, a] => some [a]
  | .exit, [_] => some []
  | _, _ => if args.length = p.eff.1 then some (List.replicate p.eff.2 m) else none

/-- Masks `vs` (first first) meet the required ones. -/
def meets (vs req : List Nat) : Bool :=
  vs.length == req.length && (vs.zip req).all fun (v, r) => r &&& v == r

/-- The signatures describe the words they sit beside: signature `k` belongs to
word `k`, whose `ins` is its parameters plus the arena base and whose `outs` is
its results, and every mask names only the four classes. Words past the
signatures (such as the entry word) declare nothing. Without this, a call would
be analysed with the declared arity while `Sporos.step` moves `Word.ins` values,
and a value the analysis never saw could reach a declared parameter. -/
def sigOk (sigs : List Sig) (p : Prog) : Bool :=
  sigs.length ≤ p.words.length &&
  (sigs.zip p.words).all fun ((ps, os), w) =>
    w.ins == ps.length + 1 && w.outs == os.length && (ps ++ os).all (· < 16)

/-- Successor states of instruction `i` at index `pc` from state `s`: the
target indices with their states. `none` is a malformed step (excluded for
programs `checkProg` accepts). A call moves the callee word's own `ins` and
`outs`, as `Sporos.step` does; a signed callee's results carry its declared
masks (`sigOk` makes their number `outs`), an unsigned one's carry none. -/
def succs (sigs : List Sig) (words : List Word) (pc : Nat) (s : LS) : Instr → Option (List (Nat × LS))
  | .prim p => do
    let k := p.eff.1
    if s.ds.length < k then none else
    let res ← primMasks p (s.ds.take k)
    if p = .exit then pure [] else pure [(pc + 1, { s with ds := res ++ s.ds.drop k })]
  | .lit _ => some [(pc + 1, { s with ds := L_LITERAL :: s.ds })]
  | .str _ => some [(pc + 1, { s with ds := 0 :: 0 :: s.ds })]
  | .pick n => do let v ← s.ds[n]?; pure [(pc + 1, { s with ds := v :: s.ds })]
  | .tor => do let v ← s.ds.head?; pure [(pc + 1, { s with ds := s.ds.drop 1, rs := v :: s.rs })]
  | .fromr => do let v ← s.rs.head?; pure [(pc + 1, { s with rs := s.rs.drop 1, ds := v :: s.ds })]
  | .rfetch => do let v ← s.rs.head?; pure [(pc + 1, { s with ds := v :: s.ds })]
  | .locget i => do let v ← s.locs[i]?; pure [(pc + 1, { s with ds := v :: s.ds })]
  | .locset i => do
    let v ← s.ds.head?
    if i < s.locs.length then pure [(pc + 1, { s with ds := s.ds.drop 1, locs := s.locs.set i v })] else none
  | .jmp t => some [(t, s)]
  | .jz t | .jnz t => do
    let _ ← s.ds.head?
    let s' := { s with ds := s.ds.drop 1 }
    pure [(t, s'), (pc + 1, s')]
  | .call w => do
    let wd ← words[w]?
    if s.ds.length < wd.ins then none else
    let res := match sigs[w]? with
      | some (_, os) => os.reverse
      | none => List.replicate wd.outs 0
    pure [(pc + 1, { s with ds := res ++ s.ds.drop wd.ins })]
  | .ret => some []

/-- The obligations of instruction `i` in state `s`: a call gives a signed
callee's explicit inputs the declared masks (an unsigned callee requires
nothing); a `ret` gives the results the word's own. -/
def obliged (sigs : List Sig) (outs : List Nat) (s : LS) : Instr → Bool
  | .call w =>
    match sigs[w]? with
    | some (ps, _) => meets ((s.ds.drop 1).take ps.length).reverse ps
    | none => true
  | .ret => meets (s.ds.take outs.length).reverse outs
  | _ => true

/-- One sweep over the code: every reachable state flows to its successors. -/
def sweep (sigs : List Sig) (words : List Word) (code : List Instr) (st : List (Option LS)) : Option (List (Option LS)) :=
  (List.range code.length).foldlM (fun acc pc => do
    match acc[pc]?, code[pc]? with
    | some (some s), some i => do
      let ss ← succs sigs words pc s i
      ss.foldlM (fun acc2 (t, s') => do
        if t < acc2.length then
          match acc2[t]? with
          | some (some old) => pure (acc2.set t (some (← meetS old s')))
          | _ => pure (acc2.set t (some s'))
        else none) acc
    | _, _ => pure acc) st

/-- Sweep until nothing changes; masks only lose bits, so this ends. -/
def fixpoint (sigs : List Sig) (words : List Word) (code : List Instr) : List (Option LS) → Nat → Option (List (Option LS))
  | _, 0 => none
  | st, k + 1 => do
    let st' ← sweep sigs words code st
    if st' = st then pure st else fixpoint sigs words code st' k

/-- The entry state of word `w` under its signature: the arena base on top, then
the declared parameter masks, last parameter first. Under `sigOk` a signed word's
`ins` always matches; the other branch is an unsigned word (all masks 0). -/
def entryState (sig : Sig) (w : Word) : LS :=
  let ds := if w.ins = sig.1.length + 1 then 0 :: sig.1.reverse else List.replicate w.ins 0
  ⟨ds, [], List.replicate w.locals 0⟩

/-- Sweeps allowed: more than any descending chain of the masks can need for
programs within the capacities of `Sporos.Asm`. -/
def SWEEPS : Nat := 2 ^ 20

/-- The analysis of word `w` with signature `sig`; its states at the fixed point. -/
def wordStates (sigs : List Sig) (words : List Word) (sig : Sig) (w : Word) : Option (List (Option LS)) :=
  let init := (List.replicate w.code.length (none : Option LS)).set 0 (some (entryState sig w))
  fixpoint sigs words w.code init SWEEPS

/-- `a` claims no more than `b`: same length, and every bit of each mask of `a`
is set in the mask of `b` at the same position. -/
def leL : List Nat → List Nat → Bool
  | [], [] => true
  | a :: as, b :: bs => (a &&& b == a) && leL as bs
  | _, _ => false

def leS (a b : LS) : Bool := leL a.ds b.ds && leL a.rs b.rs && leL a.locs b.locs

/-- The states are a post-fixed point of the analysis of word `w`: one per
instruction, the entry state claims no more than `entryState`, and every
successor of a reachable state lands on a state that claims no more than what
flows into it. This is what the soundness theorem uses (`Sporos.LabelsSound`);
`fixpoint` only proposes the states, as `infer` proposes heights to
`checkWord`. A fixed point of `sweep` always passes this check. -/
def postFix (sigs : List Sig) (words : List Word) (sig : Sig) (w : Word) (st : List (Option LS)) : Bool :=
  st.length == w.code.length &&
  (match st[0]? with
   | some (some s0) => leS s0 (entryState sig w)
   | _ => w.code.isEmpty) &&
  (List.range w.code.length).all fun pc =>
    match st[pc]?, w.code[pc]? with
    | some (some s), some i =>
      match succs sigs words pc s i with
      | none => false
      | some ss => ss.all fun (t, s') =>
        match st[t]? with
        | some (some s'') => leS s'' s'
        | _ => false
    | _, _ => true

def wordOk (sigs : List Sig) (words : List Word) (sig : Sig) (w : Word) : Bool :=
  match wordStates sigs words sig w with
  | none => false
  | some st =>
    postFix sigs words sig w st &&
    (List.range w.code.length).all fun pc =>
      match st[pc]?, w.code[pc]? with
      | some (some s), some i => obliged sigs sig.2 s i
      | _, _ => true

/-- The labels of a program hold: the signatures describe their words (`sigOk`),
and every word checks with the signature at its index (words beyond the
signatures, such as the entry word, declare nothing). -/
def labelsOk (sigs : List Sig) (p : Prog) : Bool :=
  sigOk sigs p &&
  (p.words.zipIdx).all fun (w, k) => wordOk sigs p.words (sigs.getD k ([], [])) w

end Sporos.Labels
