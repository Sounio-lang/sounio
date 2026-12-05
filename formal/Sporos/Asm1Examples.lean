/-
Sanity of the L1 specification `Sporos.Asm1.asm1`, checked by the kernel
(`decide +kernel`, never `native_decide`).

Predictions, written before the first build of this file (2026-12-03), one per
witness below:
* W0. On L1₀ texts (the examples of `AsmExamples.lean`), `asm1 = asm`.
* W1. A result declared `measured literal` from `(add (sensor 0) 1)` is accepted,
  and the bytes equal L1₀'s on the text with the annotations removed.
* W2. `speed` with `(divs d t)`, d in m and t in s, result m/s: accepted, same
  bytes as the stripped twin. With `(add d t)`: refused.
* W3. A result declared `measured` that returns `7`: refused.
* W4. A result declared `measured` from `(if c (sensor 0) 5)`: refused (the
  merge keeps the intersection). From `(if c (sensor 0) (sensor 1))`: accepted.
* W5. A parameter declared `measured`: the call `(f 5)` is refused, `(f (sensor 0))`
  is accepted.
* W6. A data cell in m: storing a sensor reading is accepted; storing a value in s
  is refused; loading it as a result in m is accepted, as a result in s refused.
* W7. A loop keeping `x` measured (`(set x (add x 1))`) is accepted with result
  `measured`; a loop overwriting it with a literal (`(set x 3)`) is refused.
* W8. A forward declaration with types and a definition without them: refused.

Added with the bytecode label checker (decision 23), predicted before its first
build (2026-12-03): W0–W8 still hold with `asm1` requiring `Labels.labelsOk`; and
* W9. `Labels.labelsOk` alone on the bytecode agrees with the text checker on
  every label witness (W1 accepted; W3, the W4, W5 and W7 refusals refused; their
  positive controls accepted), and accepts the unit refusals of W2 and W6, whose
  defect has no run-time counterpart.

Added with the signature/word agreement (`Labels.sigOk`, review of #3800), predicted
before its first build (2026-12-03): W0–W9 still hold; and
* W10. On raw bytecode whose word 0 declares no parameters (so `ins` should be 1)
  but has `ins = 0`, a call to it pops nothing at run time while the old checker
  popped one value; the literal 7 then reaches a parameter declared `measured`.
  `labelsOk` refuses it (`sigOk` fails). The aligned twin, word 0 with `ins = 1`,
  is accepted: the call pops the 7 and the sensor reading reaches the parameter.

Added with the post-fixed-point certificate (`Labels.postFix`, the hypothesis of
`Sporos.LabelsSound`), predicted before its first build (2026-12-04): W0–W10 still
hold unchanged, because every fixed point of `Labels.sweep` passes `postFix`.
-/
import Sporos.Asm1
-- Also imported so that lake builds the two example modules one after the other
-- (each peaks at about 3.5 GB) and so that W0 reuses the L1₀ example texts.
import Sporos.AsmExamples

namespace Sporos.Asm1.Examples

open Sporos Sporos.Asm Sporos.Asm1

def ok (s : String) : Bool := (asm1 (b s)).isSome
def no (s : String) : Bool := (asm1 (b s)).isNone
/-- The typed text and its stripped twin assemble to the same program. -/
def same (typed plain : String) : Bool :=
  match asm1 (b typed), asm (b plain) with
  | some p, some q => p.enc == q.enc
  | _, _ => false

/-! W0: L1₀ texts. -/

def l10Texts : List String :=
  [Asm.Examples.tiny, Asm.Examples.hello, Asm.Examples.evenOdd, Asm.Examples.implicitArg, Asm.Examples.mixedArgs]

theorem w0_l10 : l10Texts.all (fun s => (asm1 (b s)).map Prog.enc == (asm (b s)).map Prog.enc) = true := by
  decide +kernel

/-! W1 – W8. -/

theorem w1 : same "(word r () (((u) measured literal)) (add (sensor 0) 1)) (word main () 0 (drop (r)))"
                  "(word r () 1 (add (sensor 0) 1)) (word main () 0 (drop (r)))" = true := by
  decide +kernel

theorem w2 :
    same "(word speed ((d (u m 1)) (t (u s 1))) (((u m 1 s -1))) (divs d t)) (word main () 0)"
         "(word speed (d t) 1 (divs d t)) (word main () 0)" = true ∧
    no "(word speed ((d (u m 1)) (t (u s 1))) (((u m 1 s -1))) (add d t)) (word main () 0)" = true := by
  decide +kernel

theorem w3 : no "(word r () (((u) measured)) 7) (word main () 0)" = true := by
  decide +kernel

theorem w4 :
    no "(word r (c) (((u) measured)) (if c (sensor 0) 5)) (word main () 0)" = true ∧
    ok "(word r (c) (((u) measured)) (if c (sensor 0) (sensor 1))) (word main () 0)" = true := by
  decide +kernel

theorem w5 :
    no "(word f ((x (u) measured)) 0) (word main () 0 (f 5))" = true ∧
    ok "(word f ((x (u) measured)) 0) (word main () 0 (f (sensor 0)))" = true := by
  decide +kernel

theorem w6 :
    ok "(data pos i64 1 (u m 1)) (word main () 0 (st64 (sensor 0) pos))" = true ∧
    no "(data pos i64 1 (u m 1)) (word put ((x (u s 1))) 0 (st64 x pos)) (word main () 0)" = true ∧
    ok "(data pos i64 1 (u m 1)) (word get () (((u m 1))) (ld64 pos)) (word main () 0)" = true ∧
    no "(data pos i64 1 (u m 1)) (word get () (((u s 1))) (ld64 pos)) (word main () 0)" = true := by
  decide +kernel

theorem w7 :
    ok "(word r () (((u) measured)) (local x) (set x (sensor 0)) (while (ltu x 10) (set x (add x 1))) x) (word main () 0)" = true ∧
    no "(word r () (((u) measured)) (local x) (set x (sensor 0)) (while (ltu x 10) (set x 3)) x) (word main () 0)" = true := by
  decide +kernel

theorem w8 : no "(forward f ((x (u m 1))) 0) (word f (x) 0) (word main () 0)" = true := by
  decide +kernel

/-! W9: the bytecode label checker alone. -/

def bc (s : String) : Option Bool := bytecodeLabelsOk (b s)

theorem w9 :
    bc "(word r () (((u) measured literal)) (add (sensor 0) 1)) (word main () 0 (drop (r)))" = some true ∧
    bc "(word r () (((u) measured)) 7) (word main () 0)" = some false ∧
    bc "(word r (c) (((u) measured)) (if c (sensor 0) 5)) (word main () 0)" = some false ∧
    bc "(word r (c) (((u) measured)) (if c (sensor 0) (sensor 1))) (word main () 0)" = some true ∧
    bc "(word f ((x (u) measured)) 0) (word main () 0 (f 5))" = some false ∧
    bc "(word f ((x (u) measured)) 0) (word main () 0 (f (sensor 0)))" = some true ∧
    bc "(word r () (((u) measured)) (local x) (set x (sensor 0)) (while (ltu x 10) (set x (add x 1))) x) (word main () 0)" = some true ∧
    bc "(word r () (((u) measured)) (local x) (set x (sensor 0)) (while (ltu x 10) (set x 3)) x) (word main () 0)" = some false ∧
    bc "(word speed ((d (u m 1)) (t (u s 1))) (((u m 1 s -1))) (add d t)) (word main () 0)" = some true ∧
    bc "(data pos i64 1 (u m 1)) (word put ((x (u s 1))) 0 (st64 x pos)) (word main () 0)" = some true := by
  decide +kernel

/-! W10: signatures must agree with the words they describe. -/

/-- The review's program: word 1 declares one `measured` parameter; word 0 declares
none but takes no inputs at all. -/
def abiProg (ins0 : Nat) (code0 : List Instr) : Prog :=
  { words :=
      [ ⟨ins0, 0, 0, code0, []⟩,
        ⟨2, 0, 0, [.prim .drop, .prim .putn, .ret], []⟩,
        ⟨1, 0, 0, [.lit 0, .prim .sensor, .lit 7, .call 0, .lit 0, .call 1, .lit 0, .prim .exit], []⟩ ],
    data := [], main := 2 }

def abiSigs : List Labels.Sig := [([], []), ([Labels.L_MEASURED], [])]

theorem w10 :
    Labels.labelsOk abiSigs (abiProg 0 [.ret]) = false ∧
    Labels.labelsOk abiSigs (abiProg 1 [.prim .drop, .ret]) = true := by
  decide +kernel

end Sporos.Asm1.Examples
