import Sporos.Lineage

namespace Sporos

theorem tagL_word (o : Origin) (v : ValL) : (tagL [] o v).w = v.w := by
  rfl

def epistemicCounterexample : Prog where
  words := [{
    ins := 0, outs := 0, locals := 0,
    code := [.lit 0, .jz 4, .lit 99, .jmp 5, .lit 7, .prim .provget, .prim .exit],
    ann := [] }]
  data := []
  main := 0

def topWordL : ResL → Option Nat
  | .next s => s.ds.head?.map ValL.w
  | _ => none

def topWord : Res → Option Nat
  | .next s => s.ds.head?.map Val.w
  | _ => none

/-- The old v1 counterexample is now a regression witness: retaining `p` and
    `St.pc` makes the instrumented and ordinary semantics agree. -/
theorem epistemicCounterexample_lineage :
    topWordL (runL epistemicCounterexample noPhys 4
      (initL epistemicCounterexample 0 [])) = some 3 := by decide +kernel

theorem epistemicCounterexample_step :
    topWord (run epistemicCounterexample noPhys 4
      (init epistemicCounterexample 0 [])) = some 3 := by decide +kernel

theorem epistemicCounterexample_agrees :
    topWordL (runL epistemicCounterexample noPhys 4
      (initL epistemicCounterexample 0 [])) =
    topWord (run epistemicCounterexample noPhys 4
      (init epistemicCounterexample 0 [])) := by decide +kernel

end Sporos
