/-
E13 three-way agreement: Lean `typeOf` verdicts on the hand-elaborated
P1 corpus (tests/sc_twin_e13/corpus.tsv). Not a library root; run with
`lake env lean SCCoreE13Eval.lean` after `lake build SCCore`.
Only the `covered` rows appear here: bound-discharge verdicts need the
impl table, which `typeOf` does not model (GBound carries only the
contract), so those rows answer `uncovered`, never agreement.
Alpha mapping: lint/OCaml alpha T=1,U=2 are names; Lean tvar indices
are positions 0,1 in the item's tabs. Same programs, positional names.
-/
import SCCore

open SCCore

def verdict (o : Option Ty) : String := match o with | some _ => "accept" | none => "refuse"

def idItem : GItem := ⟨1, [], .var 0⟩
def g1 (args : List Ty) (a : Expr) : Option Ty :=
  typeOf [idItem] [] 16 [] [] [] (.gcall 0 0 args a)

-- P1-IDENTITY-INFER / P1-TURBOFISH-EXPLICIT / P1-ASSOC-IMPL: identity [num]
#eval IO.println s!"CASE P1-IDENTITY-INFER {verdict (g1 [.num] (.lit 7))}"
#eval IO.println s!"CASE P1-TURBOFISH-EXPLICIT {verdict (g1 [.num] (.lit 7))}"
#eval IO.println s!"CASE P1-ASSOC-IMPL {verdict (g1 [.num] (.lit 7))}"

-- P1-METHOD-NOCAPTURE: two tabs (impl outer, method inner), args [num, num]
#eval IO.println s!"CASE P1-METHOD-NOCAPTURE {verdict
  (typeOf [⟨2, [], .var 0⟩] [] 16 [] [] [] (.gcall 0 0 [.num, .num] (.lit 7)))}"

-- P1-CALLBACK-TUPLE: identity over a pair type / pair value
#eval IO.println s!"CASE P1-CALLBACK-TUPLE {verdict
  (g1 [.pair .num .num] (.pair (.lit 3) (.lit 4)))}"

-- P1-PHANTOM-STRUCT: tabs 1, alpha unused, body lit
#eval IO.println s!"CASE P1-PHANTOM-STRUCT {verdict
  (typeOf [⟨1, [], .lit 0⟩] [] 16 [] [] [] (.gcall 0 0 [.num] (.lit 0)))}"

-- P1-BOUND-METHOD-HOLE: template body mcall under declared PreservesNoK bound
#eval IO.println s!"CASE P1-BOUND-METHOD-HOLE {verdict
  (typeOf [] [] 16 [(0, .tvar 0)] [⟨0, .preservesNoK⟩] [] (.mcall 0 0 (.var 0)))}"

#eval IO.println "LEAN_E13_DONE covered=7"
