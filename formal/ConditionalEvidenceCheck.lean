import ConditionalEvidence

open Sounio.ConditionalEvidence

-- Independent oracle for the two-marker fixture. The general EL+ decision
-- procedure is not used to generate the expected truth table.
private def assay (variant tag : Nat) (positive : Bool) : Logical :=
  if tag == 4 || variant == 1 then .unknown else
  let different := tag == 1 || tag == 2
  let expected := if variant == 2 then !different else different
  if positive == expected then .entailed else .conflict

-- Scores and uncertainties are integer ticks of 1/8. Each five-bit
-- digit encodes predicted, logic (two bits), uncertain and abstain.
private def digit (variant tag policy p u : Nat) : Nat :=
  let pos := decide (4 ≤ p)
  let weak := overlaps 4 p u
  let d := gate ⟨tag, p, u⟩ (policy == 1 || policy == 3) (policy ≥ 2)
    weak (assay variant tag pos)
  let status := match d.logic with
    | .unknown => 0
    | .entailed => 1
    | .conflict => 2
  pos.toNat + 2 * status + 8 * d.uncertain.toNat + 16 * d.abstain.toNat

def main : IO Unit := do
  let mut row := 0
  for v in [:3] do
    for tag in [:5] do
      for policy in [:4] do
        for p in [:9] do
          let mut packed := 0
          for u in [:9] do
            packed := 32 * packed + digit v tag policy p u
          IO.println s!"CASE {row} {packed}"
          row := row + 1
