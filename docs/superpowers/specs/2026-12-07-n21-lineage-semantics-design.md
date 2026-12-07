# N-21 Lineage Semantics Design

Status: design recorded from the N-21 brief; the brief supplies the execution authorization.

## Intent

Add an independent lineage semantics to `formal/Sporos` so that a value records the origins it is made from, rather than the larger fault-model blast radius carried by `Val.p` and `St.pc`. The existing `Val`, `Step`, `Labels`, `LabelsSound`, and all `Dag*` files remain unchanged.

## Goals

- Define `ValL`/`StL`, `stepL`, and `runL` instruction-by-instruction beside the current semantics.
- Preserve the exact word/control/shape/memory-word/output-byte/error behavior of `step`/`run` after provenance erasure.
- Prove `labels_sound_lineage` under the same `checkProg` and `labelsOk` hypotheses as `labels_sound`.
- State and prove lineage-to-blast-radius inclusion when the available representation permits it; otherwise report it as not established.
- Execute the real Asm1Examples fixtures and compare concrete lineage intersections with analysis masks and the immutable v2 Codex table.

## Non-goals and anti-goals

- Do not reinterpret or weaken `Val.p`, `St.pc`, `Phys.conf`, `Step`, or any DAG semantics.
- Do not call a synthetic execution or a partial port empirical validation.
- Do not change the frozen prediction text after the first build.

## Approaches

1. **Parallel state plus canonical erasure (selected).** Define a separate value/state/result and mirror every instruction. The erasure used for simulation has the same words and shape but maps `d` to `p` and resets the ordinary context field; one-step observation equivalence then supplies both the all-`n` simulation theorem and the bridge into the existing `LInv` proof. This keeps the existing invariant authoritative while making the lineage theorem genuinely stronger.
2. **Duplicate the complete label invariant for `ValL`.** This would avoid the erasure bridge but duplicate the long `LabelsSound` proof and every list invariant, creating two copies that can drift. It is rejected for auditability and maintenance.
3. **Embed lineage in `Val` or parameterize `Step`.** Rejected by the founder decision and explicitly outside this task's scope.

## Design decisions

- `ValL` has exactly `w : Nat` and `d : Prov`.
- `StL` mirrors the observable fields of `St`, replacing every `Val` with `ValL`; it does not carry `St.pc` because lineage does not use control-context accumulation.
- A non-passing primitive result is operand lineages followed by the executing instruction origin. Passed values are the moved lineage followed by that origin. Memory reads/copies retain the same memory-lineage contributions as `Step`, with `s.pc` removed. Nonempty `getb` uses the input-position origin; exhausted input uses the instruction origin.
- `jz`/`jnz` consume the condition only for control and do not alter any lineage.
- The proof-facing erasure maps `ValL.d` to `Val.p` and ignores the ordinary provenance/context fields when comparing observations. The simulation statement explicitly covers words, stack shapes, frames/control, memory words, output bytes, and errors at every fuel value.
- The lineage label invariant is `LInv` applied to the erasure of a lineage state with `p := d`; since `LInv` only inspects stack/frame values and not `St.pc`, the existing mask lemmas can be reused after the one-step bridge.

## Open boundary

The lineage-to-blast-radius corollary is attempted only if the state relation can connect a lineage run to the same ordinary run without assuming an unproved relationship between `d` and `p`. If that relationship is not derivable from the existing definitions, the receipt will say `NOT ESTABLISHED` rather than silently claiming it.

