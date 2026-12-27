<!-- docs:meta
topic_id: repo.docs.audit.madaros-global-store-barrier-2026-12-07.predictions
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.audit.madaros-global-store-barrier-2026-12-07.predictions
-->

# Madaros global-store barrier false-handle predictions

Prediction registered before the compiler patch, 2026-12-07.

## Model

`IrStoreGlobal` currently reaches `nc_rgn_emit_store_barrier` without a
declared-type annotation. The inline filter and `rgn_emit_classify` inspect
only the stored machine word: zero is ignored, `1..handle_count` is treated as
a managed handle id, and a word in `[heap_base, heap_cursor)` is treated as a
raw heap object base. A positive `i64` counter therefore becomes a false
reference when its value enters the live handle-id range. The barrier then
marks the open region escaped; repeated temporary allocations are no longer
reclaimed and the handle table reaches exit 182.

The available type-directed source is `LowerGlobalTypeTable`, populated from
the declared global type. The planned fix is to stamp scalar non-reference
`IrStoreGlobal` instructions in lowering and omit the global-store barrier for
those instructions in codegen. Reference/aggregate global stores retain the
existing barrier. No magnitude or sign test is permitted.

## Predictions

| Case | Input | Current source-built Madaros | Patched Madaros |
|---|---|---:|---:|
| positive scalar | `i64` global counter, `N=4,194,304`, one managed `TripleF64` temporary per loop iteration | exit 182 (`handles full`) before the final marker | exit 0 and `MADAROS_GLOBAL_I64_POSITIVE PASS` |
| negated scalar control | same loop and allocation pressure, global stores `-(i+1)` | exit 0 and `MADAROS_GLOBAL_I64_NEGATED PASS` | exit 0 and `MADAROS_GLOBAL_I64_NEGATED PASS` |
| real-reference control | one `Option<Box<Cell>>` handle stored in a global, then `N=4,194,304` reclaimable scratch iterations | exit 0, global payload remains readable | exit 0, global payload remains readable; persistent bound is one stored `Cell` plus the active scratch object |

The positive failure is predicted at the handle-table wall, not at a language
overflow. The negative control is expected to stay outside the unsigned
handle-id and heap-address tests. The reference control must continue to call
the barrier; skipping it would permit the stored object to be reclaimed and
would make the final payload read fail.

## Barrier cost prediction

For scalar global stores the patched code emits no barrier call and therefore
adds no runtime compare. Reference/aggregate global stores keep the existing
barrier path and cost. The type decision is compile-time in lowering/codegen,
not a value-magnitude heuristic.

## Fixed-point prediction

After the self-hosted change, the Slurm fixed-point gate is predicted to reach
`fixpoint`: gen1 builds, gen2 and gen3 exit 0, and their executable payload
SHA-256 values are identical. Falsifiers are any witness verdict different
from the table, a source-built check/build error, gen2/gen3 byte inequality, or
non-zero fixed-point gate status.
