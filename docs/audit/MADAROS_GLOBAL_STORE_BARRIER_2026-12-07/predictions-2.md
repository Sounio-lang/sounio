<!-- docs:meta
topic_id: repo.docs.audit.madaros-global-store-barrier-2026-12-07.predictions-2
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.audit.madaros-global-store-barrier-2026-12-07.predictions-2
-->

# Frozen predictions 2: new-main classification

Registered before merging `origin/main` and before any source or test change in
this follow-up, 2026-12-07 BRT.

## Rebased-head predictions

Registered after rebasing onto current `origin/main` and before the follow-up
witness/C2/Gen2 jobs, 2026-12-07 BRT. These are the predictions for the
receipted head, not observations from the jobs.

1. The positive scalar-global witness and its two controls behave as in
   `receipt-35845.md` on the rebased head: the patched positive witness passes,
   the negated scalar control passes, and the real-reference global-handle
   control passes with its payload readable.
2. `tests/run-pass/slh_dsa_sha2_128s_c2.sio` passes with the positive
   `SLH_COMPRESS_COUNT` counter, with no `madaros: handles full` output.
3. The canonical Gen2 job reaches the fixed point (`gen2 == gen3`), returns
   rc 0, and its gate-step `MaxRSS` is at most `1.15 * 42456384 KiB`, the
   Slurm 35964 reference (approximately 48.8 GiB).

Falsifiers are any witness/control mismatch, C2 failure or `handles full`
output, a nonzero Gen2 gate, unequal Gen2/Gen3 executables, or gate-step
`MaxRSS` above the stated bound.

## Model

The previous Slurm 35845 Gen2 result (`ir_into_acc_failed` in
`Checker_check_call_expr`, `lower.sio:1876`) was obtained on a base that lacked
`d24bb01ca`. Main now contains that checker observe-path fix. My prediction is
that the same Gen2 failure disappears on the new base; this is a prediction,
not an established causal attribution. If it persists with the same first
function and lowering location, the prior failure was not explained by the
known A-35578 fix.

The store-barrier model is unchanged: before this branch's fix, an
`IrStoreGlobal` barrier classifies only the stored word's value, so a positive
`i64` in the live handle-id interval is a false handle. The branch's fix marks
known non-reference scalar globals in lowering and omits the barrier at codegen;
reference/unknown globals retain it. The scalar path adds no runtime compare.

## Predictions

1. On the new base, the source-built unpatched compiler will reproduce the
   positive-counter witness failure at `N=4,194,304`: exit 182 with
   `madaros: handles full`.
2. On the new base, the source-built unpatched compiler will pass the negated
   scalar control and the real global-handle control; both will remain passing
   with the branch fix.
3. The restored positive `SLH_COMPRESS_COUNT` C2 run-pass test will fail on the
   source-built unpatched compiler if its loop reaches the false-handle range,
   and will pass with the branch fix while preserving the positive getter/API
   values.
4. The patched source-built compiler will pass the positive, negated, real
   handle, and restored-positive C2 witness gate, plus the existing region and
   loop gates.
5. If a classification Gen2 is run on the new base, it will pass the previous
   `Checker_check_call_expr`/`lower.sio:1876` wall and reach at least the next
   rung; this is classification evidence only, not a merge receipt.

## Falsifiers and verdict policy

Any contrary witness result, a changed public counter value, or persistence of
the exact prior Gen2 lowering failure falsifies the corresponding prediction.
The next train remains the sole merge authority for gen2-input changes.
