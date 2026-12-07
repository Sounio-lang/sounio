# Frozen predictions 2: new-main classification

Registered before merging `origin/main` and before any source or test change in
this follow-up, 2026-12-07 BRT.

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
