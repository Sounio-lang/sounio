# L5 source-merge test prediction

Before the fix, on `origin/main`:

- `epistemic_source_merge_signed_zero.sio`: FAIL. A shared source whose stored unit is negative loses the first contribution; the zero-unit case is expected to expose no additional loss.
- `epistemic_fusion_input_validation.sio`: FAIL. Fusion accepts a negative source uncertainty (and is expected to refuse non-finite input once validation is added).
- `epistemic_source_zero_independent.sio`: FAIL. Source id `0` is treated as shared by source merging and joint fusion, so the independent variance/identity assertions fail.

After the fix, all three tests are expected to exit `0` and print their `PASS` marker. The signed merge preserves the algebraic amplitude, fusion returns status `4` for invalid operands, and id `0` contributes only independent residual variance with no tracked shared source.
