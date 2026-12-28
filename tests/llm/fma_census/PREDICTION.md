# Qwen3-8B, prompt 0, eight emitted tokens

Initial prediction pinned before the first small timing. The GEMV split below is a
correction frozen after that attempt and before the rerun. No 8B run was used. The 19 prompt tokens use SIMT chunks of 8, 8,
and 3. The final prefill position supplies the first output token, so seven
single-token forwards consume positions 19 through 25. Outputs are the first
eight tokens and both top logit words from prompt 0 of run 36690.

Counts below are dynamic PTX thread instructions. Local numbers are zero-based
and interleave FMA and mul in source order. The eleven sites in the shared
exponential function have one set of cells across both callers.

| Kernel or function | Local sites | Instructions per site |
|---|---|---:|
| sounio_exp_f32 | 0–8 FMA, 9–10 mul | E |
| cuda_embed_lookup | 0 mul, Granite scale | 0 |
| cuda_vec_add_f32 | 0–1 mul, Granite scales | 0 |
| cuda_swiglu_f32 | 0 mul | 11,501,568 |
| cuda_rmsnorm | 0 FMA, 1–2 mul | 5,636,096 |
| cuda_add_accum_rmsnorm | 0 mul, 2 FMA, 3 mul | 0 |
| cuda_add_accum_rmsnorm | 1 FMA, 4–5 mul | 2,064,384 |
| cuda_qk_norm_rope_kv_scatter | 0 FMA | 4,792,320 |
| cuda_qk_norm_rope_kv_scatter | 1–8 mul | 2,396,160 |
| cuda_paged_gqa_warp | 0 dot FMA, 1 score mul | 51,757,056 |
| cuda_paged_gqa_warp | 2 update FMA, previous max | 47,923,200 − 4B |
| cuda_paged_gqa_warp | 3 denominator FMA, new max | B |
| cuda_paged_gqa_warp | 4 update FMA, new max | 4B |
| cuda_paged_gqa_warp | 5 output mul | O |
| cuda_gemv_bf16 | 0–3 vector BF16 FMA | 13,399,752,704 |
| cuda_gemv_bf16 | 4–7 scalar BF16 FMA | 0 |
| cuda_gemv_bf16 | 8–13 FMA (tails and FP32) | 0 |
| cuda_gemm_bf16_simt | 0–11 FMA (tokens 0–2) | 5,209,325,568 |
| cuda_gemm_bf16_simt | 12–31 FMA (tokens 3–7) | 3,472,883,712 |
| cuda_gemm_bf16_simt | 32–79 FMA (tails and FP32) | 0 |
| All Q4 and conformal kernels | all sites | 0 |

The exact aggregate counts are **185,680,764,928 + B + 9E FMAs** and
**97,828,864 + O + 2E muls**. The two old first counters equal those aggregates.
The second mul slot counts executed muls whose saved-operand absolute f64
product is below N. It remains data-dependent and is bounded by total muls.

## Derivation

- The seven dense projections in each of 36 layers have a combined
  6,945,767,424 weight elements per position. The LM head has 622,329,856
  elements. GEMV covers seven single-token positions plus all eight LM-head
  evaluations, for 53,599,010,816 FMAs. GEMM covers the 19 prompt positions,
  for 131,969,581,056 FMAs. The GEMV vector guard tests the BF16 row and
  activation base addresses, so every lane executes the four vector sites
  when both bases are aligned. Every input dimension is divisible by 128.
  Qwen3 workspace offsets are aligned by construction. The weight rows
  require 8-byte alignment of each BF16 matrix in the mapped shard.
  In GEMM each active token has four bulk sites and appears in either two
  or three chunks. The final prefill LM head is a GEMV on the last position.
- RMSNorm covers two norms per layer per prefill token, the last prefill
  norm, and one initial norm per single-token forward. The fused add-norm
  handles two per layer per single-token forward. Each applies one square
  FMA and two output muls per hidden element. QK norm has 40 heads per
  layer-position with 128 dimensions per head. Each pair has four norm
  muls and four RoPE muls. The conformal and Granite flags are clear.
- GQA has 36 × 32 warps at each position. Causal lengths are 1 through 26.
  Each key executes one dot FMA and one score mul per dimension. Each
  key after the first executes one attention update per dimension and
  one exponential per thread. B counts the post-first **thread-key**
  events whose score strictly exceeds the current max. There are
  11,980,800 post-first thread-key events in total, so
  `0 <= B <= 11,980,800`. Each thread-key event executes four update
  FMAs, and the new-max branch also executes one denominator FMA.
- O counts final output muls. A thread contributes four if its final
  denominator passes `setp.gt.ftz.f32 denom, 0`, otherwise zero. The
  denominator starts at one. With comparable scores and non-NaN
  exponential arguments it remains at least one. A NaN exponential
  argument propagates through either update and suppresses that thread's
  final four output muls. Thus if A counts threads with any such argument,
  `O = 3,833,856 - 4A`. For finite attention scores, O is 3,833,856.
- E counts the calls reaching the body of the shared exponential after
  its NaN and lower/upper cutoff branches. There are exactly 11,501,568
  SwiGLU calls and 11,980,800 GQA calls, so `0 <= E <= 23,482,368`.
  Both GQA branches call it once per post-first thread-key. Each active
  call executes all nine FMA and both mul sites exactly once. The fused
  scalar expression gives E independently of B once the actual arguments
  are known. GQA NaN calls are excluded from E and contribute to A as
  above. The exact values of B and E require data, even with finite inputs.

The companion C++23 program computes the shape-fixed coefficients and bounds
from the dimensions and launch schedule. The runtime comparison checks the
fixed cells, all listed relations, and the two aggregate sums.

## Outcome

The census in Slurm job 59717 measured 12,939,264 attention-score
multiplications at site 34 (`cuda_paged_gqa_warp`, local site 1), against
51,757,056 predicted. The instruction executes once per thread and key
after the dot loop. All other 205 sites matched their predictions.

The observed totals were 185,892,568,897 FMAs and 109,809,394 muls,
with B = 463,872, E = 23,482,233, and O = 3,833,856. The corrected
multiplication total is 59,011,072 + O + 2E.
