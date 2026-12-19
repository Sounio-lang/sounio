# GPU4 stage accounting

Keep job 43187's 1,872 paired batches and two 250-sample rollback
cohorts. Fix n=65536. Use B and D as unguarded references and compare
these four variants in the same job:

* GPU4 with separate four-warp sentinel and lookup.
* Precomputed with the identical S4 path supplied in VRAM before timing.
  This is an ablation, without live selection.
* Fused with four warps in one CTA, one block barrier and a leader
  applying the frozen lookup. Same probe positions and signed decisions.
* CUDA Graph replay of the original unfused GPU4 sequence, captured
  once per window length. Charge each replay, separate instantiation.

Use a single explicit stream, two warmups and nine uninstrumented
CUDA event timings per batch and arm with rotating order. On separate
replays record stage boundaries using GPU event timestamps (external
event nodes for the captured graph). Include resets, sample, lookup,
guarded direct execution, queue selection and gather. Report the fused
kernel as one stage. Measure B and D stage boundaries as well. Compare
the chosen fixed arm to isolate incremental execution cost. Report
instrumentation discrepancy rather than assigning it to a kernel.
The historical 47.15 us belongs to the parent run. Re-estimate the
residual here. Exclude snapshot restore, data preparation, graph build
and readback from replay timings. No intermediate host route decisions.
