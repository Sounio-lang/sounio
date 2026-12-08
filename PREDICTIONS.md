# E230 call-site obligation scaffold predictions

Predictions are frozen before implementation or compiler execution. The
validation jobs must fetch the pushed commit, verify `HEAD`, and write their
receipts under `/orangefs/training/claude/e230-scaffold/<jobid>/`.

- **P1 — clinical examples:** Madaros compiles and runs
  `examples/pbpk_simple.sio`, `examples/real_sounio_native_knowledge_demo.sio`,
  and `examples/vancomycin_auc_epistemic.sio`. Their stdout is byte-identical
  to the stage2 references in
  `/var/lib/cephfs-slurm/training/claude/examples-classify/36048/records/`:
  `000818/C_stage2` SHA-256
  `75f3a1f3ae3fac13a2f751e36b0346e26918e43811af5c9d14b3adbda2af00e4`,
  `000931/C_stage2` SHA-256
  `3441f06cbdba244e9aa0dfc845168d260e33498425ff1dc5836c55a1de300178`,
  and `001142/C_stage2` SHA-256
  `d951cf5509d11d729a39e4205bd8427f4df3fc84484af2960ccd0964ee3733e8`.

- **P2 — direct call-site refusal:** a new compile-fail fixture containing
  `concentration(dose, dose)` is refused with E230 at the call site, naming
  argument positions 1 and 2 and the callee `/` operator span.

- **P3 — transitive refusal:** for `f(a,b) = g(a,b)` and `g` dividing its two
  parameters, `f(x,x)` is refused at the `f` call site. The witness identifies
  the shared caller argument positions and preserves the original callee
  operator span.

- **P4 — existing E230 verdict stability:** every current E230 run-pass and
  compile-fail fixture keeps its verdict; accepted programs keep byte-identical
  stdout.

- **P5 — Gen2:** the canonical Gen2 fixed-point gate holds. This prediction is
  evaluated by the train job, not locally.

The local workspace is not a validation instrument for this task: no `.sio`
compiler invocation is permitted here.
