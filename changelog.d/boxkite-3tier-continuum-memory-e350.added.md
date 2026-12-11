Added Box-Kite 3-Timescale Continuum Memory SSM (`E350`) with surgical Tier-2-only
checkpoint-free OOD rollback and quad-architecture parity across `x86-64`, `ARM64`
Grace, NVIDIA Ada `L4` (`sm_89`), and NVIDIA Blackwell `GB10` (`sm_121`):

- Partitioned the `16 x i64` sedenion state in `stdlib/algebra/sedenion_adaptation.sio`
  (`sedenion_boxkite_cms_step_i64`, `sedenion_boxkite_cms_inverse_tier2_i64`,
  `sedenion_boxkite_cms_step_tier2_only_i64`) into Tier 0 (`12D` protected core
  `(e_3 + e_10) * h`), Tier 1 (`(1, 3, 1, 1)` medium session fiber with elliptic
  `SL(2, Z)` lift), and Tier 2 (`(0, 2, 1, 2)` fast TTT fiber receiving upper-triangular
  Box-Kite associator cross-shear `sigma_{1->2}(h_t) >> 3`).
- Implemented `stdlib/ssm/boxkite_cms_ssm.sio` (`BoxKiteCmsState`, `W=256` scalar
  ring buffer `(drive, eta1, eta2)`, `boxkite_cms_rollback_tier2_only_i64` preserving
  100% of concurrent Tier-1 session updates while restoring Tier 2 bit-for-bit to
  `eta2_OOD = 0`).
- Added compile-time diagnostic `E350` in `self-hosted/check/check.sio` and
  `docs/llm-guide/error-catalog.md`, plus positive (`tests/run-pass/boxkite_cms_3tier_rollback.sio`)
  and refusal (`tests/compile-fail/sedenion_boxkite_cms_*.sio`) gates.
- Fixed `lower_sedenion_certified_call_ref` in `self-hosted/ir/lower.sio` to allocate
  fresh `ExprList`/`ExprIntLit` cells via `natr_prepend_int_lit` so `gen2` does not
  alias a single mutable `literal` cell (`sedenion_` `69/69` non-GPU tests pass on `gen2`).
- Added `scripts/benchmarks/pireus_lift_l4/emit_boxkite_ptx.py` (`cms_fwd`,
  `cms_rollback_tier2`) and `examples/aarch64_blackwell/boxkite_cms_quadarch_gb10.sio`.
