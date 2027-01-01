### Added
- **Boundary-attested shared library and object builds (`bin/madaros`, `bin/souc`):**
  - Added `build --shared` (`--emit-so`) and `build --obj` (`--emit-obj`) support with atomic strict-mode science-boundary preflight and receipt finalization.
  - Closed raw `--emit-so` and `--emit-obj` pass-through bypasses under `--science-boundary strict` (`error[E-SRB-000]`).
  - Refused `--shared` and `--obj` under forced `SOUNIO_SOUC_ENGINE=lean_single` (`error[E-SRB-BACKEND-001]`).
  - Extended `scripts/ci/science_boundary_gate.py` (`tests=188`) with strict bypass refusal, `lean_single --shared` refusal, ring-inversion stale-`.so` deletion, and live `ctypes.CDLL` execution of a boundary-attested `.so`.
- **Multi-module clinical C-ABI guardrail (`demos/faers_cyp_ddi_verdict/`):**
  - Added `tacrolimus_ddi_cabi_guard.sio` exporting 5 scalar SysV C-ABI functions backed by `darwin_pbpk::core::pbpk28_params` (zero leaked dependency globals, zero `TEXTREL`).
  - Added concurrent C `pthread` host (`tests/oracles/tacrolimus_ddi_cabi_host.c`, 4 threads × 128 evals = 512) and receipt-verifying Python `ctypes` loader (`verify_cabi_guard_ctypes.py`), wired as section `[6/6]` of `scripts/ci/year2_wave2_ddi_chbmit_compiler_gate.sh`.
