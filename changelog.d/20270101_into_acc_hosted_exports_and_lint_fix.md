### Fixed
- **Hosted-ELF dependency export isolation (`self-hosted/ir/lower.sio`):**
  - Stopped `lowerer_preseed_dep_items_into_acc_mut` and `lower_dep_program_items_into_acc_with_externs` from leaking imported dependency modules' `pub fn` symbols into `IrModule.export_names` (matching `place_remap`), so `--emit-obj` and `--emit-so` only wrap and export the entry module's own C-ABI symbols.
  - Added multi-module `--emit-obj`/`--emit-so` regression test in `scripts/ci/madaros_d05_ffi_isolation_gate.sh` (`D05_DEP_EXPORT_ISOLATION_PASS`).
- **Dual-engine UI test parity (`tests/ui/module/use_nonexistent_qualified.sio`):**
  - Split error assertions into `//@ error-pattern-madaros: missing::module` and `//@ error-pattern-lean_single: unreadable import: missing.sio` so both compiler engines pass the test suite cleanly.
- **Linter fixed-size array semicolon handling (`scripts/dev/sounio-lint.py`):**
  - Updated `[no_semicolons]` and `--fix` to permit Sounio's `;` separator inside `[T; N]` and `[expr; N]`, escaped strings, character literals, and trailing `//` comments while still flagging statement and extra semicolons (eliminating 109 false positives in `module_frontend.sio`).
  - Added unit tests in `scripts/dev/test_sounio_lint.py` (`SOUNIO_LINT_TEST_OK`).
