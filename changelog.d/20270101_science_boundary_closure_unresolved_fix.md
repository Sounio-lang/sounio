### Fixed
- **Madaros AST closure preflight for qualified unresolved imports (`self-hosted/compiler/module_frontend.sio`):**
  - Updated `module_frontend_bare_import_file` to check multi-segment `use` paths side-effect-free on disk (preserving the named-import parent-module fallback when the parent `.sio` exists, without re-running `resolve_import_file_path` side effects).
  - Recorded the qualified import specifier in `ImportPathList.specs` so `ModuleClosure.unresolved_imports` reports e.g. `missing::module` while `unresolved_paths` records the attempted filesystem path.
  - Stopped emitting `edge` records for non-existent unresolved files so `SOUNIO_BOUNDARY_CLOSURE_V1` never references an undeclared node.
- **Science boundary closure V1 parser parity (`tools/science_boundary/closure.mjs`, `tools/science_boundary/attestor.py`):**
  - Accepted optional `failed_path\t<path>` control records (rejecting duplicates and empty values).
  - Accepted both 3-column legacy and 4-column `SIO-348` `unresolved\t<caller>\t<import>\t<attempted_path>` records.
- **Regression test (`tests/ui/module/use_nonexistent_qualified.sio`):**
  - Added compile-fail test verifying `use missing::module` is rejected in `--check` and reported as incomplete in `--science-boundary-closure`.
