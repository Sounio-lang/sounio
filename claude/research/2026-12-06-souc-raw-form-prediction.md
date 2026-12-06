# Prediction: refuse the implicit `souc <src.sio> <out>` form

Date: 2026-12-06  
Base: `origin/main` / `083b2ef3009e05f852cd8eaa48a084e534848362`

## Prediction made before the implementation

The default `bin/souc` wrapper will have zero remaining implicit raw-form
callers after this change.  User-facing compilation calls will use
`souc compile <src.sio> -o <out>`.  Bootstrap and fixed-point callers that
really need the historical ABI will remain raw only behind an explicit
`SOUNIO_SOUC_ENGINE=lean_single` selection or by naming
`bin/souc-lean-single-x86_64` (or another explicit raw compiler ELF) directly.

The full Sounio suite is predicted to match the Slurm 35516 receipt exactly:

| cases | pass | fail | skipped | expected failures | tolerated |
|---:|---:|---:|---:|---:|---:|
| 4,758 | 4,398 | 0 | 331 | 20 | 9 |

The expected count change is zero.  The new refusal gate is a shell-level
contract check and does not add a run-pass fixture to the full suite.  The
caller-count change is deliberate: implicit public-wrapper raw callers go
from the inventory below to zero; explicit bootstrap raw callers are not
counted as implicit callers and are expected to keep their existing role.

## Inventory

This inventory was made before editing the wrapper.  The lexical census found
71 candidate raw-form lines in 42 files in the requested repository areas
(`Makefile`, `scripts/`, `tests/`, `.github/workflows/`, `tools/`, `docs/`,
and `examples/`).  Some are historical receipts or prose rather than
executable callers; those are listed separately so that changing them would
not falsify prior evidence.

### Bootstrap callers: make the legacy choice explicit

These calls compile a compiler, a fixed-point stage, a source-level bootstrap,
or an explicitly selected legacy artifact.  They must use the direct
`bin/souc-lean-single-x86_64` ELF or prefix the wrapper invocation with
`SOUNIO_SOUC_ENGINE=lean_single`.

| location | raw caller / role |
|---|---|
| `Makefile:32` | `bin/souc-linux-x86_64` compiling `self-hosted/compiler/lean_single.sio` for the bootstrap seed |
| `.github/workflows/ci.yml:2069` | bootstrap BSS seed compilation through the old seed name |
| `scripts/ci/knowledge_context_phase2_ontology_gate.sh:22,25` | lean frontend and AST probe bootstrap artifacts |
| `scripts/ci/ontology_bundle_directive_native_scan_gate.sh:162` | native ontology frontend bootstrap |
| `scripts/ci/ontology_cache_frontend_composition_gate.sh:120` | source-level frontend bootstrap artifact |
| `scripts/ci/knowledge_provenance_boundary_gate.sh:110` | legacy compiler build inside the provenance lane |
| `scripts/ci/knowledge_runtime_guard_expansion_gate.sh:575` | current lean-single compiler artifact |
| `scripts/ci/unit_types_clinical_current_source_gate.sh:17` | current-source lean-single compiler artifact |
| `scripts/ci/unit_types_derived_gate.sh:42` | derived-unit bootstrap artifact |
| `scripts/ci/kretikos_kaxi_gate.sh:28` | Kaxi driver compiled by the explicit bootstrap compiler |
| `scripts/ci/dissertation_pbpk_suite_gate.sh:325` | sequence lean-single compiler override/default |
| `scripts/ci/lean_single_fixed_point_gate.sh:114` | fixed-point seed selected explicitly by the script |
| `scripts/ci/package_import_science_gate.sh` | explicit raw seed compiler path, including its compatibility fallback |
| `scripts/ci/souc_v2_gate.sh:75,98` | stage compiler ELF used by the bootstrap gate |
| `scripts/ci/track_a_nv2_parity_inventory.sh:118` | Track-A lean-single parity compiler |
| `scripts/ci/zd_deep_dive_gate.sh`, `scripts/ci/zd_orbit_equivalence_gate.sh` | legacy source/output compiler probes |
| `scripts/ci/cd_tower_seam_gate.sh`, `furey_*_gate.sh`, `gresnigt_*_gate.sh`, `sedenion_*_gate.sh` | optional raw compiler override used by algebra bootstrap gates |
| `scripts/dev/run_kaxi_differential.sh`, `run_kaxi_fuzz.sh`, `run_kaxi_ptx.sh` | developer tools defaulting to the raw bootstrap compiler |
| `scripts/ci/souc-native-wrapper.sh` | internal raw-ELF adapter; its raw ABI is intentional and must not silently select the public wrapper |
| `examples/erdos/make_graph_reflect_certificate.sh` | explicit self-hosted/raw certificate compiler |
| `examples/erdos/test_souc_sat_cube_units.sh` | explicit self-hosted/raw SAT compiler |
| `examples/erdos/verify_lrat_cake.sh` | explicit raw compiler selected by `SOUNIO_SOUC_BIN` |

Existing direct `bin/souc-lean-single-x86_64` calls in the workflow and CI
scripts already satisfy this classification and need no semantic migration.

### User or Madaros callers: migrate to the verb form

These are normal source-to-output calls and must become
`souc compile <src.sio> -o <out>`:

| location | reason |
|---|---|
| `scripts/ci/real_language_runner_gate.sh:72` | user-facing raw-form probe |
| `scripts/ci/madaros_metal_gate.sh:74` | Madaros artifact compilation |
| `scripts/ci/madaros_ptx_gate.sh:132` | Madaros PTX artifact compilation |
| `scripts/ci/ontology_typed_bridge_gate.sh` | public compiler helper fallback |
| `scripts/ci/dissertation_confidence_gate_gate.sh` | public compiler confidence artifacts |
| `tools/sounio-pkg/sounio-pkg:31` | package-manager command compilation |
| `examples/erdos/gen_lean_geometry.sh:18` | example user compilation |
| `examples/erdos/portfolio.sh:38` | example portfolio compilation |
| `examples/erdos/portfolio_slurm.sbatch:46` | example Slurm compilation |

The public wrapper's explicit `SOUNIO_SOUC_BIN=<elf>` escape hatch remains an
explicit override, not an implicit fallback; callers using it are not silently
reclassified as normal `bin/souc` users.

### Historical or documentation-only mentions

The following contain recorded commands, prose, or receipts rather than live
callers.  They are retained as historical evidence unless a current usage
snippet is being corrected; rewriting a measured command would alter the
record:

- `docs/audit/HLIR_REVERIFY_2026-08-16.md`
- `docs/audit/MUT_REFACTOR_EXECUTION_PLAN_2026-08-18.md`
- `docs/audit/g1_wip/`
- `docs/ppcr/SOUNIO_PPCR_MAP.md`
- historical receipts under `tests/reference/`
- current usage snippets in `tools/lsp/AI_DISCLOSURE.md`,
  `docs/compiler/CONFIDENCE_EFFECT_DESIGN.md`, and the Erdős example README
  files, which will be updated when they describe a user command

Comments embedded in `.sio` examples are treated the same way: current
instructions will use the verb form or an explicit legacy-engine prefix;
historical receipts will retain their original command.

## `gen2_receipt_inputs.txt`

`bin/souc` is **not** present in `scripts/ci/gen2_receipt_inputs.txt`.
The list contains the raw seed binaries (`bin/souc-linux-x86_64` and
`bin/souc-lean-single-x86_64`) and other build inputs, but not the wrapper.
Therefore this change is predicted not to require a gen2 receipt rerun or a
`qos=selfcompile` gen2 lane.

## Acceptance prediction

The new gate is predicted to observe all three outcomes:

1. default raw positional form exits 2 and prints the refusal diagnostic;
2. `SOUNIO_SOUC_ENGINE=lean_single bin/souc <src.sio> <out>` still produces a
   legacy output artifact; and
3. `bin/souc compile <src.sio> -o <out>` remains on the Madaros verb path.

Any deviation from the 35516 counts will be reported with the job id, node,
wall time, MaxRSS, and hashes, and classified as either an expected harness
or environment difference or a regression.  No deviation is predicted.
