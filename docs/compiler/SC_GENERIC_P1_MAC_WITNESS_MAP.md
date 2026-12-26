<!-- docs:meta
topic_id: repo.docs.compiler.sc-generic-p1-mac-witness-map
authority: repo_only
audience: contributors
last_validated: 2026-12-25
validated_by: muse (Mac, Darwin arm64)
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.compiler.sc-generic-p1-mac-witness-map
-->

# SC generic P1 — Mac witness map (L2/E10, ADR-033)

Mac role only: inventory and witness conferences. The generic SC grammar
itself (type abstraction, explicit type application, bounds as obligations)
has landed on `main` ([SC grammar](SC_GRAMMAR_AND_TYPING.md) §7,
`tests/sc_generic/`) and is **not** duplicated here. No Lean work is
started by this map. Authority: [ADR-033](../decisions/adr-033-sc-elaboration-and-specialization.md)
decisions 8–10, [SC grammar](SC_GRAMMAR_AND_TYPING.md), `formal/SCCore.lean`.

## 1. State OBSERVED on this Mac (2026-12-25, `e1830fdee0`)

| Item | State |
|---|---|
| `docs/compiler/SC_GRAMMAR_AND_TYPING.md` | §2/§4 base fragment unchanged (`τ ::= num \| Knowledge[A;K] \| (τ,τ)`). §7 “Generic extension” specifies elaborated SC (P1): rigid item parameters, explicit type application, Evidence for every bound with E315 on failure, the structural bound `Precise`, nominal dictionaries, and the wire grammar of the witness corpus. §5.2 describes the Lean checker. |
| `formal/SCCore.lean` (3,069 lines; base `Ty` line 130, `Expr` line 151) | Base fragment unchanged; `SCCore.Generic` added (rigid parameters, explicit bounds, simultaneous type/path substitution, dictionaries, contracts), with the `sc-core-check` executable in `formal/SCCoreCheck.lean` (`formal/lakefile.lean`). Not touched here. |
| Core Lint lanes (decision 9) | Lane P3, the independent OCaml twin, exists at `tools/sc_lint_ml/` (stdlib only, exact integers per ruling R2); the shared receipt corpus is `tests/sc_generic/`. Grammar §6 still marks three-implementation agreement **NOT ESTABLISHED**. |
| Duplicated inference (decision 1 target) | Present: `spec_infer_call_type_args` in `self-hosted/check/specializer.sio:2341` (5,461 lines) and the S3b copy in `self-hosted/check/check.sio` (50,795 lines); surface pre-pass in `self-hosted/compiler/main.sio`. |
| Mac compiler | `./bin/souc` materializes `bin/madaros-linux-x86_64` (Linux x86_64 ELF): `cannot execute binary file` on Darwin arm64. `check` falls back to a host syntax audit, `verdict=UNKNOWN`, explicitly non-authoritative (re-measured 2026-12-25). No `artifacts/self-hosted/madaros-arm64-macos` exists; `SOUNIO_SOUC_ENGINE=lean_single` also points at an x86_64 binary. |
| Mac SC lanes | `ocaml`/`dune` and `lean`/`lake` are installed. Lane P3 measured on this Mac 2026-12-25 in bytecode (see §2): 97/97 shared witnesses agree. The native `dune build` in `scripts/ci/sc_lint_ml.sh` fails at link on this host (`ld: library 'pthread' not found`, OCaml 5.5.2/clang-15; README tested OCaml 4.14.2). The Lean lane built and ran here on 2026-12-25 (`lake build sc-core-check`, toolchain v4.33.0, Mach-O arm64): also 97/97 (see §2). |

Consequence: on this Mac, **surface** witness conferences are preparation
and classification only — an authoritative `.sio` verdict needs Linux/t560,
or a locally built `madaros-arm64-macos` (`scripts/lib/resolve_madaros.sh`
already prefers that path on Darwin/arm64 when present). **SC** (`.scg`)
conferences can already run lane P3 natively here, in bytecode until the
native link is fixed.

## 2. Existing `.sio` corpus: `tests/generic_body_check/` (29 files)

Gate: `scripts/ci/generic_body_check_gate.sh` (`souc check` + `compile` +
run sentinel, `SOUNIO_CHECK_GENERIC_BODIES` 0/1/unset). Classification
below follows ADR-033 decision 8; expected verdicts are copied from the
gate, not re-measured on this Mac.

| ADR-033 slice | Files | Gate expectation |
|---|---|---|
| Base (pre-S3b) | `unused_broken.sio`, `mm_main.sio`/`mm_helper.sio`, `mm_valid_main.sio`/`mm_valid_helper.sio`, `onto_bridge.sio`, `sidecar_broken.sio` | `unused_broken`: E001 (gate 0 and 1, plus E008 at gate 1); `mm_main`: runs `GBC_MM_BROKEN_RAN` at gate 0, E001 at gate 1; `mm_valid_main`: `GBC_MM_VALID_RAN` at both; `onto_bridge`: `S2_ONTO_BRIDGE_OK`; `sidecar_broken`: E001 |
| 1. Free generic functions | `s3b_infer_main.sio`/`s3b_infer_mod.sio`, `s3b_nested_main.sio`/`s3b_nested_mod.sio`, `s3b_bound_valid.sio`, `s3b_bound_broken.sio`, `s3b_borrowed_bound.sio`, `s3b_qual_main.sio`/`s3b_qual_mid.sio`/`s3b_qual_helper.sio` | Valid: `W5_INFERRED_CALL_OK`, `W4_NESTED_GENERIC_FIELD_OK`, `GBC_BOUND_VALID_RAN`, `S3B_BORROWED_BOUND_OK`, `S3B_QUALIFIED_INFER_OK`, check-clean. Refused: `s3b_bound_broken` E315 |
| 2. Generic impls | `s3b_assoc_main.sio`/`s3b_assoc_helper.sio`, `s3b_pair_main.sio`/`s3b_pair_helper.sio`, `s3b_method_capture.sio`, `s3b_method_capture_broken.sio`, `s3b_method_own_param.sio` | Valid: `S3B_ASSOC_INFER_OK`, `S3B_PAIR_ORDER_OK`, `S3B_METHOD_CAPTURE_OK`, `S3B_METHOD_OWN_PARAM_OK`. Refused: `s3b_method_capture_broken` E008 |
| 3. Function types | `s3b_fnarg_main.sio`/`s3b_fnarg_helper.sio`, `s3b_fnarg_broken.sio` | Valid: `S3B_FNARG_INFER_OK`. Refused: `s3b_fnarg_broken` E009 |
| 4. Generic structs | `s3b_phantom.sio`, `instantiated_struct.sio` | Valid: `S3B_PHANTOM_OK`, `GBC_INSTANTIATED_STRUCT_RAN`, check-clean |

These are surface-Sounio witnesses for slices 1–4. They are **not** the
hand-written generic *SC* witnesses that decision 9.3 requires for
lint/twin agreement; those now exist separately:

| SC corpus | Files | Gate |
|---|---|---|
| `tests/sc_generic/` G0 (type abstraction/application/evidence) | 46 `.scg`/`.expect` pairs | `scripts/ci/sc_lint_ml.sh` (lane P3); Lean `sc-core-check` |
| `tests/sc_generic/` G1 (method summaries) | 51 `.scg`/`.expect` pairs | same; hand derivations in `tests/sc_generic/DERIVATIONS.md` |

Measured on this Mac 2026-12-25 (lane P3 compiled with `ocamlc` to
bytecode in a scratch directory; the gate script's native build fails at
link, §1): `zint selftest: 141009/141009 checks pass`, lane-private
selftest witnesses 8/8, shared corpus **97/97 witnesses agree** with their
`.expect`. The Lean lane was then built and measured on the same day:
`cd formal && lake build sc-core-check` (Lean v4.33.0 per
`formal/lean-toolchain`) produced a Mach-O arm64 binary, and running it
over the same corpus gives **97/97 against `.expect`** — so on this Mac,
Lean and lane P3 agree with each other and with `.expect` on every shared
witness. The third implementation (lane P4, Core Lint in Sounio) cannot
run here (`souc` is `UNKNOWN`, §1), so three-implementation agreement in
the sense of grammar §6 remains NOT ESTABLISHED; what is established here
is the two-lane Mac receipt (Lean = P3 = `.expect`, 97/97).

## 3. Mac conference protocol (ready to run, not yet a verdict)

For each new witness, fill one row *before* running anything; the Mac
records the prediction, then the runnable lanes record their results. A
construct outside the merged slices must answer `uncovered` → whole
program **Undecided-u** (decision 8), never “agree”.

| Column | Content |
|---|---|
| Witness id / file | Path, one construct per witness |
| Slice | 1–4 above, or “grammar-only” for decision 9.1 constructs |
| Predicted verdict | Accept, or refuse with code (E315 bound refusals must coincide between elaborator and lint) |
| Predicted source sets | A/K sets per node, including bound-method holes and their epistemic contract (decision 10) |
| Agreement layer | (a) verdict/diagnostics, (b) monomorphized instances, (c) byte-identical IR — the switch criterion |
| Mac result | Surface `.sio`: `UNKNOWN (non-authoritative)` until a native Madaros exists. SC `.scg`: lane-P3 verdict measured here (bytecode; 97/97 on the current corpus) |
| Twin result | Lean `sc-core-check` verdict; built and measured on this Mac 2026-12-25 (97/97 on the current corpus, §2) |

Suggested first conference batch, derived from the remaining corpus gaps:
the surface negatives proposed in
[SC_GENERIC_P1_NEGATIVES_PROPOSAL.md](SC_GENERIC_P1_NEGATIVES_PROPOSAL.md)
(N1–N4: capture, borrowed, qualified, phantom — shapes the wire grammar
cannot express or does not yet trap), checking elaborator-vs-lint E315
coincidence per witness.

## 4. Handoff

Next steps: (1) fix or pin the OCaml toolchain so
`scripts/ci/sc_lint_ml.sh` builds natively on Darwin arm64 (bytecode
already measures 97/97, §2); (2) create the N1–N4 surface fixtures (E13)
and run their authoritative gate on Linux/t560 (or after
`make build-madaros` produces `artifacts/self-hosted/madaros-arm64-macos`),
feeding each elaborated SC to the lanes already runnable here. Do not
treat any Mac `./bin/souc check` output from the Linux prebuilt as a
verdict.
