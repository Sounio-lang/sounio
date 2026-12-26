<!-- docs:meta
topic_id: repo.docs.compiler.sc-generic-p1-mac-witness-map
authority: repo_only
audience: contributors
last_validated: 2026-12-26
validated_by: muse (Mac native SC lanes + Lima souc-linux x86_64 surface gates)
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.compiler.sc-generic-p1-mac-witness-map
-->

# SC generic P1 — Mac witness map (L2/E10, ADR-033)

Mac role only: inventory and witness conferences. The generic SC grammar
itself (type abstraction, explicit type application, bounds as obligations)
has landed on `main` ([SC grammar](SC_GRAMMAR_AND_TYPING.md) §7,
`tests/sc_generic/`) and is **not** duplicated here. No Lean work is
started by this map. Authority: [ADR-033](../decisions/adr-033-sc-elaboration-and-specialization.md)
decisions 8–10, [SC grammar](SC_GRAMMAR_AND_TYPING.md), `formal/SCCore.lean`.

## 1. State OBSERVED on this Mac (2026-12-25, `e1830fdee0`; §1.1 Lima addendum 2026-12-26)

| Item | State |
|---|---|
| `docs/compiler/SC_GRAMMAR_AND_TYPING.md` | §2/§4 base fragment unchanged (`τ ::= num \| Knowledge[A;K] \| (τ,τ)`). §7 “Generic extension” specifies elaborated SC (P1): rigid item parameters, explicit type application, Evidence for every bound with E315 on failure, the structural bound `Precise`, nominal dictionaries, and the wire grammar of the witness corpus. §5.2 describes the Lean checker. |
| `formal/SCCore.lean` (3,069 lines; base `Ty` line 130, `Expr` line 151) | Base fragment unchanged; `SCCore.Generic` added (rigid parameters, explicit bounds, simultaneous type/path substitution, dictionaries, contracts), with the `sc-core-check` executable in `formal/SCCoreCheck.lean` (`formal/lakefile.lean`). Not touched here. |
| Core Lint lanes (decision 9) | Lane P3, the independent OCaml twin, exists at `tools/sc_lint_ml/` (stdlib only, exact integers per ruling R2); the shared receipt corpus is `tests/sc_generic/`. Grammar §6 still marks three-implementation agreement **NOT ESTABLISHED**. |
| Duplicated inference (decision 1 target) | Present: `spec_infer_call_type_args` in `self-hosted/check/specializer.sio:2341` (5,461 lines) and the S3b copy in `self-hosted/check/check.sio` (50,795 lines on current HEAD; `checker_check_instantiation_bounds_inplace` at `check.sio:9191`); surface pre-pass in `self-hosted/compiler/main.sio`. |
| Mac compiler (native Darwin arm64) | `./bin/souc` on Darwin arm64 materializes `bin/madaros-linux-x86_64` (Linux x86_64 ELF): `cannot execute binary file` on Darwin arm64. `check` falls back to a host syntax audit, `verdict=UNKNOWN`, explicitly non-authoritative (re-measured 2026-12-25; prebuilt `.gz` was refreshed 2026-12-25 in `6cd3701318` and is still Linux x86_64 ELF). No `artifacts/self-hosted/madaros-arm64-macos` exists; `SOUNIO_SOUC_ENGINE=lean_single` also points at an x86_64 binary. The committed `artifacts/self-hosted/souc-self-hosted-arm64-macos` is a Mach-O arm64 binary but was killed with SIGKILL (rc=137) when run here — it is not a Madaros. |
| Mac SC lanes | `ocaml`/`dune` and `lean`/`lake` are installed. Lane P3 measured on this Mac 2026-12-25 in bytecode (see §2): 97/97 shared witnesses agree. The native `dune build` in `scripts/ci/sc_lint_ml.sh` fails at link on this host (`ld: library 'pthread' not found`, OCaml 5.5.2/clang-15; README tested OCaml 4.14.2). The Lean lane built and ran here on 2026-12-25 (`lake build sc-core-check`, toolchain v4.33.0, Mach-O arm64): also 97/97 (see §2). |

Consequence: **natively on Darwin arm64**, `.sio` witness conferences are
preparation and classification only (`./bin/souc check` = `UNKNOWN`).
However, **surface Linux x86_64 `.sio` verdicts for today's checker+specializer
can be obtained on this Mac through its local Lima VM `souc-linux`** — see
§1.1 (measured 2026-12-26, with prebuilt-vs-source-commit provenance stated).
**SC** (`.scg`) conferences run natively here in lane P3 (bytecode) and Lean
`sc-core-check`. Neither of these replaces lane P4 (Core Lint in Sounio).

## 1.1 Linux x86_64 `.sio` verdicts on this Mac via Lima `souc-linux` (2026-12-26)

This Mac already has a Lima instance named **`souc-linux`** (Alpine 3.23
`x86_64`, `vmType: qemu`, 8 CPUs, 7.8 GiB RAM, `~` mounted **read-only** inside
the guest; host also has `docker`/`colima`/`limactl`). It was found `Stopped`
and was used across the 2026-12-26 session. Because Madaros ELF binaries are
statically linked, they run directly on Alpine/musl (no glibc needed).

Session provenance note: runs started on branch `muse/l2-sc-generic-p1-mac`
at `fa4c01b85e`. During the session (09:37 local) the branch was fast-forwarded
to `origin/main` (`e1830fdee0`, prebuilt `.gz` refreshed 2026-12-25 in
`6cd3701318`), followed by two doc-only commits (`e7af021d1f`, `65c413b923`).
`self-hosted/`, `stdlib/`, `tests/generic_body_check/` and
`scripts/ci/generic_body_check_gate.sh` are **identical** at `e1830fdee0` and
`65c413b923` (`git diff e1830fdee0 65c413b923 -- ...` empty). Each row below
names the exact source/binary measured:

| Official `scripts/ci/generic_body_check_gate.sh` run | Madaros ELF used | Result | Wall time |
|---|---|---|---|
| 1 | Dec-07 prebuilt (`c2990e5922` refresh, 141,788,473-byte ELF that was materialized in `bin/` before the fast-forward) — run before the 09:37 fast-forward, from mounted repo | `GENERIC_BODY_CHECK_GATE_OK` | 345 s |
| 2 | Source-built Madaros from `self-hosted/` at `fa4c01b85e` (`madaros-baseline.elf`, built via `scripts/ci/build_modular_madaros.sh` in guest writable dir), `MADAROS_RAW_BIN` override, from mounted repo | `GENERIC_BODY_CHECK_GATE_OK` | 406 s |
| 3 | Same `fa4c01b85e` build plus a 1-line prototype N4 bound-check patch in `check.sio` (guest scratch copy only, not committed — see negatives proposal §N4), from mounted repo | `GENERIC_BODY_CHECK_GATE_OK` | 355.7 s |
| 4 | Current Dec-25 prebuilt from `bin/madaros-linux-x86_64.gz` at `e1830fdee0` (ELF sha256 `d8654a205d14dc126c63fe751507e2633e0d1421e5fba48e0482a42e5a9be897`, matching `.sha256` and `artifacts/self-hosted/madaros.gate-receipt` on host), decompressed to guest `/tmp`; gate run from a tar-verified **guest-local** copy of `scripts/`, `tests/generic_body_check/`, `stdlib/`, `bin/` | `GENERIC_BODY_CHECK_GATE_OK` | 466 s (concurrent with a heavy compile) |
| 5 | Source-built Madaros from verified current `self-hosted/` at `e1830fdee0`/`65c413b923` (`check.sio` 50,795 lines, sha256 `262a3170…37606` — sources streamed via `tar` over SSH, sha-checked before build), baseline unpatched (`madarosCur-base.elf`, ELF size 105,199,529 bytes; gate from guest-local verified copy) | `GENERIC_BODY_CHECK_GATE_OK` | 95 s (two gates run concurrently) |
| 6 | Same verified current source plus the candidate N4 patch in `check.sio` `None` branch (`madarosCur-fix.elf`, ELF size 105,200,229 bytes; gate from guest-local verified copy) | `GENERIC_BODY_CHECK_GATE_OK` | 95 s (two gates run concurrently) |

Provenance of rows 5–6 (and a bootstrap finding under Lima qemu): for `fa4c01b85e`
(rows 2–3), `build_modular_madaros.sh` derived its seed from committed
`bin/souc-linux-x86_64` on the then-current `lean_single.sio` (2,765,052 merged
bytes, ~90 s seed build) and compiled `main.sio` in ~10 min CPU. For current
source, committed `bin/souc-linux-x86_64` **segfaulted** (`rc=139`, `dmesg`:
`segfault at 1a6be34a2f0 ip 0000000000409778 ... error 6`, right after
`tokens: 484379` on 3,136,551 merged source bytes, also with `ulimit -s
unlimited` and `ulimit -v unlimited`) — the committed bootstrap ELF appears to
hit a hard limit/pointer overflow on the current 3.14 MB `lean_single.sio`
under qemu. Workaround used and verified: compile current `lean_single.sio`
with the current prebuilt Madaros (`/tmp/current-prebuilt/madaros.elf build
self-hosted/compiler/lean_single.sio --target native -o seed-from-madaros.elf`,
~11 min wall, 9.9 MB ELF; sanity-tested by compiling and running a hello-world
ELF via the `<seed> <src> <out>` CLI). Use that fresh seed to compile
`main.sio` for baseline and patched trees (parallel compiles succeeded `rc=0`,
E200-free build logs, 15,099 fns each; parallel pair finished in ~61 min wall
under qemu — this Madaros-built seed is slower than the bootstrap-built seed
above). Both produced ELFs ran the matrix and full official gates above with
zero rows failing.

Reproduce the prebuilt gate inside `souc-linux` (no build needed):

```bash
limactl start souc-linux
limactl shell souc-linux -- bash -c '
  REPO="/Users/demetriosagourakis/.paradev/worktrees/Sounio/muse/l2-sc-generic-p1-mac"
  cd "$REPO"
  export SOUNIO_STDLIB_PATH="$REPO/stdlib"
  export SOUC="$REPO/bin/souc"
  bash scripts/ci/generic_body_check_gate.sh
'
limactl stop souc-linux   # when finished, to return the VM to Stopped
```

Operational findings that matter for repeating this on the Mac:

- **Read-only mount + wrapper stderr:** the gate writes only to `mktemp -d`
  in guest `/tmp`, so it can run directly in the mounted repo. Two non-fatal
  stderr messages appear per `bin/madaros` call when the materialized ELF
  needs attention or `MADAROS_RAW_BIN` is set: a
  `materialize_madaros_prebuilt.sh` `Read-only file system` warning on
  `bin/.madaros-linux-x86_64.verified.tmp.*` and `node: command not found`
  (guest lacks `node`, used only for optional science-boundary receipts).
  Neither failed any row; `GENERIC_BODY_CHECK_GATE_OK` was still produced.
- **Lima mount page-cache staleness after a host `git` fast-forward (measured
  trap):** after the host fast-forward at 09:37, reads *inside* the running
  guest of changed files still returned pre-fast-forward content — guest saw
  `check.sio` with 42,757 lines (old) while host had 50,795, and an old
  `.sha256` text that appeared to disagree with the new `.gz`. Host files
  themselves were consistent (`sha256` of `.gz` content == `.sha256` file ==
  `madaros.gate-receipt` == `d8654a20…`, and `materialize_madaros_prebuilt.sh`
  returned 0 on the host). For any source build after a pull/fast-forward,
  **do not `cp` from the guest mount** — either restart the Lima VM, or stream
  sources from the host over SSH stdin (`tar -cf - self-hosted stdlib scripts
  bin/souc-linux-x86_64 | limactl shell souc-linux -- tar -xf - -C <guest_dir>`)
  and verify `sha256sum` of `check.sio` and `lean_single.sio` against the host
  before compiling.
- **Building Madaros from source in the guest:** guest root filesystem had
  only ~1.9 GB free (`/` 19 GB, ~90% used by pre-existing guest data). A lean
  source copy (`self-hosted`, `stdlib`, `scripts`, `bin/souc-linux-x86_64`)
  plus a 3.4 MB seed ELF and two ~100–140 MB output ELFs fits comfortably.
  Deriving the seed from `lean_single.sio` takes ~90 s CPU; compiling
  `main.sio` with that seed takes ~10 min CPU under qemu (RSS ~1 GB), and two
  `main.sio` compiles run concurrently on separate cores with no loss (8
  vCPUs, 6.3 GB RAM free) when invoking `<seed.elf> <main.sio> <out.elf>`
  directly with `SOUNIO_STDLIB_PATH` set and cwd at `<src>` (check log has no
  E200/undefined-identifier lines and `rc=0`). Run the gate against a built
  ELF from the read-only repo checkout with `MADAROS_RAW_BIN=<elf>` alongside
  `SOUC=<repo>/bin/souc` and `SOUNIO_STDLIB_PATH`.

Scope limit: rows 1–6 measure today's checker+specializer lanes on `.sio`
files (and their specialization lanes) — not lane P4, which still cannot
run here. SC `.scg` witnesses are measured by lane P3 and Lean §2.

## 2. Existing `.sio` corpus: `tests/generic_body_check/` (29 files)

Gate: `scripts/ci/generic_body_check_gate.sh` (`souc check` + `compile` +
run sentinel, `SOUNIO_CHECK_GENERIC_BODIES` 0/1/unset). Classification
below follows ADR-033 decision 8; expectations were verified by running the
full gate in Lima on 2026-12-26 (§1.1) as well as copied from the gate script.

| ADR-033 slice | Files | Gate expectation (verified in Lima 2026-12-26) |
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
run natively on Darwin arm64 (`souc` is `UNKNOWN`, §1); via Lima it would
still be measuring a Linux `.sio` build of P4, not tested in §1.1 — so
three-implementation agreement in the sense of grammar §6 remains NOT
ESTABLISHED. What is established on this Mac natively is the two-lane SC
receipt (Lean = P3 = `.expect`, 97/97).

## 3. Mac conference protocol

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
| Mac result | Surface `.sio`: native Darwin `./bin/souc check` = `UNKNOWN` (non-authoritative); via Lima `souc-linux` (§1.1) = real Linux x86_64 verdict for today's checker+specializer (state prebuilt date or source commit of the ELF). SC `.scg`: lane-P3 verdict measured here natively (bytecode; 97/97 on the current corpus) |
| Twin result | Lean `sc-core-check` verdict; built and measured natively on this Mac 2026-12-25 (97/97 on the current corpus, §2) |

Suggested first conference batch, derived from the remaining corpus gaps:
the surface negatives proposed in
[SC_GENERIC_P1_NEGATIVES_PROPOSAL.md](SC_GENERIC_P1_NEGATIVES_PROPOSAL.md)
(N1–N4: method-turbofish bound, borrowed, qualified, phantom — note the
mechanism corrections and the N4 live acceptance hole documented there),
checking elaborator-vs-lint E315 coincidence per witness.

## 4. Handoff

Next steps: (1) fix or pin the OCaml toolchain so
`scripts/ci/sc_lint_ml.sh` builds natively on Darwin arm64 (bytecode
already measures 97/97, §2); (2) create the E13-ready surface fixtures
(N1, N2 in its unused-generic-body form, N3 — N4 is **blocked** until the
undischarged-bound compiler hole is fixed, see proposal §N4) and run their
gate on Linux/t560, on a fresh native arm64 Madaros, or via Lima on this
Mac (§1.1) for today's checker/specializer lanes, feeding each elaborated
SC to lane P3 and Lean `sc-core-check` (both already runnable natively on
this Mac). Do not treat any native Mac `./bin/souc check` output from the
Linux prebuilt as a verdict.
