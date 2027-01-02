# Year-2 Four Pillars Audit Dossier (2026-12-31)

Branch: `feat/year2-four-pillars-pharos-ddc-unknown-silicon` (base `origin/main` `9304ba4433`).
Gen2 merge-lane status: zero paths under `scripts/ci/gen2_receipt_inputs.txt` modified (`GEN2_PREFLIGHT_OK`).

Evidence labels follow `FOUNDER_INTENT.md` strictly: `MEASURED`, `DERIVED`, `OBSERVED`, `NOT ESTABLISHED`.

---

## Pillar I — Pharos Executable Loss Ledger (`--max-loss` + Closed-World Census)

- **Superseded in part on 2027-01-01.** The census, certificate and `diff` results below were measured on `ba87c0955b` and are kept as that day's record. They describe a checker that graded compiler *file names* from a table typed into the tool, and traces written inside the gate with a placeholder ELF digest; no compilation produced them. The `census`, `verify` and `diff` subcommands no longer exist. The compiler now emits the ledger itself and the checker verifies that file: see `docs/audit/PHAROS_LIVE_DOSSIER_2027-01-01.md`. The Lean theorems listed below still hold and are still in the module.
- **Lean 4 formalization (`MEASURED`, 0 custom axioms, 0 `sorry`, 0 `native_decide`):**
  - Module: `formal/SCPharosLossLedger.lean`
  - Headline theorems verified via `#print axioms`: `lossCompose_assoc`, `lossCompose_comm`, `lossCompose_idem`, `precisionDemotion_dominance`, `f64_f32_widening_does_not_launder`, `unaccounted_pass_refused`, `max_loss_budget_sound_complete`, `calibrated_crime_exact_localization`, `calibrated_crime_refused_at_index_1`.
  - Axiom footprint: standard Lean axioms only (`propext`, `Quot.sound`).
- **Dual executables & gate (`MEASURED`):**
  - Native Sounio: `tools/pharos/pharos_ledger.sio` + `demos/year2_four_pillars/pharos_calibrated_crime.sio`.
  - Independent C++23 oracle: `tests/oracles/pharos/pharos_ledger_twin.cpp` (`-std=c++23 -O2 -Wall -Wextra -Werror`).
  - Gate: `scripts/ci/pharos_loss_ledger_gate.sh` -> `PHAROS_LOSS_LEDGER_GATE_OK`.
  - Closed-world census of live `self-hosted/ir/*.sio`: **`50/50`** accounted; synthetic `rogue_unaccounted_pass.sio` refused with `exit 2` (`REFUSED_SILENCE`) identically in Sounio and C++23.
  - Clean `LossFree` trace under `--max-loss=loss-free`: `ADMITTED` (`exit 0`), byte-identical certificate Sounio == C++23.
  - Calibrated crime (single planted `reassociation` at index `2`, site `202` under `--max-loss=rounding-shift`): `REFUSED_BUDGET` (`exit 1`), `diff=1/1` (`missed=0`, `hallucinated=0`), `cert_sha256=96a4df06fcea2519d679d61000b1aaad3b31acdbbffe7669dbd59c1790b7fa68` (byte-identical Sounio == C++23).
  - Non-associativity & dominance witness (`pharos_calibrated_crime.sio`): Cayley-Dickson octonion `||[e1, e2, e4]||_2^2 = 4`, IEEE-754 cancellation `((1e16 + -1e16) + 1.0) = 1.0` vs `(1e16 + (-1e16 + 1.0)) = 0.0`, precision demotion dominance `f64(53) -> f32(24) -> f64(53) = PrecisionDemotion(24)`.
- **Related defect fixed (`AGENTS.md` §Defects):**
  - `scripts/dev/sounio-lint.py` Rule 1 (`no_semicolons`) previously flagged `;` inside valid Sounio fixed-size array types/repeat literals `[T; N]` / `[val; N]` and trailing `//` comments. Fixed and covered by discriminating regression checks inside `scripts/ci/sounio_year2_four_pillars_gate.sh`.

---

## Pillar II — Zero-Prebuilt Root-A ∧ Root-B DDC (`ADR-029`) & Boot-Voted `Sporos` Loader

- **Lean 4 formalization (`MEASURED`, 0 custom axioms, 0 `sorry`, 0 `native_decide`):**
  - Module: `formal/Bootstrap/TMRBootLoader.lean`
  - Headline theorems verified via `#print axioms`: `unvotedLoader_fault_mass`, `bootVotedStage_err`, `boot_entry_window_strictly_smaller`, `quadratic_suppression_witness`, `loader_tri_word_majority_sdc_zero`, `loader_tri_word_split_refused`, `bootHeader_single_arena_fault_sdc_zero`.
  - Axiom footprint: standard Lean axioms only (`propext`, `Classical.choice`, `Quot.sound`), with `boot_entry_window_strictly_smaller` using zero axioms.
- **Boot-voted native VM (`sporos_vm_boot_tmr`, `MEASURED`):**
  - Generator: `bootstrap/model/sporos_vm_boot_tmr_gen.cpp` (`13,857` bytes, `2,744` instructions self-checked against `X86Vm.decode`, zero `0f 85`, `0f 05` only at syscalls; emits static ELF64 + Format A `.hex` for `seed-a` + Format B `.oct` for `seed-b`).
  - `L_start=0x402044`, `L_boot_vote_entry=0x402073` (canonical 38-byte TMR voter reached after **`15` instructions**!), `L_boot_vote_code=0x40287e` (independent Pass-2 SPR1 re-decode from immutable `file_base` into `code2` and `code3` including temporary `+40`/`+48` metadata + word-by-word 3-arena majority vote & in-place repair **before** `checkProg`, reloading `OFF_MAIN`/`OFF_NW`/`OFF_ND` from voted `code1`, then zeroing `+40`/`+48` across all three arenas after `chk_all_ok`).
- **`ptrace` Pre-Vote Window & Single-Bit Loader Fault Injection (`bootstrap/model/boot_tmr_fault_inject.cpp`, `MEASURED`):**
  - `l1-0.spb < l1.sexp`: unhardened `sporos_vm` = **`1,067,333`** instructions to `0x40024a` vs `sporos_vm_boot_tmr` = **`15`** instructions to `0x402073` (**`71,155x` reduction**).
  - `l1.spb < l2.sexp`: unhardened `sporos_vm` = **`1,965,420`** instructions to `0x40024a` vs `sporos_vm_boot_tmr` = **`15`** instructions to `0x402073` (**`131,028x` reduction**).
  - Single-bit arena fault sweep (`code1`/`code2`/`code3` × 10 offsets incl. header `main`/`nw`/`nd`/`tot_instrs`, `words[main].ins`, `words[0].nc`, `words[0].na`, `words[0].ann_file_off` × 4 bit positions = 120 injections): **`masked_ok=120/120`, `sdc=0`**, 3-way split negative control **`split3_exit=3`**, **`split3_sig=0`**.
  - Note on `boot_tmr_fault_inject.cpp`: stdout capture uses an unlinked `mkstemp` temp file descriptor (no 64 KiB pipe deadlock).
- **Full Zero-Prebuilt-ELF Diverse Double-Compiling (`scripts/ci/root_ddc_and_boot_tmr_gate.sh --full`, `MEASURED`, 2m36s):**
  - Executed in a `PATH`-stripped hermetic subshell (`env -i`, zero `gcc`/`g++`/`clang`/`cc`/`c++`/`ld`/`as`), starting strictly from `seed-a` (Format A `.hex`) and independently `seed-b` (Format B `.oct`). Every stage matched bit-for-bit (`rootA == rootB`):

| Stage / Artifact | Bytes | SHA-256 (`MEASURED`) |
|---|---|---|
| `seed-a` | — | `a8accfcbc04afca5f54ad1fd1a33949587fd6e1e0249ec581087d591426330a5` |
| `seed-b` | — | `bc5608017167b21ab0df1fddda4f23ffab2d825d78c7cb2c09d14b82c4ef7214` |
| `sporos_vm_boot_tmr` | `13,857` | `513be336b56cb49ada8702c5de9e2bf4e439d8bcaeef39c77d29878c496b5324` |
| `l1-0.spb` | — | `9426d05819ce932409e71aa230b7878588cd8eace76747f4f9afb8274dfd9151` |
| `l1.spb` | — | `dbc4438ead363360706453f15ca02bc2bda03976e8e62d30813808a818f225c5` |
| `l2.spb` | — | `a035a3bfb72841d3dd0af1c477c0e026b3a729d979def58987be5a78661be411` |
| `standalone.elf` | — | `9a7c6cffaae78bc1ba63a556dbcc1af28db7c32701c15a0896249a55ae26663d` |
| `X.elf` | — | `03d4cde02617b44a1be8b7614d5ea1e46d34f7a105b6f25de218715b728128a4` |
| `lean_single` fixed point (`ls_gen2_A == ls_gen3_A == ls_gen2_B == bin/souc-lean-single-x86_64`) | — | `6df173c955d01e6909d455dd45b950fe6084073494b1c02955ff00b84f69ab09` |
| Modular `Madaros` (`madaros_rootA.elf == madaros_rootB.elf`, isolated `SOUNIO_MADAROS_NOCACHE=1` builds) | `106,437,080` | `497f6279df59371aa0e9f7f8ffc8446d958f4768456a9adf38cfd5efae3363c9` |

---

## Pillar III — `Unknown<Cause>` Typed Ignorance + 51-Bit IEEE-754 Quiet-NaN Payloads

- **Lean 4 formalization (`MEASURED`, 0 custom axioms, 0 `sorry`, 0 `native_decide`):**
  - Module: `formal/SCUnknownTypedByCause.lean`
  - Headline theorems verified via `#print axioms`: `causeOfCode_causeCode`, `causeJoin_never_downgrades_mnar`, `causeJoin_never_downgrades_neverExisted`, `liftBinOp_never_launders`, `completeCase_refused_iff_has_nonignorable`, `completeCase_mnar_sign_flip_witness`, `manski_sum_sound`, `neverExisted_refuses_measurement_and_revalidation`, `rung3_abduct_roundtrip_exact`, `qnan51_pack_unpack_exact`.
  - Axiom footprint: standard Lean axioms only (`propext`, `Classical.choice`, `Quot.sound`), with `causeOfCode_causeCode` and `causeJoin_never_downgrades_neverExisted` using zero axioms.
- **Native Sounio & C++23 parity (`scripts/ci/unknown_typed_by_cause_gate.sh`, `MEASURED`):**
  - Dataset: `datasets/san_real_patient/processed.cleveland.data` (`N=303` human patients).
  - Byte-identical stdout TSV between `demos/year2_four_pillars/unknown_typed_by_cause.sio` and `tests/oracles/unknown_typed_by_cause/unknown_typed_by_cause_twin.cpp`:
    - `qnan51_vectors=54`, `mismatches=0`, `raw_launder_refused=54` (all 51 quiet-NaN payload bits survive stack, struct, array, call & return on x86-64 with zero canonicalization).
    - `real_uci_unmeasured=6`, `real_uci_unmeasured_roundtrip=6` (all 6 real `?` values in `ca` and `thal`).
    - `mnar_censored=59` (`oldpeak >= 2.0`), `mnar_complete_case_verdict=REFUSED_MNAR`.
    - `true_prevalence=0.4587`, `cc_biased_prevalence=0.3647` (`-0.0940` selection bias under complete-case deletion).
    - `manski_lo=0.2937` (`manski_lo_exact=89/303`), `manski_hi=0.4885` (`manski_hi_exact=148/303`), `manski_contains_true=1` (outward-rounded decimal enclosures verified against exact rationals).
    - `never_existed_discharge=RUNG3_ONLY`, `rung3_roundtrip_ok=303`.

---

## Pillar IV — `Kulisch136` TMR + `ADR-053` Conditioning + Pure-Kernel Lean 4 Certificate

- **Hardware ledger (honest reporting per `FOUNDER_INTENT.md`):**
  - `OBSERVED` (`2026-12-31` via `sinfo`): Slurm `fpga` partition node `dl380-dl380-proxmox` is `drain*`.
  - `NOT ESTABLISHED`: physical Alveo U250 FPGA bitstream execution in this run (no local `/dev/xfpga*` or `/opt/xilinx`, and `fpga` Slurm node drained).
  - `MEASURED`: native x86-64 execution (`./bin/souc compile`), Madaros `-t fpga-u250` HLS C++ emission + host C++23 execution linked directly against emitted `krnl_year2_clinical_kulisch136_tmr`, and pure Lean 4.33.0 kernel verification of the emitted `--emit-lean-cert` certificate.
- **Measured results (`scripts/ci/silicon_syndrome_adr053_vertical_gate.sh`):**
  - Pure-kernel Lean 4.33.0 certificate verified: `YEAR2_LEAN_CERT_KERNEL_VERIFIED sha256=9c7868ac2142842301a6ac16d824e8d1ae65c3f43a05216d836ac64e28c614cb` (`0` custom axioms, `0` `sorry`, `0` `native_decide`).
  - UCI Cleveland `N=303` cohort across `SLR0` (`0..151` + `+2^1000` guard + lane-1 SEU) and `SLR1` (`152..302` + `-2^1000` guard), byte-identical Sounio native vs emitted-HLS C++23:
    - `exact_dot_int=4098734` (`exact_dot_bits=4706056375589928960`) vs `naive_f64_bits=0` (`100%` signal erasure in standard `f64`).
    - `merged_status=1`, `merged_lane_mask=2`, `silicon_claim_exact=1`.
    - `O(1)` reversible leave-two-out counterfactual: `loto_expected_int=4072925` (`loto_bits=4706000951184457728`).
    - `splitbrain_refused=1` (`SDC = 0`).
  - Compile-fail refusal controls verified: `E420` (no partial cert/ELF left behind) and `E441..E445`.

---

## Global Lean Inventory

- `bash scripts/dev/gen_axiom_inventory.sh --check`: `files=556 axioms=0 axiom_files=0 native_decide=463 native_decide_files=78 sorry=0` (`up to date`).
- Zero new `axiom`, zero new `sorry`, zero new `native_decide` across all three new Lean 4 modules.
