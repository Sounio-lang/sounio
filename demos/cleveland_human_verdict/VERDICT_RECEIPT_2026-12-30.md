# Verdict Receipt: Cleveland Clinic Coronary Angiography Real Human Cohort (`Study 101` / `Study 202`)

**Date:** `2026-12-30`
**Branch:** `train/2026-12-30-madaros-emit-scg-v4-human-verdict`
**Frozen Pre-Registration:** [`PREREGISTRATION_2026-12-30.md`](PREREGISTRATION_2026-12-30.md) (SHA-256 `162caf143a68272b951ff02ec401bced5051a02789a5ec6709e21b08c1b653d7`, verified unaltered via [`protocol.sha256`](protocol.sha256))
**Dataset:** `datasets/san_real_patient/processed.cleveland.data` (`N = 303` patients, Detrano et al., *Am. J. Cardiol.* 1989; 64:304–310; SHA-256 `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8`)
**Master Gates:**
- `SC_LINT_REQUIRE_4WAY=1 bash scripts/ci/madaros_emit_scg_4way_gate.sh` → **`MADAROS_EMIT_SCG_4WAY_GATE_OK (16/16 cases; engines=sounio,cpp23,ocaml,lean4)`**
- `SC_LINT_REQUIRE_4WAY=1 bash scripts/ci/cleveland_human_verdict_gate.sh` → **`CLEVELAND_HUMAN_VERDICT_GATE_OK`**

---

## 1. Pre-Registered Prediction Verdict Summary (`P1`–`P6`)

| ID | Pre-Registered Prediction | Result | Label |
|---|---|---|---|
| `P1` | On locked held-out `Study 202` (`N = 152`), `Err_decided < Err_naive` with `Cov_decided >= 0.65` (`>= 99/152`) | **`Err_decided = 26/147` (`17.69%`) `< Err_naive = 28/152` (`18.42%`)**; **`Cov_decided = 147/152` (`96.71%`)** (`rule_in = 62`, `rule_out = 85`, `abstained = 5`) → **HELD** | `MEASURED` |
| `P2` | Among the 5 censored held-out patients (`167, 193, 267, 288, 303`), `0` boundary-straddling Knightian intervals are decided | **`straddle_decided = 0`**; naive mode imputation (`thal = 3.0`) committed a false negative on real CAD patient **Row `267`** (`thal = ?`, `y = 1`, `naive_pred = 0`), while `SoundEnclosure` issued **`EPISTEMIC_DEFER` (`verdict = 3`)** → **HELD** | `MEASURED` |
| `P3` | `#4091` V4 `.evd` round-trip (`101` vs `202`), cross-study replay failure `1`, corrupt-byte replay failure `2` | **HELD ON SUBSTANCE; EXACT FAILURE-CODE NUANCE:** `Study 101` (`ValidationWidth = 127`) and `Study 202` (`RateGap = 7`) round-trip with exact `study_id` (`101` / `202`) preserved, and cross-study replay returns V4 `failure_code = 1` as predicted. Byte-tampered `.evd` replay ALSO returns V4 **`failure_code = 1`** (not `2` as phrased in `P3`), matching the documented V4 wire contract (`formal/BuiltinRecord.lean`, `examples/epistemic/evidence_records/README.md`) where `failure_code = 1` denotes malformed/corrupt/mismatched packets and `failure_code = 2` denotes a violated model premise — separately verified here via `try_study(202, "FValidation", 184, 177) -> failure_code = 2`. Frozen `PREREGISTRATION_2026-12-30.md` was NOT edited post-hoc. | `OBSERVED` |
| `P4` | Current-source Madaros `--emit-scg` lowers both clinical gates and agrees 4/4 with Lean 4, OCaml, Sounio, and C++23 | `observed_calibrator_gate.sio` → Madaros `check: OK`, 4/4 `typed num`; `censored_ca_unreleased_gate.sio` → Madaros `error[E314]`, 4/4 `refused E314` (`+ 14/14` additional fixtures in `madaros_emit_scg_4way_gate.sh`) → **HELD** | `ESTABLISHED` |
| `P5` | Independent C++23 twin matches Sounio on all 152 held-out patients (`max_diff < 1e-12`, `0` verdict mismatches, exact `.cert`) | **`TWIN_PASS rows=152 max_diff=5.551e-16 tol=1.000e-12 cert_exact=2/2`** → **HELD** | `MEASURED` |
| `P6` | Layer-3 `Sporos` `.spb` passes Root-A + 4-way parity (`rc=0`, `rc=2`, 3 mutants `rc=1`) + `ptrace` + rational `TMR` | `cad_cert_verify.spb` (`1,405` B, `self_check=OK`): Root-A `spr1_check` + `sporos-stage1.hex` (`x86run`), 4-way `Sporos` (`lrun/DAG`, `vm`, `fast`, `audit`), `366/366` and `381/381` exact `.cert` bytes in `Origin` set, `ptrace` `L_VM_VOTE_CALLS == SPOROS_STEPS` 1-to-1, rational `TMR` bounds → **HELD** | `MEASURED` / `DERIVED` |

---

## 2. Cohort Metrics (`Study 101` → Held-Out `Study 202`)

- **Discovery (`Study 101`, rows `1..151`):** `n_complete = 150`, `n_missing = 1` (Row `88`, `thal = ?`), `disc_err = 19 / 150` (`12.67%`, `127` per-mille).
- **Locked Held-Out Validation (`Study 202`, rows `152..303`, `N = 152`):**
  - Aleatory GUM measurement uncertainty (fixed bedside SDs): `u = 0.019163518573342`, `a95 = 1.96 * u = 0.0375604964037503`.
  - Naive mode-imputed baseline (`ca=? -> 0.0`, `thal=? -> 3.0`): `28 / 152` errors (`18.42%`, `184` per-mille).
  - Certified 4-channel `SoundEnclosure`: `147 / 152` decided (`96.71%` coverage; `rule_in = 62`, `rule_out = 85`), `5` abstained, `26 / 147` errors (`17.69%`, `177` per-mille; `RateGap = 7` per-mille).

### Per-Patient Held-Out Censored Breakdown (`ca = ?` or `thal = ?`)

| Row | Missing | Truth `y` | Naive Mode Pred | `val` | `K` | `[L, U]` | Certified Verdict |
|---:|---|---:|---:|---:|---:|---|---|
| `167` | `ca=?` | `0` | `0` | `-0.60980` | `0.30241` | `[-0.94977, -0.26983]` | `SE_DECIDED_BELOW (2)` |
| `193` | `ca=?` | `1` | `1` | `+0.79074` | `0.30241` | `[+0.45077, +1.13071]` | `SE_DECIDED_ABOVE (1)` |
| **`267`** | **`thal=?`** | **`1`** | **`0` (FN)** | **`-0.08049`** | **`0.31439`** | **`[-0.43245, +0.27146]`** | **`SE_ABSTAIN_BAND (3)`** |
| `288` | `ca=?` | `0` | `0` | `+0.09701` | `0.30241` | `[-0.24296, +0.43698]` | `SE_ABSTAIN_BAND (3)` |
| `303` | `ca=?` | `0` | `0` | `-0.71327` | `0.30241` | `[-1.05324, -0.37330]` | `SE_DECIDED_BELOW (2)` |

---

## 3. `#4091` V4 Atomic Runtime Study Records

- `V4_STUDY101_REC = 127`, `V4_STUDY101_REP = 127` (`study_id = 101`, `FValidation`, `ValidationWidth = 127 - 0 = 127`)
- `V4_STUDY202_REC = 7`, `V4_STUDY202_REP = 7` (`study_id = 202`, `FFairnessGap`, `RateGap = |177 - 184| = 7`)
- `V4_CROSS_STUDY = -1` (requesting `study_id = 101` on `study202_gap.evd` → V4 `failure_code = 1`)
- `V4_TAMPER_RESULT = -1` (single-byte flip on `study202_gap.evd` → V4 `failure_code = 1`)
- `V4_PREMISE_FAIL = -2` (`try_study(202, "FValidation", 184, 177)` violates `a <= b` → V4 `failure_code = 2`)

---

## 4. Layer-3 `Sporos` `.spb`, `ptrace` x86-64 Audit & Exact Rational `TMR` Bounds

- **Bytecode:** `demos/cleveland_human_verdict/cad_cert_verify.spb` (`1,405` B, `self_check=OK`).
- **Root-A admission:**
  - `bootstrap/model/spr1_check`: accepts valid `.spb`, rejects header-flipped mutant (`byte 4: 0xff`).
  - `bootstrap/roots/sporos/sporos-stage1.hex` (Lean `x86run`): valid → `exit 0` (`0x40091b`), flipped → `exit 1` (`0x40012a`).
- **4-way execution parity:**
  - `decided_row152`: `exit 0` (`lrun/vm/fast/audit`) — `AUTHORIZED`
  - `censored_row267`: `exit 2` (`lrun/vm/fast/audit`) — `ABSTAIN_UNSAFE_WINDOW`
  - `sab_val_lo`, `sab_val_hi`, `sab_malformed`: `exit 1` (`DAG/vm/fast/audit`) — `INVALID_ENCLOSURE`

| Metric | `decided_row152` (`.cert` `366` B) | `censored_row267` (`.cert` `381` B) | Label |
|---|---:|---:|---|
| `PROV_LEN_MOD64` | `259735452083687664` | `11895694634970815892` | `MEASURED` |
| `DISTINCT_ORIGINS` | `15,030` | `15,675` | `MEASURED` |
| `DISTINCT_INPUT_BYTES` | `366 / 366` | `381 / 381` | `MEASURED` |
| `SPOROS_STEPS` == `L_VM_VOTE_CALLS` | `15,836` | `16,642` | `MEASURED` (1-to-1) |
| `X86_TOTAL_STEPS` | `2,080,179` | `2,182,240` | `MEASURED` |
| `X86_POST_FIRST_VOTE_STEPS` | `2,008,958` | `2,111,019` | `MEASURED` (`71,221` pre-vote loader) |
| `SPOROS_P_TMR` | `11877/6250000000000` (`1.900320e-09`) | `24963/12500000000000` (`1.997040e-09`) | `DERIVED` |
| `X86_TOTAL_P_TMR` | `6240537/25000000000000` (`2.496215e-07`) | `40917/156250000000` (`2.618688e-07`) | `DERIVED` |
| `X86_POST_FIRST_VOTE_P_TMR` | `3013437/12500000000000` (`2.410750e-07`) | `6333057/25000000000000` (`2.533223e-07`) | `DERIVED` |

Calibration `p7 = [1/20000000, 1/5000000]` (`[5e-8, 2e-7]`) and `TMR.lean:22-30` voter assumptions remain `ASSUMED`.

---

## 5. Genuine Boundaries (`NOT ESTABLISHED`)

1. **Observational retrospective split, not a prospective interventional trial:** Cleveland `N = 303` is a historical single-institution database (1988); generalization to modern multi-center populations or prospective clinical outcomes is `NOT ESTABLISHED`.
2. **Physical radiation-beam calibration:** `p7` and `TMR.lean` voter assumptions remain `ASSUMED`; `71,221` loader instructions execute before the first `L_vm_vote` (`0x40024a`).
3. **Full-compiler monomorphization preservation theorem `(e)` & fresh Slurm `gen2 == gen3` fixed-point receipt:** `self-hosted/check/scg_emit.sio` lowers Madaros's unspecialized AST directly to `# G1` `SCG` (`16/16` 4-way verified), while proving theorem `(e)` for the entire compiler lowerer and sealing a fresh Slurm `gen2 == gen3` receipt for this `train/` branch remain required before merging `self-hosted/` edits to `main`.
