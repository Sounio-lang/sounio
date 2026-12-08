<!-- docs:meta
topic_id: repo.docs.decisions.adr-036-fmri-smyrnis-phase0
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.decisions.adr-036-fmri-smyrnis-phase0
-->

# ADR-036: Phase 0 of the Smyrnis fMRI analysis in Sounio — the measurement layer, its stations, its oracles and its data custody

- Status: **Proposed** (2026-12-08)
- Deciders: Demetrios Chiuratto Agourakis
- Refines: ADR-009 (admits Stan under its §2 clause), ADR-016 and ADR-019 (confidence vs. statistical uncertainty), ADR-032 (source sets and units in the type), ADR-034 (fusion with identity).
- Number: 035 is held by an unpublished draft (named assumption sets), so this record takes 036.

## Context

The manuscript BPSC-S-26-01065 ("Insula-Parietal Circuit Dynamics Predict Reaction Time Variability in Schizophrenia", Agathokleous … Smyrnis; under review at *Biol Psychiatry CNNI*) relates intra-subject RT variability (RTSD, ex-Gaussian σ and τ) to insula–parietal activation, task-weighted ROI-to-ROI connectivity and DCM. Its pipeline is SPM12, CONN, MATLAB `egfit`/`fitdist` and Python statsmodels.

A gap analysis (2026-12-08, read against `c0a169ad3`) listed 37 items from raw NIfTI to Bayesian model averaging. This ADR decides only **Phase 0**: carry the per-subject estimation uncertainty of σ, τ and of the connectivity estimates into the brain–behaviour association, without reading a single NIfTI. Phases 1–6 of that analysis stay a roadmap and are not decided here.

### What `main` has (re-read at `c0e382393`, 2026-12-08)

All OBSERVED, file:line on that commit.

| Finding | Where | Consequence |
|---|---|---|
| `sqrt_f64` is 10 Newton steps started at x; the Pearson denominator goes through it | `stdlib/fmri/connectivity.sio:18-33, 95` | r is wrong by orders of magnitude for real-scale BOLD (gap analysis probe: r = 0.000123 for a perfect correlation; re-measured in S1 as a prediction) |
| `run_fmri_pipeline_gate` prints 11 metrics that are literals in the code | `stdlib/fmri/pipeline_real.sio:151-175` | — |
| The golden pins the same 11 literals, and the science gate compares them at 1e-6 | `tests/fixtures/fmri/pipeline_golden.v1.json`, `scripts/ci/stdlib_science_pipeline_gate.sh:9, 488` | The fMRI half of the gate cannot fail for any numerical reason. It is a tautology presented as a regression test |
| `stdlib/fmri/lib.sio` (the header promising motion correction and `Knowledge<T>`) | removed by `e84c5a2d` (#3284) | The gap analysis's §2.1 is stale on this point |
| `CovarianceMatrix` holds n ≤ 24 and `cov_new` clamps larger n **silently** (the file's own "KNOWN DEFECT" comment) | `stdlib/epistemic/covariance.sio` | A PEB second level (6 regressors × parameters) exceeds 24 and would be computed for the wrong matrix |
| `multivariate.sio` has only private fixed `Cov2x2`/`Cov4x4`, with hard-coded χ² quantiles; no `MultivariateKnowledge` type exists in the repository | `stdlib/epistemic/multivariate.sio`; code search | The gap analysis's API used a type that does not exist |
| `bayes/mcmc.sio` is Metropolis–Hastings with an LCG, ≤ 256 data points, model chosen by `model_id` | `stdlib/bayes/mcmc.sio:240, 332` | No Sounio sampler can run the errors-in-variables model |
| No ex-Gaussian anywhere; `stdlib/units` has no time unit in milliseconds | grep | — |
| The causal-connectivity benchmark uses literal r values | `benchmarks/fmri/causal_connectivity.sio:424` | — |

## Decision

### 1. Scope

Phase 0 only. NIfTI I/O, spatial preprocessing, the voxelwise GLM and RFT, CONN denoising and DCM inversion stay in SPM12/CONN. Sounio consumes their exported outputs, and every consumed artifact carries provenance: sha256 of the input file, the producing tool and its version.

### 2. Oracles (ADR-009)

1. **Stan is admitted as a `verified_foreign_reference`** under ADR-009 §2, for the likelihood and posterior claims of this ADR (stations S3, S5, S6). Against the four criteria of ADR-009 §1:
   1. the Stan models are written from the papers (Lacouture & Cousineau 2008 for the ex-Gaussian; McCullagh & Nelder for the GLM families; Carroll et al. 2006 for measurement error), never transliterated from `.sio`;
   2. Stan is statically typed, and its model block is declarative;
   3. CmdStan is pinned (version and sha256 in the gate script and in `artifacts/audit/claim_oracle_inventory.tsv`) and driven through the CmdStan command line, never through cmdstanpy or rstan;
   4. insufficiency rationale: there is no second Sounio implementation of these likelihoods, and no Sounio HMC sampler (`bayes/mcmc.sio` is MH, ≤ 256 points).
2. **Python, R and MATLAB stay `external_corroboration_only`.** statsmodels, `egfit` and SPM enter only as the authors' published numbers (the manuscript's tables): external acceptance data, not oracles.
3. **Numerical primitives** (S1, S4) get a C++23 twin, written from the published formulas (the `spm_hrf` parameters, the DCT-II high-pass basis), per ADR-009's table.
4. **Diversity rule:** `stdlib/` is toolchain, so each station's receipt is the agreement of the `.sio` result and its twin. A disagreement is logged as an anomaly before either side is called wrong.

### 3. Types

No new types are invented where the substrate exists.

- **Scalars:** `Knowledge`, per ADR-032 and ADR-019 (statistical uncertainty kept separate from certified intervals).
- **Correlated vectors** ((μ, σ, τ) per subject, GLM β, DCM `Ep`/`Cp`): `CovarianceMatrix`, only after S-L1 makes its capacity refusal loud.
- **RT in milliseconds:** unit-branded per ADR-032 (`τ @ u`) once `stdlib/units` has a time-in-ms unit. Until then, fields are suffixed `_ms` and conversion goes through one function.
- **Confidence channel** (ADR-016/019), lowered — never folded into uncertainty — when: the ex-Gaussian loses the AIC comparison for that subject (Akaike weight < 0.5); a subject has < 100 valid trials; an ROI has < 30 voxels; a block sits within 2 percentage points of the 20 % QC rule.
- **Rule:** never reduce a covariance to marginal standard deviations before the last step.

### 4. Stations

Line **fMRI Smyrnis**. One station runs at a time, in this order. Every prediction is written, with its model, before the run.

| # | Content | Prediction (model) | Receipt | Twin | Needs |
|---|---|---|---|---|---|
| **S0** | Honesty. `run_fmri_pipeline_gate` either computes its metrics from the fixtures or is removed; the `fmri` block leaves the golden; the benchmark's literal r values are removed or labelled as illustrative inputs | The only dependants are `tests/stdlib/fmri/test_pipeline_real_e2e.sio` and the science gate (grep at `c0e382393`); no other test changes | gate output before/after; grep | — | — |
| **S-L1** | `cov_new(n > 24)` refuses instead of clamping; effect row propagated | Compile breaks only in the transitive callers named in the defect comment (`cov_from_correlation`, `cov_scale`, `cov_project`, `stdlib/neuro/{mod,ct}.sio`, `gum_supplement1.sio`) | witness: `cov_new(25)` refuses | — | — |
| **S1** | `stdlib/fmri`: delete the local `sqrt`/`cos`/`sin`/`log`, use `math::pure` or libm; DCT high-pass with K = ⌊2·N·TR/T₀⌋ + 1 and the DCT-II basis | Before the fix, the probe x = 1000 + 10t, y = 2000 + 10t (t = 0..99) gives r ≈ 1.2e-4; if not reproduced, anomaly. After: r = 1 ± 1e-12 (exact sqrt; cancellation bounded by n·ε·cond). N = 180, TR = 2 s, T₀ = 128 s → K = 6 (33 today). A pure linear trend is removed to < 1e-10 | probe output, K, residual | C++23, \|Δ\| < 1e-12 | S0 |
| **S2** | Tabular ingestion: trials, ROI time series (T × R + task weights), covariates, over `data/csv_reader.sio` and `NumericBuffer` | A 10⁶-row file re-emitted with 17 significant digits is byte-identical. Heap allocation works on the default Madaros engine; if not (`bigframe` mentions `lean_single`), that is a language blocker, logged as such | sha256 in/out | C++23 reader, same sha256 | S1 |
| **S3** | RT: cleaning (correct only, RT < 120 ms out), RTSD, RTCV; ex-Gaussian MLE over (μ, log σ, log τ) with a log-space density (`erfcx` for small τ), BFGS, moment start as in `egfit`, observed Hessian → 3 × 3 covariance; bootstrap when n < 100 or the Hessian is ill-conditioned; lognormal and inverse Gaussian in closed form; AIC and Akaike weights; split-half reliability with Spearman–Brown | Simulation, n = 300 trials, (μ, σ, τ) = (400, 40, 100) ms, 1000 replicates: 95 % Wald coverage in [93, 97] % for each parameter; corr(μ̂, τ̂) between −0.8 and −0.5 (μ and τ trade off in the mean). At n = 48 (ds000102), coverage for τ falls below 93 %, which triggers the bootstrap path and lowers confidence | coverage table, seeds | Stan `exp_mod_normal` (λ = 1/τ) optimizing: \|Δ\| < 1e-4 relative; NUTS posterior SD / Hessian SE in [0.9, 1.1] at n = 300 | S2, S-L1 |
| **S4** | `spm_hrf` from its published parameters [6 16 1 1 6 0 32], microtime 16; task weights = boxcar ⊗ HRF, sampled per TR, rectified; weighted bivariate r and β (CONN weighted GLM); effective degrees of freedom (Bartlett; xDF, Afyouni et al. 2019) | HRF peak between 4.5 and 5.5 s at dt = 0.1 s (gamma(6,1) mode 5 s, pulled slightly earlier by the rising undershoot term), sum normalised to 1. Two independent AR(1) series with ρ = 0.5: Bartlett gives n_eff ≈ n(1 − ρ²)/(1 + ρ²) = 0.6n; the empirical SD of Fisher z over 1000 replicates is within 5 % of 1/√(n_eff − 3); the naive 1/√(n − 3) underestimates it by ≈ 1.29× | HRF vector, calibration table | C++23, \|Δ\| < 1e-12 | S1, S2 |
| **S5** | GLM families (Gaussian, Gamma, inverse Gaussian; identity, log, inverse links); IRLS over the dynamic QR; Pearson dispersion; AIC; Wald tests; βstd and response-scale marginal effects; Shapiro–Wilk generalised beyond n = 100 | Gamma–log simulation with known β, 1000 replicates: 95 % coverage in [93, 97] % | coverage table | Stan optimizing with the same family and link: \|Δβ\| < 1e-6 relative | S2, S-L1 |
| **S6** | Errors in variables: SIMEX and reliability disattenuation in Sounio; the Bayesian latent-variable model in Stan, labelled *about Sounio, pending port* until a Sounio HMC exists | Reliability 0.6 on the regressor: the naive β attenuates to ≈ 0.6β (classical attenuation); SIMEX with a quadratic extrapolant under-corrects by a known amount; the Bayesian model recovers β with nominal coverage | recovery table | Stan (the Bayesian half), C++23 (SIMEX) | S3, S4, S5 |
| **S7** | Replication as compatibility: standardised difference, Cochran's Q, I², replication Bayes factor (Verhagen & Wagenmakers 2014), TOST | Closed forms | values on synthetic pairs | C++23, \|Δ\| < 1e-12 | S5 |
| **S8** | DCM/PEB import from CSV (`Ep`, `Cp`, `F`, `Pnames`) into `CovarianceMatrix` | The B-parameter subset fits in n ≤ 24; the full PEB second level exceeds 24 and is refused by S-L1 — the first real use of the refusal, which then forces a dynamic covariance | refusal witness; subset round-trip | — | S2, S-L1 |

The critical path S1 → S2 → S3 → S4 needs no data from the Smyrnis group: synthetic data and OpenNeuro ds000102 (CC0) are enough.

**Acceptance against the manuscript** waits on data and is not a station: ex-Gaussian best by AIC in 73/80 subjects; Table 4 βstd within 1e-3; BMA β of 1.74 and 1.39 Hz within 1e-6 Hz from the PEB export.

### 5. Data custody

The group's data are clinical data from patients with schizophrenia, collected in the EU (GDPR) and to be processed in Brazil (LGPD). A data-use agreement is under negotiation. Until it is signed:

- no subject-level data enter the repository, chat workspaces, Paradev worktrees or any agent's context;
- every station runs on synthetic data and ds000102.

After it is signed:

- only pseudonymised subject identifiers;
- storage at a restricted CephFS path outside the shared `/orangefs/training/claude` tree, readable only by jobs submitted through Slurm;
- receipts carry aggregates and input sha256, never rows.

The request to the group (trial-level RTs, denoised ROI time series with task weights, per-subject ROI activations, `DCM.mat`/`PEB.mat` or their CSV export, age/sex/group) and the open ambiguities (CONN and SPM12 versions, slice order, FD definitions, DCM inputs and fields, chosen GzLM families) are part of the agreement's annex.

### 6. Novelty (ledger, separate from building)

The first sentence of this section, "carrying the full per-subject estimation covariance … changes the group × neural interactions", did not survive. Five search rounds on 2026-12-08 narrowed it, and four simulation runs measured its mechanism. The ledger row is N-28 (`claude/novelty/2026-12-08-N-28-ledger-row.md`, project docs).

**What the rounds removed (rule 10: each kill applies only to the clause it refutes):**

- **Propagating first-level uncertainty into the group model** is known: PEB carries the DCM posterior covariance (Zeidman et al. 2019). PEB does treat the behavioural regressors in its design matrix as exact, so the regressor side stays open.
- **Differential reliability between groups biasing group × covariate interactions** is known: Chapman & Chapman; Muff & Keller 2015.
- **Dependent measurement error between X and Y** producing spurious association, which an independent-error correction makes worse, is known: VanderWeele & Hernán; Shaw et al.
- **Static provenance refusing a statistical procedure, with a Lean proof,** is known:
  - Tacet (Abuah, arXiv 2608.27451): design-premise refusal of tests on counts;
  - StatWhy / Belief Hoare Logic (CAV 2025): verification of declared assumptions.

**Surviving sentence (CANDIDATE, new combination):**

> Nobody has shown a static check that derives, from measurement-uncertainty source sets carried from the instrument, that the errors of a regressor and of a response are dependent, and refuses an errors-in-variables estimator that assumes they are independent.

The closest works, and what each lacks:
- Tacet lacks measurement error, covariance and regression.
- StatWhy lacks derivation from lineage.
- VanderWeele–Hernán lacks a static derivation.

**Only-Sounio test:** the check needs ADR-032 source sets with covariance, and Lean-checked refusals (theorem (b)). It passes, narrowly. Fitting the models (Stan, EIV) is engineering.

**Mechanism, measured in Sounio** (Slurm 36234; `experiments/n28/` on `research/n28-grid-sio`). A `.sio` instrument and a C++23 twin produce bit-identical outputs. All the predictions below were registered before the run.
- The spurious correlation follows r = ρ_e·√((1−λx)(1−λy)) in 9/9 cells.
- An independent-error EIV correction amplifies the spurious slope by about 1/λx (1.51–1.54) in 9/9 cells.
- A dependent-error correction removes the slope up to two finite-sample terms. Its covariance divisor must be K−1.

**Size in this study (NOT ESTABLISHED):**
- DCM B-parameter reliability is about 0.35–0.7 (Frässle et al. 2016).
- With ρ_e ≤ 0.2, that gives r ≲ 0.06–0.10, below what n = 80 can detect.
- The burden is to show that the check changes a real conclusion, here the reported PEB interactions. Until then the row demonstrates the mechanism only.

**Building is unaffected (rule 9).** The check becomes an estimator contract on E230/E314. It reuses Tacet's design-premise checker and its Lean mechanisation as prior art. It also feeds S6 (EIV): S6 must refuse an independence-assuming correction when the regressor and response share trial sources.

## Consequences

- The fMRI module stops reporting numbers it does not compute.
- CmdStan enters the oracle toolchain. It is built inside the job's scratch on the nodes, since the nodes carry no package manager state for it.
- Progress is counted in stations with receipts, not in person-weeks.
- Phases 1–6 stay in the gap analysis as a roadmap.

## Owed before Accepted

1. S0 and S-L1 on `main`.
2. The Stan row, with pinned CmdStan version, in the claim-oracle inventory.
3. The founder's review of the §6 surviving sentence (N-28, narrowed 2026-12-08).
4. The data-use agreement's status recorded here.

## Grounded in

`main` at `c0e382393` (2026-12-08): the files and lines in the Context table; `e84c5a2d` (#3284); ADR-009, ADR-019, ADR-032, ADR-034.
