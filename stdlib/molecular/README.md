# stdlib/molecular

Classical particle simulation in a periodic box.

## What is here

`lj.sio` — module `molecular::lj`, reduced Lennard-Jones units.

- Pair energy and pair virial, with the standard long-range corrections for a truncated potential.
- Periodic cubic box with minimum image. Up to 1024 particles in a caller-owned `[f64; 3072]`.
- Metropolis displacement sweeps at fixed N, V, T.
- Grand-canonical insertion and deletion at a given activity, with the tail energy in the acceptance rule.
- Widom test-particle insertion, and the activity from its mean.
- Mean and standard error over independent runs. No within-run error bar is offered.

## What it is checked against

Also: `host_guest.sio` — module `molecular::host_guest`: the sII clathrate lattice (Fd-3m closed from generators, Falenty 2014 coordinates), one-site guest with Lorentz–Berthelot and quadratic Feynman–Hibbs, grand-canonical trials at a given fugacity, cage assignment, and the parameter gradients behind fluctuation sensitivities. Checked by `tests/stdlib/molecular/test_host_guest_oracle.sio` (lattice, field and gradients against `oracles/host_guest_oracle.cpp`, 1e-10) and by `examples/molecular/h2_sii_gcmc.sio` (occupancies and sensitivities against predictions written before the run; results in `examples/molecular/H2_SII_GCMC.md`).

Also: `ice_rules.sio` — module `molecular::ice_rules`: bonds of a periodic water framework, an Euler-circuit orientation that satisfies the Bernal–Fowler ice rules, loop moves that disorder the protons and drive the bond-winding (polarisation) vector to exactly zero, and rigid three-site water (SPC/E geometry and charges, or any other) placed on the result. `ewald.sio` — module `molecular::ewald`: tinfoil Ewald potential of a fixed neutral charge set at a point, and the Ewald energy of a set of rigid neutral molecules. Both are checked by `tests/stdlib/molecular/test_sii_charges_ewald.sio` against `oracles/sii_ewald_oracle.cpp` (long double, same minstd generator): the configuration fingerprint, the residual dipole, the Ewald potential, the Alavi-H2 energy in a small and a large cage at two splitting parameters, the orientational extremes and Boltzmann factor at four cage centres, and a five-molecule guest–guest energy. The oracle also checks what the test cannot (`oracles/sii_ewald_predictions.txt`, sha256 a0abd95d…, written before it ran): Ewald against the cubic direct sum, the point-quadrupole limit, and the Laplace identity that makes the orientation average vanish.

Also: `langmuir.sio` — module `molecular::langmuir`: the Langmuir constant of a light guest beyond the classical one-site picture. Feynman–Kac paths (Lévy bridges on molecular::lj's generator) give the exact quantum centre-of-mass ratio C_q/C_cl and the quantum pair and triple ratios R₂, R₃ of a multiply occupied cage; the charged (three-site) guest's orientationally averaged constant in the Ewald potential of an ice-rule host gives ln R_c. Checked by `tests/stdlib/molecular/test_langmuir_oracle.sio` against `oracles/langmuir_oracle.cpp` (same algorithms and random stream, 1e-9) and against large independent runs (within 4 standard errors; `oracles/langmuir_predictions.txt`, sha256 19fd4e0a…, written before the library). Results: `examples/molecular/H2_SII_GCMC.md`.

Also: `promoter.sio` — module `molecular::promoter`: a light guest in the small cages of a hydrate whose large cages hold a rigid promoter (THF in sII). The promoter sits at its cage centre with uniform orientations independent of the guest, so the orientation average factorises per molecule; one quadrature over the small cage gives the Langmuir constant with and without the promoter and d ln C / d(ε_H, σ_H), averaged over a deterministic orientation set (Shoemake quaternions from the Halton sequence). A factor ξ scales every guest–promoter well depth. Checked by `tests/stdlib/molecular/test_promoter_oracle.sio` against `oracles/promoter_oracle.cpp` (same quadrature and orientations, 1e-9; `oracles/promoter_predictions.txt`, sha256 2d1f6fd6…, written before the library). For H₂ next to TraPPE-UA THF at 250 K the promoter raises C of the 5¹² by 34 %, the same in SPC/E, TIP4P/Ice and TIP5P to 0.002 in ln C.

| Check | File | Reference |
|---|---|---|
| Analytic values, energy bookkeeping, near-ideal limit of the exchange move | `tests/stdlib/molecular/test_lj_core.sio` | closed forms; second virial coefficient |
| Energy and virial of a fixed 400-particle configuration | `tests/stdlib/molecular/test_lj_oracle.sio` | `oracles/lj_config_oracle.cpp`, long double, written independently |
| Liquid and vapour energy and pressure, vapour density at the saturation activity | `examples/molecular/lj_nist_parity.sio` | NIST Lennard-Jones benchmark tables, T* = 0.85, cutoff 3 with tail corrections |
| Widom insertion: dilute gas, and two system sizes at the saturated-vapour density | `examples/molecular/lj_widom_finite_size.sio` | `oracles/lj_b2_oracle.cpp` (second virial coefficient); NIST saturation activity with two finite-size terms |

The two tests under `tests/` pass on Madaros and on lean_single. The NIST driver states its predictions and its pass rule in its header; a second driver, `examples/molecular/lj_widom_finite_size.sio`, covers Widom insertion. Measured outcomes of both are in `examples/molecular/LJ_NIST_PARITY.md`.

## What is not here

One site per particle, one species, a cubic box, an O(N) energy sum per trial move. `lj.sio` itself has no cell list, no Ewald sum, no rigid molecule, no host framework, no quantum correction and no molecular dynamics integrator (the host framework, the quantum correction and the Ewald sum live in `host_guest.sio` and `ewald.sio`). Measured cost on Madaros v0.80.0: about 80 ns per pair distance, so a 500-particle liquid sweep takes about 40 ms.

## molecular::brine

`brine.sio` — a one-site dissolved gas (Buch H2) in recorded frames of an aqueous electrolyte (TIP4P/2005 with Madrid-2019, Madrid-2019-Extended and Blazquez–Bourg–Vega 2024 ions), read from GRO files.

- Frame reader with fail-closed checks: unknown atom names, incomplete waters, non-cubic box, truncated frames.
- Widom insertion with the isobaric weight V e^{-beta U}, Lorentz–Berthelot solute cross terms, rc = 10 A plus the uniform-density tail per site type.
- The insertion cost split by species added last (water, chloride, cation), and all sums binned by distance to the nearest cation.
- Cation–O_w and cation–Cl pair counts.

The driver `examples/molecular/brine_widom.sio` prints the format of the project's C++ program, so the same aggregators give mu_ex, the Sechenov coefficient and the per-species split from either.

| Check | File | Reference |
|---|---|---|
| One frame, exact sums and pair counts | `tests/stdlib/molecular/test_brine_oracle.sio` | `oracles/brine_widom_oracle.cpp`, long double, same random points |
| k_s(CaCl2), mu_ex(water), per-species split on four replicas each | `examples/molecular/brine_widom.sio` | the project's C++ program on the same frames; outcomes in `examples/molecular/BRINE_PARITY.md` |

## molecular::forcefield

`forcefield.sio` — the Lennard-Jones parameters of TIP4P/2005 water, the Madrid-2019 ions, the Madrid-2019-Extended ions (Rb, Cs), Sr and Ba (Blazquez, Bourg and Vega 2024) and one-site H2 (Buch). Each pair comes with its source and with how it was obtained: a published diagonal, a fitted pair published explicitly, Lorentz–Berthelot declared by the source model (H2 with every site; Rb and Cs with the Madrid-2019 cations), or Lorentz–Berthelot accepted by the caller for a pair no source fixes. Without that acceptance such a pair is refused, never mixed silently, and accepting the rule never overrides a fitted pair. `molecular::brine` takes its solute parameters from here.

| Check | File | Reference |
|---|---|---|
| Every diagonal and fitted pair, value for value; the H2 rows within the documented 8.1265e-6 rounding of the topology | `tests/stdlib/molecular/test_forcefield_itp.sio` | the GROMACS topology of the project's runs P15-P16 (sha256 00ee57433f22...; the P14 topology predates the Rb and Cs rows) |
| Refusals (Sr-Na, Ba-Rb, Sr-Li), the declared rule (Rb-Na; Mg-Ca; Na-Ca checked in a mixture; Sr-Ba to the printed digits), the caller's acceptance, no override of a fitted pair | `tests/stdlib/molecular/test_forcefield_refusal.sio` | the source tables named in the module header |

Zeron, Abascal and Vega 2019 (Tables III-IV) declare Lorentz-Berthelot for every pair of Madrid-2019 cations and mark the pairs with Na as checked in a mixture (how = 5); Blazquez, Bourg and Vega 2024 (Table I) declare it for Sr-Ba. No table fixes Sr or Ba with the other cations: those pairs are refused.

## forcefield_typed (layer 4)

`molecular::forcefield_typed` gives one struct and constructor per pair that a
source fixes (64 of 78 unordered pairs). The 14 pairs no source fixes (Sr or Ba
with Li, Na, K, Mg, Ca, Rb, Cs) have no type, so asking for one does not
compile. Values are read from `ff_pair`, never copied. The file is generated.

## forcefield_models (one model, one declared set)

A typed pair is not enough: Na-Cl (Madrid-2019) and Sr-Cl (Blazquez, Bourg and
Vega 2024) both have a type, but no source validated Na and Sr in one system.
`molecular::forcefield_models` has one struct per set of site types that a
source validates jointly, and one method per pair inside the set. Every subset
of a declared set is valid; two sets do not combine. A program takes its pairs
from one model, so a model whose set does not contain a pair has no method for
it and the program does not compile.

| Model | Set | Declared by |
|---|---|---|
| `model_madrid2019()` | Ow, Na, Ca, Mg, Cl, Li, K | Zeron, Abascal and Vega 2019 (with TIP4P/2005) |
| `model_madrid2019_ext()` | the above + Rb, Cs | Blazquez, Conde, Abascal and Vega 2022 |
| `model_srba2024()` | Ow, Cl, Sr, Ba | Blazquez, Bourg and Vega 2024 |
| `..._h2()` | each of the above + one-site H2 | this project's convention (h2-salmoura-v1); `h2_by_project()` is true |

| Check | File | Reference |
|---|---|---|
| 28, 45, 10, 36, 55, 15 methods; their union is exactly the 64 sourced pairs | `oracles/forcefield_models.txt` (sha256 in `.sha256`) | `oracles/twin_models.cpp`, written from the set list; `oracles/forcefield_pairs.txt` |
| Values through a model equal `ff_pair` | `tests/run-pass/forcefield_model_pairs_match_table.sio` | `molecular::forcefield` |
| Na-Cl in SrBa2024 and Cl-Rb in Madrid-2019 do not compile | `tests/compile-fail/forcefield_model_srba2024_has_no_na_cl.sio`, `..._madrid2019_has_no_cl_rb.sio` | model-specific refusals: the same method exists on another model, called in the run-pass test (`na_cl` on Madrid-2019, `cl_rb` on Madrid2019Ext) |
| Na-Sr in Madrid-2019 does not compile | `tests/compile-fail/forcefield_model_madrid2019_has_no_na_sr.sio` | globally unsourced: no model has `na_sr` and `forcefield_typed` has no Na-Sr type, so there is no positive control; the refusal rests on the set list and the twin |
| A model cannot be built with a provenance of the caller's choosing | `tests/compile-fail/forcefield_model_provenance_cannot_be_forged.sio` | the only field is private (E259); `paper()` and `h2_by_project()` are constants of each type, checked for all six models in the run-pass test |

Limit: two models can still be built and their pairs mixed in one hand-written
energy function. The check belongs in a typed effect scope for one model; this
module is the constructor-level step. The file is generated by
`scripts/molecular/gen_forcefield_models.sio`.
