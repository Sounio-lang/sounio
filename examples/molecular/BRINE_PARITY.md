# molecular::brine — parity with the project's C++ programs

Measured 2026-11-26 on r770 (Madaros v0.80.0, the prebuilt in `bin/`). The rules below were written before the runs (project record h2-salmoura-v1, roadmap stdlib-molecular M0).

## 1. Exact parity on one frame

`tests/stdlib/molecular/test_brine_oracle.sio` against `stdlib/molecular/oracles/brine_widom_oracle.cpp` (long double, the same xorshift128+ insertion points): one production frame of 2 m NaCl (500 TIP4P/2005 waters, 18 Na, 18 Cl; `tests/fixtures/molecular/nacl2_frame.gro`), 4000 insertions, seed 20261126.

| quantity | rule | result |
|---|---|---|
| Lennard-Jones sites, box | equal | 536, 24.9454 A |
| sum V, sum V e^{-beta U}, repulsive-only sum, three per-species sums | 1e-10 relative | pass |
| cation-O_w and cation-Cl pair counts within 10 A | equal | 2451, 87 |

## 2. Statistical parity on full trajectories

`examples/molecular/brine_widom.sio` on the four water, four 2 m CaCl2, four 2 m MgCl2 and four 2 m NaCl replicas of the project's P9 runs (500 frames each, 20000 insertions per frame, seeds 6101-6116), against the C++ programs h2_shell3 (CaCl2, MgCl2) and h2_shell4 (NaCl) on the same frames with their own random numbers. Aggregated with the project's `ks_frames` and `agg_shell3`; errors are replica jackknife.

| quantity | Sounio | C++ | rule (2 combined sigma) |
|---|---|---|---|
| k_s(CaCl2), kg/mol | 0.1758 +- 0.0045 | 0.1757 +- 0.0044 | pass |
| k_s(MgCl2), kg/mol | 0.1175 +- 0.0041 | 0.1188 +- 0.0041 | pass |
| k_s(NaCl), kg/mol | 0.0778 +- 0.0045 | 0.0808 +- 0.0045 | pass |
| mu_ex(H2, water), kJ/mol, mean of 4 | 10.593 | 10.584 | pass |
| per-species cost in the 3.7-5 A shell, Sounio - C++: water / Cl / cation (kT) | 0.0021 +- 0.0155 / 0.0009 +- 0.0141 / -0.00002 +- 0.0003 | — | pass |
| first-shell structure (peak, CN1, Cl within 5 A) | 2.375 A, 7.376, 1.163 | identical | equal |

Cost: about 1650 s per replica of 10^7 insertions (536 sites per frame) on one core.
