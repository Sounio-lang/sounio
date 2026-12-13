<!-- docs:meta
topic_id: repo.docs.gpu.receipts.2026-12-12-pireus-l4-fine-gain-38331
authority: repo_only
audience: users
last_validated: 2026-12-12
validated_by: slurm-38331
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.gpu.receipts.2026-12-12-pireus-l4-fine-gain-38331
-->

# PIREUS L4 Fine-Gain Cross-Shear Sweep Receipt (0%–25% in B, Slurm 38331)

NVIDIA L4 (`sm_89`) verification receipt for the fine cross-shear gain sweep in `B` ($k \in \{0, 1, \dots, 8\}$, i.e., $k/32 \in [0\%, 25\%]$) with full-gain chiral reference `D_shear` ($k = 32$, $100\%$), over the same 32 centered-stimulus SplitMix64 streams (`seed = 0..31`) as Slurm jobs `37964` and `37986`, recorded in Slurm job **38331** (`L4_FINE_GAIN_PASS`).

## 1. Claim and Scope

- **OBSERVED:**
  - **Exact integer quantization deadband at `k = 1` (`3.125%`, `B_gain1`):** Because $|r_0 r_j| = |(a_0 \bmod 256)(a_j \bmod 256)| \le 255^2 = 65,025 < 65,536$, every cross-shear increment at $k = 1$ rounds identically to zero (`active_fraction = 0.0`, `0/32` active streams across all horizons), and all `128/128` final states of `B_gain1` (`4` horizons × `32` streams) are identical to `B_no_shear` ($k = 0$).
  - **Activation threshold at `k = 2` (`6.250%`, `B_gain2`):** $k = 2$ is the smallest positive integer gain admitting nonzero cross-shear ($|d| \ge 2 \iff |r_0 r_j| \ge 32,768$). At $k = 2$, cross-shear is active in `21/32` streams at $T = 10^3$ and `32/32` streams for $T \ge 10^4$ (`14.848166%` of steps at $T = 10^6$), raising the OLS dispersion exponent over $T \in \{10^4, 10^5, 10^6\}$ from `0.531956` (`95%` CI `[0.494936, 0.571201]`) at $k = 0$ to **`0.829929`** (`95%` CI `[0.784397, 0.865977]`) in 4D (`0.842174`, `[0.726723, 0.905866]` in `stationary_B`).
  - **Ballistic regime onset by `k = 4` (`12.500%`, `B_gain4`):** With `39.808241%` active steps at $T = 10^6$, the centered dispersion projected onto `B`'s rank-2 stationary subspace reaches $\alpha_{\mathrm{proj}} =$ **`1.000037`** (`95%` CI `[0.949192, 1.053432]`, local slopes `1.006487` and `0.993587`) and $\alpha_{4\mathrm{D}} =$ **`0.957120`** (`95%` CI `[0.916857, 0.990670]`). Across $k = 4..8$ (`12.5%`–`25.0%`), $\alpha_{\mathrm{proj}}$ stays between `0.997347` and `1.007815` and $\alpha_{4\mathrm{D}}$ stays between `0.957120` and `0.977038`.
  - **Full-gain chiral reference `D_shear` (`k = 32`, `100%`):** Active on `85.167538%` of steps across `32/32` streams at $T = 10^6$, yet retains diffusive scaling $\alpha_{4\mathrm{D}} = 0.516206$ (`[0.487914, 0.544935]`) and $\alpha_{\mathrm{proj}} = 0.509635$ (`[0.452572, 0.561459]`) over $T \in [10^4, 10^6]$.
  - **Parity and reversibility:** `1,280 / 1,280` endpoints (`10` cases × `4` horizons × `32` streams) match bit-for-bit between `NVIDIA L4` and CPU, `1,280 / 1,280` GPU `lift_rev` runs recover the exact initial state `[-9, 2, -6, 5, 5, 0]`, `0` readout leaks, and `0` parity violations (`L4_FINE_GAIN_PASS`).
- **NOT ESTABLISHED:**
  - Any scaling exponent, crossover, or asymptotic law **outside the measured fit window $T \in [10^4, 10^6]$** (no extrapolation to $T > 10^6$ or $T \to \infty$ is claimed).
  - Intermediate integer gains $k \in \{9, \dots, 31\}$ in `B` within job `38331` (full gain $k = 32$ in `B` at $T = 10^6$ is recorded in job `37964`).
  - Behavior under non-centered stimuli or streams other than the 32 SplitMix64 streams (`seed = 0..31`).

---

## 2. Slurm Job Receipt & Artifact Manifest

| Slurm Job | Job Name | Partition / Node | Device | State / Exit | Window (Slurm) | Elapsed | MaxRSS | Pass Marker | Run Directory |
|---|---|---|---|---|---|---|---|---|---|
| `38331` | `pireus-fine-gain-l4` | `gpu-orangefs` / `gpuorangefs-r770-proxmox` | `NVIDIA L4` (`sm_89`, driver `595.71.05`, CUDA `13020`) | `COMPLETED` `0:0` | `2026-12-13T00:47:57` .. `00:48:18` | `00:00:21` | `50904K` | `L4_FINE_GAIN_PASS` | `/tmp/pireus-fine-gain-l4.Knbsf8/` |

- **Primary source artifacts:** `/tmp/pireus-fine-gain-l4.Knbsf8/result.json` and `/tmp/pireus-fine-gain-l4.Knbsf8/run.log`.
- **Cross-job lineage:** `previous-l4.json` (`c83ba75d...`) is byte-identical to job `37964`'s `result.json`, and `v1.ptx`, `v3.ptx`, `v5.ptx`, `centered.c`, `emit_ptx.py`, `run_l4.py`, and `worker.sh` share identical SHA-256 digests with jobs `37964` / `37986`.

### Complete SHA-256 Manifest (`/tmp/pireus-fine-gain-l4.Knbsf8/`, 43 Files)

| Artifact | SHA-256 | Role |
|---|---|---|
| `centered.c` | `a6eea93e8928b07124087443a1c3a28d18f3a8aca7b8fef01fe1a2255504fe71` | Base C reference implementation (`k=32`) |
| `emit_ptx.py` | `98efb4fa9af4a0f81099af55292c8d2dcd3631562c994cd42377d726a94f81ab` | Base PTX emitter (`sm_89`) |
| `gain0.c` | `869b6794435346a2b569f74fb5d893f7bf45fe0afecb345bbf03ca0f4c631b70` | CPU reference twin (`k=0`) |
| `gain0.so` | `c7a9ae208a28e46b4536d5c3df63ff671bf12789f680f023f530b08636924232` | Compiled CPU shared library (`k=0`) |
| `gain1.c` | `edddc76f1007ad28040cbbf6075007fad395ae71437863d6f777175a213522a8` | CPU reference twin (`k=1`) |
| `gain1.ptx` | `5d4a7699ca3049560430b90a3551c8b8d3eaab603e28352f91b34cdbd2973ffa` | `B` cross-shear PTX (`k=1`) |
| `gain1.so` | `e237b8bd7a00126cdc442e68066fa6b2b14b7234e35c7ef7c392d0a8b1eed081` | Compiled CPU shared library (`k=1`) |
| `gain2.c` | `d872d1b68be4636cfc985e332492e03669647b4e59c86f4aaa4b5ac0f6897110` | CPU reference twin (`k=2`) |
| `gain2.ptx` | `5b1ef11c3abfafba99baf11a503fc814d2ccf9c4fee53250993ae6838bbb362d` | `B` cross-shear PTX (`k=2`) |
| `gain2.so` | `8549b91853807b99689e6a94cd6d3d04532627546a9274853ebe5204fd3a9306` | Compiled CPU shared library (`k=2`) |
| `gain3.c` | `47cf23e80494e4372c0629e7fe2a083488e69fa8e455bb0c6a6f775271025e2b` | CPU reference twin (`k=3`) |
| `gain3.ptx` | `be9664babb310901994da7a54b3e0c6fce835a2666e1524b9e4d567c89f469ab` | `B` cross-shear PTX (`k=3`) |
| `gain3.so` | `4a80bb0f8ab42bb07422f117481b19135f782665b5e63ff1e9e011dee1f6122b` | Compiled CPU shared library (`k=3`) |
| `gain32.c` | `dc8301a88294510ae58b88bfe550e2b544552ee2190dbcba5aa2d930e61f49b6` | CPU reference twin (`k=32`) |
| `gain32.so` | `e805e0f98075190216c64e116dd6d1959d16bdc065e31c20b711c379ddef6883` | Compiled CPU shared library (`k=32`) |
| `gain4.c` | `61029061be362b5c6ab78dffa53a060c55608ed0ceaa96eb1ecb59bbdad7afe2` | CPU reference twin (`k=4`) |
| `gain4.ptx` | `cb4248740d6703486bf50ec3528bbaa6610d910865a7013686700bbd0abeb0af` | `B` cross-shear PTX (`k=4`) |
| `gain4.so` | `895d1c48923e71a28c72d86ae7a4826d2ee19dc55e37ac3f12a4eac0ec43b425` | Compiled CPU shared library (`k=4`) |
| `gain5.c` | `8091a644c05842a84f43c8aa4a816702226c6b8e44f8c268d06d6d6abfeaa46b` | CPU reference twin (`k=5`) |
| `gain5.ptx` | `9dc397664b03bf26465ca2a5925e7765d84a392c42bfcc2520e01da52dca5a03` | `B` cross-shear PTX (`k=5`) |
| `gain5.so` | `5e52e789e72f07138c9617f021f7bf72b44d207a9b48975957b1a7aec6e882eb` | Compiled CPU shared library (`k=5`) |
| `gain6.c` | `93c02251bd45077212782a0366f94eddae7b009eefd7d186da3df914e88812c4` | CPU reference twin (`k=6`) |
| `gain6.ptx` | `0c145a36aafb22ff9476fd11bce78405c7ad7e4f321691e3fc1c40ce29aee834` | `B` cross-shear PTX (`k=6`) |
| `gain6.so` | `1afae55a973aa0681288f5bc2ce0fe605a310c37f546e11ebdbefd8302c314c0` | Compiled CPU shared library (`k=6`) |
| `gain7.c` | `5e89d19dc0fe3bd34ece94da5d67843f1b5f57f3572dacdb615e35ba3a698e12` | CPU reference twin (`k=7`) |
| `gain7.ptx` | `cb800f36d10f64f8aecb17eb308eb1011fce01b33b171c2da8c73520efff36ef` | `B` cross-shear PTX (`k=7`) |
| `gain7.so` | `af1b1a0d3adef4944238de479b7c7df754657ca43b4245842b5ad5ee47364092` | Compiled CPU shared library (`k=7`) |
| `gain8.c` | `3eaece8339a867b458ea8c45c7389f96826c9b70f3395de43a959ca022dd21c4` | CPU reference twin (`k=8`) |
| `gain8.ptx` | `8d1be31f6badc72248259d9b2beb25edebab9ca0f474725100e68d9ef2bb40fb` | `B` cross-shear PTX (`k=8`) |
| `gain8.so` | `558b08c8d109e1724aa15c11b99dac7249372e5cfb38dbbd617fc4f4262cd9b4` | Compiled CPU shared library (`k=8`) |
| `payload.tgz` | `4e2fa7f10a44e0b79e0aa07aed5a3cf3b521ae591591dcd5df6070fe0384026d` | Worker archive sent to L4 node |
| `prepare.py` | `fab7c74052b393b4d0611fa0cbcc28fb1f83f89c9070481bc1e4a7f46e6f4cad` | Generates `gain{0..8,32}.{c,so}` and patched `gain{1..8}.ptx` |
| `previous-l4.json` | `c83ba75d3cc59a2e027b364c80a0e79509168c2e1e56031005fe79a9f688efaa` | Job `37964` `result.json` for $T=10^6$ cross-check |
| `result.json` | `249e088996fc191fc7ea5ecedd460c253be68a34867a0de366520ffa10d89ca9` | Consolidated summary + 1,280 endpoints + CPU metrics |
| `run.log` | `b92b8dce6d45d7ed9a6d0868fabe1854f94699eacd8bc3b2b297cda0f66734fb` | Raw L4 job stdout (`GPU_JOB=38331` .. `L4_FINE_GAIN_PASS`) |
| `run_l4.py` | `affb42c4957488ef734847f4394bfc5915fd22db7cd2eaf16dfe4d1bfec19099` | CUDA Driver API wrapper (`libcuda.so.1`) |
| `runner.py` | `04eb0436802159dc2cb5e05aba78710b68ec2f2050c1827888db25484343b239` | L4 + CPU execution, bit-exact parity, and reversal verifier |
| `runner_types.py` | `99d721bb94cc0850d295eff3a0e786514ede5916e2d81f26c5050e0f35df1dc8` | ctypes `Report` struct definition |
| `summarize.py` | `0b5e4c96b593f3a905e5017c85697777706f27e69c553ef9d85c140def1e0f73` | Computes 4D/projected dispersions, OLS slopes, and 10k bootstrap CIs |
| `v1.ptx` | `ef0573abb3c9a996079bb9518fe2473b51f960c0da81f4c2bea85581de8bb789` | `B_shear` reference PTX (`k=32`, base template for `gain{1..8}.ptx`) |
| `v3.ptx` | `313956024d4a548ef563c3a731208dbd14de392bafa5b8b3ab99f44a1375b8d0` | `D_shear` PTX (`k=32`) |
| `v5.ptx` | `0db74014c57dd78c7c8338de6d3af4eb97d72e802b2f1c7ce47de7b34d4af802` | `B_no_shear` PTX (`k=0`) |
| `worker.sh` | `01e594bdde9b41f8d9d1459cf27625cd577fd244795ed22cf7b30add194eb98b` | Slurm L4 worker entrypoint |

---

## 3. Exact Integer Cross-Shear Quantization Threshold in `B`

In both the CPU reference (`centered.c` / `prepare.py`) and the `sm_89` PTX kernels (`gain{1..8}.ptx`), the cross-shear step computes the signed 256-modular residues of the active channels:

$$r_0 = a_0 \bmod 256 \in [-255, 255], \qquad r_j = a_j \bmod 256 \in [-255, 255]$$

where $j \in \{1, 2\}$ alternates with step parity ($t$ even $\implies j=1$, $t$ odd $\implies j=2$). For integer gain parameter $k \in \{0, 1, \dots, 32\}$ (representing fractional gain $g = k / 32$), the quantized integer cross-shear increment added to $a_{3-j}$ is:

$$d_k(a_0, a_j) = \operatorname{sgn}(r_0 r_j) \cdot 2 \left\lfloor \frac{|r_0 r_j| \cdot k + 65,536}{131,072} \right\rfloor$$

with `rnd(x, k)` dividing by $2^{17} = 131,072$ (round-to-nearest integer, half-ties rounded away from zero, doubled to preserve even/odd parity).

1. **Exact zero deadband for $k = 1$ (`3.125%`, `B_gain1`):**
   Because $|r_0| \le 255$ and $|r_j| \le 255$, the maximum possible residue product is:
   $$|r_0 r_j|_{\max} = 255^2 = 65,025 < 65,536 = 2^{16}$$
   Consequently, at $k = 1$:
   $$|r_0 r_j| \cdot 1 + 65,536 \le 65,025 + 65,536 = 130,561 < 131,072 \implies \left\lfloor \frac{|r_0 r_j| + 65,536}{131,072} \right\rfloor = 0 \implies d_1(a_0, a_j) \equiv 0$$
   Every step rounds identically to zero, explaining why `B_gain1` exhibits `active_fraction = 0.0` (`0/32` streams) and reproduces `B_no_shear` (`k = 0`) identically across all `128` endpoints (`4` horizons × `32` streams).

2. **First active integer gain at $k = 2$ (`6.250%`, `B_gain2`):**
   A nonzero increment $|d_k| \ge 2$ occurs if and only if $|r_0 r_j| \cdot k + 65,536 \ge 131,072 \iff |r_0 r_j| \ge \lceil 65,536 / k \rceil$:
   - At $k = 2$: $|r_0 r_j| \ge 32,768 \le 65,025$, which is achievable whenever $|r_0|, |r_j|$ lie in the upper residue region (e.g., $|r_0| = |r_j| \ge 182$). Thus $k = 2$ (`6.25%`) is the **exact minimum positive integer gain** that admits nonzero cross-shear ($d_2 \in \{-2, 0, +2\}$ since $2 \cdot 65,025 + 65,536 = 195,586 < 2 \cdot 131,072$).
   - Empirically in job `38331`, `B_gain2` fires on `14.848166%` of steps at $T = 10^6$ (`32/32` streams active for $T \ge 10^4$, `21/32` at $T = 10^3$).

---

## 4. Dispersion Exponents ($T \in \{10^4, 10^5, 10^6\}$) & Multi-Horizon Dispersions

### Definitions (`summarize.py`)
- **Centered endpoint RMS dispersion:** $D_{\text{end}}(T) = \sqrt{\frac{1}{32}\sum_{s=0}^{31} \|P(a_s(T) - \bar{a}(T))\|_2^2}$, evaluated with $P = I_4$ (`full` 4D) and with the symmetric idempotent rank-2 stationary projector of `B` (`stationary_B`, $\operatorname{tr}(P_B) = 2$):
  $$P_B = \frac{1}{3201}\begin{pmatrix} 1849 & -182 & 182 & 1560 \\ -182 & 1576 & -1576 & 210 \\ 182 & -1576 & 1576 & -210 \\ 1560 & 210 & -210 & 1401 \end{pmatrix}$$
- **Fit window & estimator:** OLS slope across the three equally log-spaced horizons $T \in \{10^4, 10^5, 10^6\}$, $\alpha = \frac{1}{2}(\log_{10} D_{\text{end}}(10^6) - \log_{10} D_{\text{end}}(10^4))$. Horizon $T = 10^3$ is measured and reported for context but excluded from the fit.
- **Bootstrap 95% CIs:** `10,000` paired resamples of the 32 streams (`np.random.default_rng(38331)`), reported at `[2.5%, 97.5%]`.
- **Projected shear diagnostic (`B` only):** cumulative per-stream shear sums (`shear_sum[0]` even, `shear_sum[1]` odd) mapped via `shear_columns = [[182, -1576, 1576, -210], [1370, 800, -800, 1374]] / 3201`.

### Table 4.1 — Exponents (`10⁴–10⁶`), 95% Bootstrap CIs, and Activity Across All 10 Cases

| Case | Variant / Gain `k` | `k/32` (%) | Active Steps @ $10^6$ | Active Streams (`10³/10⁴/10⁵/10⁶`) | Trajectory RMS Median @ $10^6$ | 4D Exponent $\alpha$ (`10⁴–10⁶`) | 4D 95% CI | 4D Local Slopes (`10⁴→10⁵` / `10⁵→10⁶`) | `stationary_B` Exponent $\alpha$ (`10⁴–10⁶`) | `stationary_B` 95% CI | `stationary_B` Local Slopes (`10⁴→10⁵` / `10⁵→10⁶`) |
|---|---|---:|---:|---|---:|---:|---|---:|---:|---|---:|
| `B_no_shear` | B, `k=0` | `0.000%` | `0.0000%` | `0/0/0/0` | `6238.749876` | `0.531956` | `[0.494936, 0.571201]` | `0.515570` / `0.548343` | `0.548383` | `[0.492200, 0.609804]` | `0.570185` / `0.526581` |
| `B_gain1` | B, `k=1` | `3.125%` | `0.0000%` | `0/0/0/0` | `6238.749876` | `0.531956` | `[0.494936, 0.571201]` | `0.515570` / `0.548343` | `0.548383` | `[0.492200, 0.609804]` | `0.570185` / `0.526581` |
| `B_gain2` | B, `k=2` | `6.250%` | `14.8482%` | `21/32/32/32` | `26568.944231` | `0.829929` | `[0.784397, 0.865977]` | `0.729747` / `0.930112` | `0.842174` | `[0.726723, 0.905866]` | `0.697820` / `0.986528` |
| `B_gain3` | B, `k=3` | `9.375%` | `29.4657%` | `27/32/32/32` | `45744.225232` | `0.903817` | `[0.860382, 0.939365]` | `0.850890` / `0.956745` | `0.922359` | `[0.832304, 0.971246]` | `0.842726` / `1.001991` |
| `B_gain4` | B, `k=4` | `12.500%` | `39.8082%` | `29/32/32/32` | `66283.423459` | `0.957120` | `[0.916857, 0.990670]` | `0.948195` / `0.966046` | `1.000037` | `[0.949192, 1.053432]` | `1.006487` / `0.993587` |
| `B_gain5` | B, `k=5` | `15.625%` | `47.3064%` | `31/32/32/32` | `84834.473005` | `0.970213` | `[0.939261, 0.997555]` | `0.953768` / `0.986659` | `0.997347` | `[0.955628, 1.031507]` | `1.004309` / `0.990385` |
| `B_gain6` | B, `k=6` | `18.750%` | `52.9433%` | `32/32/32/32` | `102520.860806` | `0.977038` | `[0.947063, 1.000946]` | `0.973855` / `0.980222` | `1.007815` | `[0.973219, 1.035343]` | `1.023671` / `0.991959` |
| `B_gain7` | B, `k=7` | `21.875%` | `57.4117%` | `32/32/32/32` | `118340.344561` | `0.973783` | `[0.945116, 0.995184]` | `0.961147` / `0.986419` | `1.002088` | `[0.965618, 1.021757]` | `1.006983` / `0.997193` |
| `B_gain8` | B, `k=8` | `25.000%` | `60.9755%` | `32/32/32/32` | `136471.831624` | `0.971821` | `[0.940162, 0.993668]` | `0.954185` / `0.989457` | `0.997931` | `[0.576471, 1.018435]` | `0.999654` / `0.996208` |
| `D_shear` | D (ref), `k=32` | `100.000%` | `85.1675%` | `32/32/32/32` | `8176.959151` | `0.516206` | `[0.487914, 0.544935]` | `0.531998` / `0.500415` | `0.509635` | `[0.452572, 0.561459]` | `0.503651` / `0.515619` |

### Table 4.2 — Centered Endpoint RMS Dispersions Across Measured Horizons (`T = 10³ .. 10⁶`)

| Case | `full` 4D ($10^3$) | `full` 4D ($10^4$) | `full` 4D ($10^5$) | `full` 4D ($10^6$) | `stationary_B` ($10^3$) | `stationary_B` ($10^4$) | `stationary_B` ($10^5$) | `stationary_B` ($10^6$) | `projected_shear` Disp ($10^6$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B_no_shear` | `291.023926` | `876.619780` | `2873.302893` | `10156.029302` | `233.897544` | `602.479189` | `2239.374676` | `7528.479628` | `0.000000` |
| `B_gain1` | `291.023926` | `876.619780` | `2873.302893` | `10156.029302` | `233.897544` | `602.479189` | `2239.374676` | `7528.479628` | `0.000000` |
| `B_gain2` | `289.007049` | `1201.612896` | `6449.282185` | `54906.396377` | `232.069855` | `840.240052` | `4190.092738` | `40621.090057` | `38630.878304` |
| `B_gain3` | `299.023626` | `1617.197622` | `11472.357276` | `103847.831238` | `238.625557` | `1161.451187` | `8085.877431` | `81230.291201` | `80040.024056` |
| `B_gain4` | `319.801843` | `1949.934085` | `17306.717381` | `160051.739642` | `252.461492` | `1354.190007` | `13745.697380` | `135442.285558` | `134347.915480` |
| `B_gain5` | `340.837302` | `2278.801481` | `20486.809326` | `198670.255226` | `267.720253` | `1571.601231` | `15872.719627` | `155251.557733` | `154509.790063` |
| `B_gain6` | `370.818052` | `2676.621274` | `25202.406471` | `240804.026709` | `283.103230` | `1836.303429` | `19391.669647` | `190359.183163` | `189589.361145` |
| `B_gain7` | `436.796676` | `3105.722693` | `28399.411780` | `275250.470749` | `329.707230` | `2041.239998` | `20743.252307` | `206096.166194` | `204834.793861` |
| `B_gain8` | `467.447098` | `3330.714596` | `29972.446330` | `292536.183302` | `335.553181` | `2127.388574` | `21256.950949` | `210721.631631` | `208365.327964` |
| `D_shear` | `259.831879` | `1173.996799` | `3996.364710` | `12649.683087` | `189.542448` | `812.648000` | `2591.515006` | `8495.187660` | N/A (`D_shear`) |

**Scale interpretation (restricted strictly to the measured interval $T \in [10^4, 10^6]$):** In `B`, cross-shear is identically inactive at $k = 1$ (`3.125%`) due to integer quantization (`255² < 65,536`), yielding the same diffusive exponent as $k = 0$ ($\alpha_{4\mathrm{D}} = 0.531956$, $\alpha_{\mathrm{proj}} = 0.548383$). Immediately above the quantization threshold at $k = 2$ (`6.250%`, `14.8482%` active steps), the measured exponent jumps to $\alpha_{4\mathrm{D}} = 0.829929$ (`95%` CI `[0.784397, 0.865977]`) and $\alpha_{\mathrm{proj}} = 0.842174$ (`[0.726723, 0.905866]`). By $k = 4$ (`12.500%`), `stationary_B` dispersion scales linearly with horizon ($\alpha_{\mathrm{proj}} = 1.000037$, `[0.949192, 1.053432]`, $\alpha_{4\mathrm{D}} = 0.957120$), remaining near $1.00$ in `stationary_B` (`0.997347`–`1.007815`) through $k = 8$ (`25.000%`). By contrast, `D_shear` at full gain ($k = 32$, `100%`, `85.1675%` active steps) remains compatible with $\sqrt{T}$ scaling ($\alpha_{4\mathrm{D}} = 0.516206$, $\alpha_{\mathrm{proj}} = 0.509635$). All scaling statements apply solely to $T \in [10^4, 10^6]$.

---

## 5. Paired 32-Stream SplitMix64 Panel (`seed = 0..31`, $T = 10^6$)

All 10 cases share the identical initial state `[-9, 2, -6, 5, 5, 0]`, the identical 32 SplitMix64 streams (`seed = 0..31`, centered $\mathbb{E}[\eta_t] = 0$), and the identical final protected drive coordinate `b0` at every horizon.

| Seed | `B_no_shear` / `B_gain1` RMS | `B_gain2` (`6.25%`) RMS (Act %) | `B_gain4` (`12.5%`) RMS (Act %) | `B_gain8` (`25%`) RMS (Act %) | `D_shear` (`100%`) RMS (Act %) | `B_gain2` Final `a[0..3]` | `B_gain4` Final `a[0..3]` | Shared `b0` |
|---:|---:|---:|---:|---:|---|---|---|---|
| `0` | `5961.397` | `53261.689` (`15.02%`) | `45555.623` (`39.80%`) | `120139.625` (`60.97%`) | `8762.886` (`85.38%`) | `[-61891, 31928, -34926, -53029]` | `[35119, 48966, 59190, -13937]` | `1008617` |
| `1` | `8703.510` | `25686.729` (`14.78%`) | `173521.971` (`39.96%`) | `380789.510` (`61.08%`) | `10306.832` (`85.36%`) | `[29227, -1012, -8070, -24671]` | `[-209193, 104106, -111022, -158697]` | `990679` |
| `2` | `8743.912` | `9620.142` (`14.63%`) | `39590.312` (`39.76%`) | `118476.680` (`61.01%`) | `5346.977` (`85.21%`) | `[741, -8088, 8418, -2953]` | `[27525, -37882, -39116, -16961]` | `997781` |
| `3` | `5160.464` | `29887.277` (`14.89%`) | `66248.939` (`39.90%`) | `138246.966` (`60.99%`) | `6247.934` (`84.94%`) | `[-18851, -25200, -12096, 42735]` | `[67043, -62162, -59030, -34939]` | `1002101` |
| `4` | `4629.185` | `27407.913` (`14.65%`) | `61265.725` (`39.71%`) | `133722.068` (`61.02%`) | `6464.038` (`85.10%`) | `[-17941, -28448, -17198, 30233]` | `[76431, 26976, 23128, -62055]` | `1001291` |
| `5` | `4131.046` | `30667.273` (`14.92%`) | `67913.521` (`39.81%`) | `143483.715` (`60.95%`) | `13269.916` (`85.28%`) | `[-22031, 202, 20754, 38487]` | `[40155, 64956, 83862, -13869]` | `998529` |
| `6` | `4376.930` | `18478.042` (`14.70%`) | `173571.804` (`39.91%`) | `126962.363` (`60.96%`) | `9668.800` (`85.09%`) | `[7601, -18912, -20102, -3279]` | `[-212183, 110090, -103178, -155017]` | `997257` |
| `7` | `7078.742` | `29726.167` (`14.93%`) | `66046.817` (`39.72%`) | `135107.475` (`60.89%`) | `5507.124` (`85.10%`) | `[17269, 24878, 36522, -5669]` | `[86649, 14976, 21288, -67097]` | `1002943` |
| `8` | `6953.170` | `29037.033` (`14.52%`) | `60004.598` (`39.67%`) | `128016.867` (`60.94%`) | `5320.482` (`85.17%`) | `[41315, 7014, 942, -26101]` | `[78283, -37588, -44494, -49703]` | `993599` |
| `9` | `6274.912` | `33606.580` (`15.02%`) | `76039.201` (`39.81%`) | `150054.230` (`60.92%`) | `11706.508` (`85.41%`) | `[30589, 32096, 35306, -10465]` | `[106899, 7574, 4178, -77269]` | `1002345` |
| `10` | `6202.587` | `31151.134` (`14.90%`) | `77840.465` (`39.89%`) | `156357.062` (`61.02%`) | `8659.974` (`85.25%`) | `[20657, 30164, 38858, -1795]` | `[78281, 62318, 69276, -46155]` | `1006031` |
| `11` | `6899.843` | `29399.127` (`14.91%`) | `77301.383` (`39.80%`) | `148496.455` (`60.90%`) | `7932.357` (`85.28%`) | `[13333, -33008, -26730, -7043]` | `[53959, 71372, 82916, -33127]` | `1001755` |
| `12` | `6328.584` | `14936.243` (`14.84%`) | `55577.380` (`39.77%`) | `131908.334` (`61.06%`) | `6449.465` (`85.17%`) | `[17183, 10576, 7404, -17993]` | `[55639, 47660, 49668, -41969]` | `1002227` |
| `13` | `5648.811` | `25612.760` (`14.80%`) | `66484.244` (`39.75%`) | `136823.968` (`60.97%`) | `4935.839` (`84.91%`) | `[43997, -890, -1368, -27239]` | `[34757, -86482, -71926, 2641]` | `1003475` |
| `14` | `10102.644` | `70620.084` (`15.14%`) | `184653.463` (`40.08%`) | `392848.459` (`61.06%`) | `7705.482` (`85.32%`) | `[-81931, 48702, -42140, -62443]` | `[-217533, 116226, -113500, -167427]` | `1000437` |
| `15` | `5606.987` | `63169.968` (`15.21%`) | `176117.326` (`40.13%`) | `383800.884` (`60.96%`) | `8421.561` (`85.06%`) | `[-79355, 43232, -43380, -57427]` | `[-212007, 110772, -112682, -165307]` | `1002581` |
| `16` | `3747.479` | `40543.626` (`14.85%`) | `52637.497` (`39.77%`) | `132662.898` (`60.86%`) | `6450.817` (`85.12%`) | `[-53367, 22744, -29112, -45077]` | `[23379, 57244, 72416, 2957]` | `1002315` |
| `17` | `6735.315` | `33630.996` (`14.92%`) | `76175.573` (`39.87%`) | `149717.006` (`60.91%`) | `10340.901` (`85.30%`) | `[37741, -15390, -10692, -31465]` | `[87497, 39778, 43008, -65689]` | `990161` |
| `18` | `7751.957` | `8804.069` (`14.66%`) | `50108.385` (`39.70%`) | `122863.498` (`60.92%`) | `5921.957` (`84.96%`) | `[2583, 1770, -3922, -227]` | `[8495, -63016, -53066, 10453]` | `1001229` |
| `19` | `6187.108` | `20075.603` (`14.95%`) | `55373.973` (`39.81%`) | `131537.339` (`61.02%`) | `7604.674` (`85.11%`) | `[-16969, -18176, -8810, 14509]` | `[68257, -8238, -8502, -62649]` | `997321` |
| `20` | `10046.290` | `25729.976` (`14.85%`) | `66415.056` (`39.79%`) | `144816.195` (`60.97%`) | `13386.157` (`85.36%`) | `[34587, 19132, 22478, -18277]` | `[88811, -40148, -34958, -60021]` | `990077` |
| `21` | `8633.813` | `32578.626` (`15.01%`) | `170315.532` (`39.92%`) | `141952.591` (`60.94%`) | `5213.198` (`85.12%`) | `[19881, 35998, 35774, 9393]` | `[-200957, 109966, -105056, -146901]` | `997593` |
| `22` | `8421.526` | `24805.895` (`14.84%`) | `173530.154` (`39.98%`) | `139918.599` (`60.92%`) | `9767.418` (`85.21%`) | `[-21533, -9724, 104, 30013]` | `[-212845, 103036, -106976, -156945]` | `1005425` |
| `23` | `8325.135` | `24124.738` (`14.66%`) | `66717.719` (`39.75%`) | `143444.231` (`60.87%`) | `9444.286` (`84.94%`) | `[19567, -18996, -16186, -17915]` | `[78007, -31254, -33434, -62407]` | `1002493` |
| `24` | `5354.085` | `16435.920` (`14.80%`) | `55004.449` (`39.77%`) | `129713.837` (`60.98%`) | `7138.572` (`85.23%`) | `[455, -14282, -18346, 6377]` | `[-5301, 56592, 67052, 35307]` | `1006147` |
| `25` | `4157.709` | `24605.373` (`14.87%`) | `65266.374` (`39.81%`) | `137795.631` (`61.08%`) | `10151.290` (`85.34%`) | `[-23093, -3392, 874, 29391]` | `[50765, -59638, -62580, -33109]` | `997199` |
| `26` | `5857.907` | `16460.503` (`14.68%`) | `44003.580` (`39.74%`) | `117539.085` (`61.03%`) | `11537.257` (`85.28%`) | `[2587, -26304, -20158, 6411]` | `[-23255, 34618, 55160, 50211]` | `1000499` |
| `27` | `6088.539` | `52081.887` (`14.98%`) | `171928.237` (`40.03%`) | `135370.928` (`61.02%`) | `7376.276` (`85.03%`) | `[-65855, 29150, -38026, -49217]` | `[-209131, 101566, -108454, -151873]` | `1001435` |
| `28` | `5606.060` | `21820.774` (`14.80%`) | `61670.398` (`39.73%`) | `134520.700` (`60.96%`) | `9536.721` (`84.92%`) | `[15049, 26858, 21642, -4867]` | `[-45753, -30610, -6366, 89345]` | `998617` |
| `29` | `8985.174` | `25638.047` (`14.72%`) | `58652.510` (`39.76%`) | `130284.504` (`60.98%`) | `14862.054` (`85.33%`) | `[30563, -2874, 790, -28453]` | `[-48453, -38462, -3312, 79817]` | `1006253` |
| `30` | `5668.441` | `28295.473` (`14.78%`) | `61085.502` (`39.25%`) | `136119.695` (`60.95%`) | `4916.016` (`84.97%`) | `[-3187, -28370, -27432, 12015]` | `[21841, -73948, -66280, 1961]` | `1001337` |
| `31` | `7296.576` | `20439.139` (`14.92%`) | `66317.908` (`39.74%`) | `138496.452` (`61.09%`) | `9516.778` (`85.11%`) | `[-11533, -23830, -7488, 15451]` | `[56823, 51256, 64564, -39889]` | `1013627` |

---

## 6. Bit-Exact Parity, Reversibility & Invariant Verification

| Verification Check | Observed Result (Job `38331`) |
|---|---|
| Forward CPU vs. L4 endpoint comparison | **`1,280 / 1,280`** final 6-word states (`10` cases × `4` horizons × `32` streams) bit-identical (`endpoint_matches = 1280`) |
| Exact GPU reversal (`lift_rev` $\to$ `[-9, 2, -6, 5, 5, 0]`) | **`1,280 / 1,280`** reversals recovered exact initial state (`initial_recoveries = 1280`) |
| Protected readout leak & integer parity | **`1,280 / 1,280`** CPU reference runs verified `leak == 0` and `parity == 0` |
| Deadband equivalence (`B_gain1` vs `B_no_shear`) | **`128 / 128`** endpoints (`4` horizons × `32` streams) and all `cpu_metrics` identical (`pos == 0`, `neg == 0`, `zero == steps`) |
| Cross-job consistency (`previous-l4.json` from `37964`) | **`64 / 64`** $T = 10^6$ endpoints (`B_no_shear`, `D_shear`) bit-identical to job `37964`; `v5.ptx` and `v3.ptx` SHA-256 verified |
| Slurm status & pass marker | Job `38331` `COMPLETED` `0:0` on `gpuorangefs-r770-proxmox` (`NVIDIA L4`), marker `L4_FINE_GAIN_PASS` present in `run.log` |
