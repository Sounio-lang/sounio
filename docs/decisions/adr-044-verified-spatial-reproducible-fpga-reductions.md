<!-- docs:meta
topic_id: repo.docs.decisions.adr-044-verified-spatial-reproducible-fpga-reductions
authority: repo_only
audience: users
last_validated: 2026-12-14
validated_by: adr044_spatial_reproducible_fpga_gate
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.decisions.adr-044-verified-spatial-reproducible-fpga-reductions
-->

# ADR-044: Verified Spatial Compilation of Reproducible Floating-Point Reductions (`E391..E394`)

- **Status:** **Accepted — Mechanized in Lean 4, Enforced in Madaros, Synthesized to Vitis HLS / Alveo U250 `.xclbin`, & Cross-Silicon Verified** (2026-12-14)
- **Authors / Deciders:** Demetrios Chiuratto Agourakis
- **Builds On / Enforces:**
  - `ADR-021` / `ADR-022` (FPGA backend oracle stack and Alveo U250 HLS emission)
  - `ADR-037` (deterministic `qlift_rn`, dual reversible FPGA emission `-t fpga-u250`)
  - `Det` (`formal/lean4/det/Det/Theorems.lean` deterministic floating-point calculus)

---

## 1. Context: The Tension Between `II = 1` Spatial Pipelining and Numerical Reproducibility

Combining a spatial temporal contract (`@pipeline(ii = 1)` at `@clock(mhz = 250)`) with a floating-point reproducibility contract (`@reproducible` / `@exact_rounded`) on hardware creates a fundamental contradiction for naive IEEE-754 arithmetic:

1. **Temporal Lower Bound (`II >= max(RecMII, ResMII)`):** At `250 MHz` on AMD/Xilinx Alveo U250 (`xcu250-figd2104-2L-e`), an IEEE-754 `f32` loop-carried accumulator (`acc += x[i]`) incurs an operator latency $L \approx 8$ cycles across dependence distance $d = 1$, forcing $\mathrm{RecMII} = \lceil 8/1 \rceil = 8$ and rendering `II = 1` physically impossible. Similarly, $4$ unpartitioned array reads on a dual-port BRAM force $\mathrm{ResMII} = \lceil 4/2 \rceil = 2$.
2. **Parallel Tree Non-Associativity:** Classical HLS workarounds (`L` interleaved partial sums `partial[i % L] += x[i]`) and GPU warp-tree reductions change parenthesization with pipeline depth `L`, block size `blockDim`, or unroll factor, violating IEEE-754 RNE associativity (`((2^24 + -2^24) + 1) + 1 = 2 != 0 = (2^24 + 1) + (-2^24 + 1)`).
3. **Resolving the Tension via Carry-Deferred 10-Limb Kulisch Superaccumulation:** Mapping each finite IEEE-754 Binary32 bit pattern cleanly into two adjacent radix-$2^{32}$ signed `i64` limbs (`c_lo = sh / 32`, `c_lo + 1`) turns intra-loop accumulation into completely partitioned, carry-deferred `64`-bit integer additions (`L = 1, d = 1 => RecMII = 1` at `250 MHz`) with associative/commutative monoid merge (`Kulisch10`) and a **single** round-to-nearest-even (`roundTiesToEven`) projection in the epilogue — delivering **0 bits / 0 ULP divergence** across `x86-64` CPU, NVIDIA GPUs (L4 / RTX 4000 Ada), and physical Alveo U250 hardware.

---

## 2. Compiler Rules Enforced Before Codegen & HLS Emission (`self-hosted/check/check.sio`, `main.sio`)

- **`E391`** (`requested initiation interval is infeasible due to loop-carried operator latency recurrence`): Refuses `@pipeline(ii = K)` whenever `K < RecMII = ceil(latency / distance)` for loop-carried `f32`/`f64`/`i64` recurrences at the declared `@clock(mhz = M)` (reporting `requested II`, `recurrence bound`, `resource bound`, `operator latency`, `dependence distance`, and `minimum feasible II`).
- **`E392`** (`requested initiation interval is infeasible due to memory bank port contention`): Refuses `@pipeline(ii = K)` whenever unpartitioned bank accesses per iteration (`accesses * unroll`) exceed `@memory_ports(ports = P)` so `K < ResMII = ceil(accesses * unroll / P)`.
- **`E393`** (`@reproducible reduction contains tree-dependent or cyclic-interleaved floating-point accumulation`): Refuses direct loop-carried `f32`/`f64` reductions and cyclic modulo-interleaved `partial[i % K] += ...` arrays under `@reproducible` / `@exact_rounded`.
- **`E394`** (`@exact_rounded reduction performs mid-loop double rounding or lossy compensated arithmetic`): Refuses calling `kulisch_f32_to_bits_rn` inside loops, finalizing the same accumulator multiple times, or lowering through lossy float casts / compensated shortcuts (`kahan_f32_add`, `twosum_f32`).

When compiling with `-t fpga-u250`, any source carrying spatial/numerical contract attributes runs full front-end typechecking + `E391..E394` verification before `fpga_emit_hls_spatial` emits Vitis HLS C++ with `#pragma STDC FP_CONTRACT OFF`, completely partitioned 10-limb MUX-add hardware (`#pragma HLS ARRAY_PARTITION complete dim=1`, `#pragma HLS UNROLL`), and `#pragma HLS PIPELINE II=K`.

---

## 3. Verification Artifacts

- **Lean 4 Core CI (`0 sorryAx`):** `formal/SCSpatialReproducibleFpga.lean` + `formal/AxiomReport.lean` (`15` headline theorems).
- **Stdlib Superaccumulator:** `stdlib/hardware/spatial_reproducible.sio` (`KulischF32Acc`).
- **Parser, Typechecker, Driver, & HLS Emitter:** `self-hosted/parser/{ast,items}.sio`, `self-hosted/check/check.sio`, `self-hosted/compiler/main.sio`, `self-hosted/compiler/codegen/hardware/fpga_emit.sio`, `docs/llm-guide/error-catalog.md`.
- **Witnesses & Gate:** `tests/compile-fail/adr044_e39{1..4}_*.sio`, `tests/run-pass/adr044_spatial_kulisch_reproducible.sio`, `examples/fpga/adr044_reproducible_kulisch_u250.sio`, `benchmarks/gpu/adr044_cross_silicon_reproducible_reduction.py`, `scripts/ci/adr044_spatial_reproducible_fpga_gate.sh`, `.github/workflows/adr044-spatial-reproducible-fpga.yml`.
