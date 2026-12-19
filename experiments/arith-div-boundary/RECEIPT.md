# Binary32 division and square root hardware receipt

**ESTABLISHED, 2026-12-19 UTC.** Intel Xeon Gold 6240 DIVSS with FTZ+DAZ and NVIDIA GB10 div.rn.ftz.f32 produced signed zero on all 508 separating divisions. In each device's gradual mode, the same inputs produced the signed smallest normal. Each group of 508 contains 254 positive and 254 negative quotients. The representative row `div 00ffffff 40000000` returned `00000000` with flushing and `00800000` without. The two devices' entire result files were byte-identical within each mode.

Agent Codex, session model ID `gpt-6.2-astra`. Branch `wip/arith-div-boundary`. Pre-run prediction commit `5b3d154e59ac1b7844e8072f7275c7650be54f8c`. Executed source commit `942f26229b1e6fa3f104686fb933b3bde2c69f62`. The supplied Lean result is on `origin/wip/arith-two-rules` at `47083889f4509abafb68f709746ebc34f010af40`. README.md derives the enumerated family and documents Mac comparison.

## Slurm measurements

| Job | Node | Device / runtime | Wall | Batch MaxRSS | Outcome |
|---|---|---|---:|---:|---|
| 43007 | r740b-r740b-proxmox | Intel Xeon Gold 6240 | 1 s | 1816K | Missing g++ in worker image, exited 127 before measurement |
| 43008 | r740b-r740b-proxmox | Same Xeon, scalar SSE | 1 s | 14520K | Completed, exit 0 |
| 43009 | gpuorangefs-multi-spark-3c59 | NVIDIA GB10, driver 580.178.04 | 10 s | 130272K | Completed, exit 0 |

For 43008 the three small x86 tools were statically compiled with Debian g++ 14.2.0, -std=c++23 -O2 -static, and run in the CPU allocation. MXCSR read back 00009fc0 and 00001f80. Job 43009 used partition gpu-orangefs, typed gpu:gb10:1, QOS gpuorangefs, a ten-minute limit and no node pin. Submission excluded the other GB10 hosting an active compute service. The Quadro already had job 42969. The GPU batch checked for an existing compute process before launching. The explicit device buffer held 412240 bytes. Wall and MaxRSS describe the full batch step, including GPU-side job compilation on its host CPU.

## Measured mismatch counts

| Device and mode | Rows | A | B | C | Gradual |
|---|---:|---:|---:|---:|---:|
| Xeon FTZ+DAZ | 20612 | 0 | 0 | 508 | 2862 |
| GB10 PTX FTZ | 20612 | 0 | 0 | 508 | 2862 |
| Xeon gradual | 20612 | 2862 | 2862 | 2354 | 0 |
| GB10 PTX gradual | 20612 | 2862 | 2862 | 2354 | 0 |

| Input class | Rows |
|---|---:|
| Separating quotient | 508 |
| Below separator | 1016 |
| Above smallest normal | 1016 |
| Exact signed smallest normal | 1016 |
| Near miss with exponent difference −126 | 508 |
| Subnormal numerator | 48 |
| Subnormal denominator | 48 |
| Fixed-seed random normal-input divisions | 16384 |
| Square root around smallest normal | 65 |
| Square root of ±0 and smallest positive subnormal | 3 |

All 1016 exact boundary results survived both modes on each device. For sqrt of 00800000 all four outputs were 20000000. For sqrt of 007fffff both FTZ outputs were zero and both gradual outputs matched the integer reference. Per-class counts for each comparison are in the four summary files.

## Predictions and negative controls

The coordinator's A/B prediction held on both devices. My pre-run prediction held for x86 and failed for GPU FTZ, where I predicted C. My gradual, exact-boundary and square-root predictions held. Against A, the comparator accepted the A column, rejected the synthetic C column on exactly the 508 separating rows and rejected a one-bit corruption of the first A result on exactly one row. The x86 job log includes the intentional mismatch diagnostics from these controls.

## NOT ESTABLISHED

These experiments cannot distinguish A from B for division or square root. The 508 rows exhaust the separating division encodings under the stated binary32 RN-even rules. The remaining rows are controls and samples. The measurements establish neither a universal GPU/x86 implementation rule nor any result for Apple hardware, other instructions, other rounding modes, exception flags or alternative drivers. The Lean proofs were not rebuilt in this hardware run.
