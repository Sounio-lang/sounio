# Standalone PTX arithmetic and the Qwen3-8B rotary table

On the NVIDIA GB10, the four standalone PTX instructions matched rule A on all 106,992 corpus rows, comparing NaNs by class. Rule B disagreed on 904 rows. The L4 and A5000 were serving, so the headline L4 decoding run still lacks a same-device operation-level measurement.

The CUDA and Metal drivers share one Sounio rotary-table builder. On Linux the portable C++ program reproduced all 65,536 binary32 words from the pinned native builder. The source corrects a premise in the paper. Its pow, cos and sin are imported from Sounio's math::pure module. Describing this source as calling host C libm is inaccurate.

Codex, model ID `gpt-6.2-astra`, 2026-12-19 UTC. Branch `wip/arith-div-boundary`, measurement and replay sources at `00582812f09371988e78b319333e9b221498aab8`. Initial predictions are in `80d18b92e4`; subsequent pre-run entries are in PREDICTION.md and its Git history. The GB10, direct x86 comparison, table size, consumed range and Linux byte-equality predictions held. The Mac table prediction remains open.

## A. Instruction-level results

Each row selected its named instruction in sources/standalone.ptx. All four use explicit .rn.ftz.f32 and the FMA takes all three corpus operands. The CUDA driver JIT loaded this PTX on NVIDIA GB10, driver 580.178.04. Job 43136 requested gpu:gb10:1, partition gpu-orangefs, QOS gpuorangefs, ten minutes and no node pin. The submission excluded the GB10 running vLLM. Slurm allocated gpuorangefs-multi-spark-3c59. The batch step took 3 s and reported 118840K MaxRSS.

| Operation | Rows | Rule A value or NaN-class mismatches | Rule B value or NaN-class mismatches |
|---|---:|---:|---:|
| add | 11,136 | 0 | 0 |
| sub | 11,136 | 0 | 0 |
| mul | 17,136 | 0 | 446 |
| fma | 67,584 | 0 | 458 |
| Total | 106,992 | 0 | 904 |

The exact Lean checker classified all 904 differences as signed minimum normal from hardware versus signed zero from B. It found zero NaN-class errors and counted 19,726 NaN encodings different from its canonical NaN. A separate row-by-row comparison with the supplied x86 column found zero value mismatches and 14,894 unequal NaN encodings. Signed zeros were compared bitwise. The x86 corpus SHA-256 is `2d47e4499c0d50d2845dbb78a3c4f1cf48a061675970002e202183334ab09628`. results/gb10.txt retains all operands and the raw hardware result. results/after.txt and before.txt contain the Lean per-operation counters. The checker passed all six self-test controls and rejected rule B with exit 1 as predicted.

## B. Availability and scope

The cluster-ops STATE.md points to the authoritative /home/devsounio/projects/sounio/GPU_LEASES.json. The snapshot was dated December 7. Live read-only process and Slurm checks determined admission on December 19. See results/admission.txt.

| Requested device | Status for standalone arithmetic and division | Observed occupancy |
|---|---|---|
| L4 (sm_89) | Not run | vLLM EngineCore, 21596 MiB |
| RTX A5000 (sm_86) | Not run | llama-server and text-embeddings-router, 19148 and 1374 MiB |
| Quadro RTX 8000 (sm_75) | Not run | Other lane's running job 43114 |

## C. Shared source and Linux readback

The source pin is `6fb4dc18fe83781cf4c9a297622b3043be05c914`. Run 36690's build record and a fresh hash of its audit executable agree on `582509becf26e56b727d5c16906e18f3b4f12b00e1325382e9a817d0e44a61c7`. The Metal TSV header records `39607bdafa8edc5ef695d75e392a1a9d0d4eee9e74f1f33bc5171f8b8e190930`. Its prefix matches the Mac build in the repository's pin manifest, docs/llm/receipts/2026-11-29-granite-pin2-manifest.md. The binary IDs here come from the individual run headers.

At that pin, tests/llm/llm_v2_61440_audit.sio selects the Metal or CUDA runner. In stdlib/llm/qwen3.sio the Metal initializer calls qwen3_fill_rope_table at line 1912 before creating the no-copy Metal buffer. The CUDA initializer calls the same function at line 6016 before copying it to device memory. Its definition starts at line 1402. The math import is at line 181. The exact Sounio function is in sources/rotary-original.sio.txt and embedded verbatim in sources/rotary.cpp. The executable C++ translates the Sounio syntax, preserves the arithmetic order and writes little-endian words. The native reference job checks the embedded function text against the pin and calls the original implementation with the archived job-33022 Madaros compiler.

The model config specifies head_dim 128 and rope_theta 1000000. Each of the 512 initialized rows contains 64 cosines followed by 64 sines. Both run logs give 128 generated tokens, and both TSVs give 30 tokens for the longest prompt. Prefill consumes positions 0 through n−1. The first generated token comes from the final prefill logits, so the remaining 127 forward calls consume n through n+126. Across the run the last position is 156.

| Linux file | Positions | Bytes | SHA-256 |
|---|---|---:|---|
| results/rotary-used.bin | 0–156 consumed | 80,384 | ec765087950cb0d4319595bb2e982547b48ccb805d7177085ab1b5cc9d400adc |
| results/rotary-full.bin | 0–511 initialized | 262,144 | 6a0046489aa3bc54880f988cb9752a450e729fcd36f6738e26c2c8b305c29a61 |
| results/pinned-linux.bin | 0–511, native Sounio reference | 262,144 | 6a0046489aa3bc54880f988cb9752a450e729fcd36f6738e26c2c8b305c29a61 |

### Mac handoff

From the archive root, build and run in a fresh directory to keep the Linux files for comparison. The program needs only a C++23 compiler and standard library. It writes both files and prints their SHA-256 digests.

```sh
mkdir mac-rotary && cd mac-rotary
c++ -std=c++23 -O2 -ffp-contract=off ../sources/rotary.cpp -o rotary
./rotary
cmp rotary-used.bin ../results/rotary-used.bin
cmp rotary-full.bin ../results/rotary-full.bin
```

### Reproduction and accounting

For a cluster replay, sources/stage.sh stages the two source archives using git archive from the pinned revisions. Run the GPU script only after a fresh admission check, then rules.sh for the Lean comparison. reference.sh builds the pinned native reference. rotary.sh compiles the standalone C++ on x86 Linux, independently verifies both printed hashes with sha256sum and compares the full table to the native dump. check-evidence.sh verifies row keys, x86 values, prompt lengths and binary provenance.

See results/accounting.psv for node, wall time, batch-step MaxRSS and exit status of every job. Job 43139 finished both checker passes before a quoting error stopped the next step. Job 43141 built the native program but its output lacked execute permission. Job 43146 produced the reference and 43147 matched it. Job 43154 checked the raw x86 column and both historical run headers. The final replay used 43156 for Lean, 43157 for the unmodified Sounio builder, and 43158 for the C++ comparison.

## NOT ESTABLISHED

Standalone L4, A5000 and Quadro results remain unmeasured in this experiment. The GB10 sample cannot establish a universal rule for NVIDIA hardware. The Linux table is a verified reconstruction from the pinned builder. The historical decoding jobs did not archive their live table buffers. The coordinator's Mac comparison is pending, and a portable C++ match on the Mac alone would not read back the historical Metal buffer.
