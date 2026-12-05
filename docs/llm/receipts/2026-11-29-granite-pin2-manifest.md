<!-- docs:meta
topic_id: repo.docs.llm.receipts.2026-11-29-granite-pin2-manifest
authority: repo_only
audience: users
last_validated: 2026-11-29
validated_by: sha256sum against the Slurm r-… step names recorded in the receipt
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.llm.receipts.2026-11-29-granite-pin2-manifest
-->

# Granite-3.1-8B pin `6fb4dc18fe`: provenance manifest (2026-11-29)

Binds the audited source, build, weights, prompt corpus, the four outputs and the comparator result to one pin. Every row below was read from Slurm accounting (`r-…` step names) and the preserved artifacts under `/orangefs/training/llm-granite-n10/`. The narrative receipt is kept in the SOUNIO LANGUAGE project (`claude/research/2026-11-28-granite-pin2-cuda-receipt.md`). This file is the part that must travel with the repository.

## Claim and scope

OBSERVED: at source commit `6fb4dc18fe83781cf4c9a297622b3043be05c914`, one Madaros-built audit binary runs Granite-3.1-8B BF16 greedy decoding (480 prompts × 128 tokens = 61,440 tokens) on NVIDIA L4 (sm_89), RTX A5000 (sm_86) and Quadro RTX 8000 (sm_75). The three `cuda.tsv` files are byte-identical. A separately built Metal audit binary on Apple M5 Max produced a TSV that the comparator finds `CROSS_BACKEND_IDENTICAL` against the CUDA TSV.

NOT ESTABLISHED: GB10 sm_121; Granite under Q4; NaN canonicalization in the contract (no NaN reached the audit); the exit-group fix (PR #3752) running CUDA inference; equivalence of this PR's head to the pin beyond the file list below.

## Inputs

| Item | Value |
|---|---|
| Source pin | `6fb4dc18fe83781cf4c9a297622b3043be05c914` |
| Audit source | `tests/llm/llm_v2_61440_audit.sio` |
| Model | `ibm-granite/granite-3.1-8b-instruct`, revision `4009206d5fc95d2e65a7b7633e159d6e97e25d35`, BF16, directory `/orangefs/training/llm-granite-n10/granite-3.1-8b-instruct` (weight `SHA256SUMS` file kept beside it) |
| Prompt corpus | `granite_480_prompts.txt`, sha256 `e14ac28d67b08146f5640c08a820620ceffcf0734527e1699d158245a58f85bf` (committed at `094ec9e47`, before the first GPU job) |
| Prompt ids | `granite_480_prompt_ids.tsv`, sha256 `739880da2d40ff74b9a409f8a76d22d22ebc146b1afdb14007ae095512b8c22e` |
| Float model | binary32, round-to-nearest-even, FTZ+DAZ, fixed operation order (Option A) |

## Build

| Item | Value |
|---|---|
| Builder | Slurm job 33022, node dl380, 2 min 19 s, MaxRSS 3.4 GB |
| Madaros | sha256 prefix `05c583b26f1f` |
| CUDA audit binary | sha256 `582509becf26e56b727d5c16906e18f3b4f12b00e1325382e9a817d0e44a61c7` (two builds in the same path byte-identical: `r-audit-builds-byte-identical`) |
| Metal audit binary | sha256 prefix `39607bda` (built on the Mac; differs from the CUDA binary by construction) |
| Comparator | `tools/sounio-llm/cmp_61440.cpp`, C++23, compiled binary sha256 `4072e34b5bb725bfcf6c5f09cf95a3783ecb208bd52fc59f0cb4cb2d7afecb8a` |

## Outputs

| Leg | Job | Node | Output sha256 |
|---|---|---|---|
| L4 sm_89 | 33024 | gpuorangefs-r770-proxmox | `91c41fb72675b4c2b45bae7cca8dcd8dfc9e881d1e0a67509510bf021851fe31` |
| RTX A5000 sm_86 | 33025 | gpuorangefs-multi-r740-proxmox | `91c41fb72675b4c2b45bae7cca8dcd8dfc9e881d1e0a67509510bf021851fe31` |
| Quadro RTX 8000 sm_75 | 33026 | gpuorangefs-multi-r740-proxmox | `91c41fb72675b4c2b45bae7cca8dcd8dfc9e881d1e0a67509510bf021851fe31` |
| Apple M5 Max (Metal) | Mac, no Slurm | — | `2ac9237b82db632482c19249999776b70806cef89568916a539cca7f79f835b4` |

Token-column sha256 on all three CUDA legs: `331b0a2fdb6906535e34c51857568c0ba524a345e7538d1bb20527a3a73d5fc8`. The earlier reference at pin `ad4a505c1` (`74b22db3f82221c5550593f2ce73f9b8430e8723ca219e45ce73b62b6c7c5fc5`) differs from the new whole-file sha only in the header, as predicted before submission.

## Comparator results

- Old L4 reference (`74b22db3…`) against each CUDA leg: `r-cmp-rc0-CROSS_BACKEND_IDENTICAL-tok0-margin0-drift0`.
- Metal TSV against the L4 CUDA TSV, run directly on dl380 (srun 33607): `prompts=480 total_tokens=61440 token_mismatches=0 runner_up_mismatches=0 top1_bit_mismatches=0 second_bit_mismatches=0 margin_bit_mismatches=0 provenance_mismatches=0 max_margin_drift=0 total_cuda_fma_min_norm_hits=0 verdict=CROSS_BACKEND_IDENTICAL`. The A5000 and RTX 8000 files are byte-identical to the L4 file by sha256, so the comparison is identical by construction; their output blocks were collapsed by a line-dedup when reading `srun` stdout.

## How the runs ended

Each CUDA leg ends `r-run-rc137` plus `r-exit-hang-workaround`: the pinned compiler returns from `main` with syscall 60, so a watchdog kills the process after `AUDIT_61440_DONE`. The verdict comes from the completed output file, checked by sha256, not from the exit code. Root-cause fix: PR #3752.

## Relation of this PR's head to the pin

The pin and this PR's head carry identical Git blob SHAs for `stdlib/llm/hal.sio`, `stdlib/llm/qwen3.sio`, `stdlib/llm/mmap.sio`, `self-hosted/gpu/runtime/native_metal_bridge.mm`, `tests/llm/llm_v2_61440_audit.sio` and `tools/sounio-llm/cmp_61440.cpp`. `stdlib/llm/serve.sio` differs, and the compiler ancestry differs (the head merges `main`). The audited result therefore transfers to the head only for the files whose blobs match; a head that changes the compiler or `serve.sio` needs a targeted replay before the claim is restated for it.

## Replay without weights

`cmp_61440` needs only two TSV files. Given the CUDA and Metal output TSVs above (checked against their sha256), running it reproduces the comparator verdict with no model weights.
