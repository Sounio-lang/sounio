# C1 predictions, 2026-12-05

Agent: Codex. Model: GPT-6. Base: 330dd76216d228cdcfc9c96d068922f65cde8a0e.
Recorded before implementation. Corpus generation seed: 0xc1cb0526.

P1. The Sounio decoder will reproduce every canonical protocol vector byte for
byte on re-encoding. It will refuse non-minimal heads (including 18 05),
indefinite arrays, maps, byte strings and text strings, duplicate map keys,
keys outside deterministic bytewise order, trailing bytes, truncation,
reserved additional information 28 through 30, top-level tags other than 18,
and inputs larger than 69,632 bytes.

P1b. Sounio and the independent standard-library C++23 twin will agree on
acceptance and on re-encoded bytes for at least 500 fixed-seed inputs including
valid objects, mutations covering each refusal class and random byte strings.
Any disagreement will be logged with its input before adjudication. Compiler
crashes, miscompilations and capacity walls will also be recorded as anomalies.

This lane creates zero signatures. Cross-provider agreement requires a separate receipt.

## Founder amendment, 2026-12-05

Codex, GPT-6. Recorded before the amended implementation or its execution.
The founder has added CBOR false (f4), true (f5) and null (f6) to the strict
decoder. Every other major-type-7 encoding remains outside the strict subset.

P1′. Strict mode will reproduce all 26 declared protocol canonical vectors
byte for byte. P1b′. Sounio and the independent C++23 twin will still agree
on every verdict and every output byte over the same corpus (xorshift32 seed
0xc1cb0526), extended with accepted false, true and null and refused undefined,
additional simple values and floats. Existing test inputs and their order
will be preserved; strict-mode expectations will follow the amended rule.

## A2 founder decision · 2026-12-06

P1b″ (P1b''). Recorded before changing either decoder. With tag 18 accepted
only at the root, all four implementations will agree on the verdict and every
re-encoded byte for all 2,056 distinct pre-A2 union inputs, all 444 protocol
vector occurrences and all 31 Sig_structure encodings. All four will refuse
81d200, a100d200, d2d200 and d281d200. Additional nested-tag variants will
be tested separately from the frozen denominator.

## Harness port · 2026-12-06

Base commit: eb329063f6104da2b13591574460f723393b832e. Recorded before writing
any Sounio or C++23 harness code.

- **H1**: The Sounio harness (`tools/c1-cbor/harness.sio`, compiled by Madaros)
  and the independent C++23 harness twin (`tools/c1-cbor/harness_twin.cpp`,
  compiled statically with GCC 14.2.0), run on the A2 inputs (corpus SHA-256
  `ece92aba5788b141a0ff83eb6d23f4d04de16cc7df7081e3ca594398482fdf2a` and the
  four executables of Slurm job 34804), will produce byte-identical per-case
  `results.tsv` files (both four-way `cross-check` and two-way `compare`).
- **H2**: Both four-way runs will equal the Perl run's `run-34804/results.tsv`
  (SHA-256 `bdc6a7b9a730007c1f76176f503df61749a8fe0d0a037fb9fc3341428ca8f1b5`)
  byte for byte in format and row order, with 2,063 distinct strict inputs,
  895 accepted byte-exact by all four, 1,168 refused by all four, 0 disagreements,
  444/444 protocol fields, and 31/31 `Sig_structure` triples (and two-way
  `compare` will equal `0d121cbcaf0e6f1ccb48ba92e036c0148001a81287be2e2c970868a477cfd2e1`).
- **H3**: The Sounio corpus generator (`tools/c1-cbor/corpus.sio`) will
  reproduce the A2 corpus (`ece92aba5788b141a0ff83eb6d23f4d04de16cc7df7081e3ca594398482fdf2a`)
  byte for byte.
- **Anomaly protocol**: Any mismatch will be logged immediately with the
  complete input, both harness outputs, and the Perl baseline output before
  deciding which component is wrong.

## Integrated-source replay · 2026-12-06

Main merge commit (PR #3850): `0b5b0aa9f633f2894251bd44812c88366fee35f0`
(file commit `615a203ba558b42a74ea00377e99288fedf79232`). Recorded before
submitting the replay Slurm job.

Source comparison (`0b5b0aa9` vs `1ab32877`):
- `stdlib/crypto/cbor.sio`: byte-identical (`80e571b2676933b80e1212baacaa52b56ef2adcbde67bc18d393edeceb084c2f`).
- `tools/cbor_c1/cbor_twin.cpp`: byte-identical (`dd846d7b499dcea54df653e6da9bda4dafa48e7adbb864e25f2617e639649d86`).
- `tools/cbor_c1/sounio_cbor_cli.sio`: NOT byte-identical (`1ab32877` `c48099f7ac481613da53791c355a596e020cbe6f052843b13270c229c412b6dd` vs `0b5b0aa9` `8df4ada85971590528e44ba9d5fd536067547ae858c5e7dea3d7a2892adc48c4`, inline struct-literal global initializers).

Predictions:
- **R1**: Both harnesses (`tools/c1-cbor/harness.sio` compiled by Madaros, and
  `tools/c1-cbor/harness_twin.cpp` compiled statically with GCC 14.2.0) will
  produce byte-identical `results.tsv` files on the A2 corpus using job-34804
  `codex-sio` + `codex-cpp` and `0b5b0aa9`-built `agy-sio` + `agy-cpp`.
- **R2**: Both `results.tsv` files will equal job `35572`'s `results.tsv`
  (`bdc6a7b9a730007c1f76176f503df61749a8fe0d0a037fb9fc3341428ca8f1b5`) byte for
  byte: 2,063 distinct strict inputs, 895 accepted by all four, 1,168 refused
  by all four, 0 disagreements, 444/444 protocol fields, and 31/31
  `Sig_structure` triples.
