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
