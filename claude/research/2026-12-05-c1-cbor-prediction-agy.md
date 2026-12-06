# Pre-Registered Prediction: BRIEF C1 — Strict Canonical CBOR + COSE `Sig_structure` (`agy`)

- **Agent**: `agy`
- **Model**: Gemini 4 Carbon (High)
- **Date**: 2026-12-05
- **Host**: `t560-proxmox`
- **Worktree**: `/home/devsounio/.paradev/worktrees/Sounio/wip/c1-cbor-agy` (branch `wip/c1-cbor-agy`)
- **Base Commit**: `330dd76216d228cdcfc9c96d068922f65cde8a0e`
- **Compiler Baseline**: `SOUNIO_SOUC_ENGINE=madaros ./bin/souc` (`Madaros v0.80.0 -- the Sounio self-hosted compiler`, `bin/madaros-linux-x86_64`) and `g++ (Debian 14.2.0-19) 14.2.0 -std=c++23`
- **Verify-Only Constraint**: `signatures_created = 0` (no signatures created)
- **Fixed Corpus PRNG Seed**: `0x20261205C1A67001` (SplitMix64)

## Verified Read-Only Sources Inspected Before Coding

All required sources exist read-only at `/home/devsounio/uneq-res010-runtime-entry-20260910/image-v3/root/app/protocol`:

1. `protocol/spec/cose-sign1-es256.cddl`:
   - `uneq-cose-sign1 = #6.18([protected: bstr .cbor protected-headers, unprotected: {}, payload: bstr, signature: bstr .size 64])`
   - `protected-headers = { 1: -7, 4: bstr .size 16 }`
   - `Sig_structure = ["Signature1", protected, external_aad, payload]`
2. `protocol/vectors/*.json` (39 JSON files):
   - 26 files carry top-level `"canonical_hex"` (7 to 787 bytes).
   - 12 files carry `"*_cbor_hex"`, `"*_cose_hex"`, or `"cose_hex"` fields (418 vectors, up to `12,624` bytes in `bench001-invocation-context-v1.json:context_receipt_cbor_hex`; note `loom-uneq-bridge-v1.json:request_malleated_cose_hex` is also a canonically encoded COSE_Sign1 frame). Total: **444** canonical CBOR/COSE hex vectors.
   - 1 file (`pure-durable-lane-v1.json`) contains state-machine JSON test cases without raw CBOR hex.
   - Pre-code wire inspection confirms that canonical vectors in `protocol/vectors/*.json` (e.g., `membership-manifest-v1.json`, `epistemic-blocker-permission-required-v1.json`, `forget-completion-incomplete-v1.json`, `signed-lab-manifest-v1.json`) include major-7 simple literals `false` (`0xf4`), `true` (`0xf5`), and `null` (`0xf6`) alongside `uint`, `nint`, `bstr`, `tstr`, `array`, `map`, and outer `tag 18` (`0xd2`). Supporting `false`/`true`/`null` while refusing all other major-7 values (`undefined` `0xf7`, unassigned simple values, floats `0xf9..0xfb`, reserved additional info `28..30`, break `0xff`) is required for byte-for-byte reproduction.
3. `protocol/conformance/cpp/canonical_map.cpp`:
   - Bootstrap C++23 single-byte head map encoder; our new implementations extend to 1/2/4/8-byte minimal heads, full strict canonical decoding, and `Sig_structure` encoding.

## Predictions (Novelty Rule 6 — Written Before Any Code)

- **P1 (Protocol Vectors & Strict Refusal Profile)**:
  The Sounio canonical CBOR decoder/encoder (`stdlib/crypto/cbor.sio`, compiled with `SOUNIO_SOUC_ENGINE=madaros`) reproduces every canonical CBOR/COSE vector in `protocol/vectors/*.json` (all 444 extracted canonical/CBOR/COSE hex vectors, including 26 `.canonical_hex` and 418 `*_cbor_hex`/`*_cose_hex`/`cose_hex` entries) **byte-for-byte** on decode followed by AST re-encode (`cbor_encode` from decoded AST only), and **refuses ALL** of:
  1. Non-minimal integer/length/tag heads (e.g., `0x18 0x05`, `0x19 0x00 0xff`, `0x1a 0x00 0x00 0xff 0xff`, `0x1b 0x00 0x00 0x00 0x00 0xff 0xff 0xff 0xff` across major types 0..6);
  2. Indefinite lengths (`0x5f..`, `0x7f..`, `0x9f..`, `0xbf..`, `0x1f`, `0x3f`, `0xdf`, `0xff`);
  3. Duplicate map keys (both adjacent and non-adjacent);
  4. Out-of-order map keys (violating RFC 8949 §4.2.1 deterministic bytewise lexicographic order of canonical encoded keys);
  5. Trailing bytes after the single top-level CBOR item;
  6. Truncated input (empty input, truncated multi-byte heads, truncated `bstr`/`tstr` payloads, truncated `array`/`map`/`tag` bodies, or huge declared lengths);
  7. Reserved additional information values `28..30` across all major types `0..7`;
  8. Any tag other than `18` at top level, and any tag at nested depth `> 0`;
  9. Any input strictly larger than `69,632` bytes (`> 69632` bytes);
  10. Invalid UTF-8 in `tstr` (RFC 3629 strict) and unsupported major-7 values (`undefined` `0xf7`, unassigned simple values, half/single/double floats `0xf9..0xfb`).

- **P1b (Differential Sounio vs. C++23 Twin Agreement)**:
  The Sounio implementation and the independent C++23 standard-library-only twin (`tools/cbor_c1/cbor_twin.cpp`) agree **100%** on:
  1. Accept vs. reject verdict AND byte-for-byte re-encoded CBOR bytes across all 444 `protocol/vectors/*.json` vectors;
  2. Accept vs. reject verdict AND byte-for-byte re-encoded CBOR bytes across a deterministic corpus of **>= 500** generated inputs (seeded with `0x20261205C1A67001`: valid structures across 0/1/2/4/8-byte heads up to `69,632` bytes, every refusal class mutated, plus seeded random byte strings);
  3. Exact deterministic `Sig_structure` CBOR bytes and SHA-256 digests on both synthetic `Sig_structure` cases (0/1/2/4-byte length heads) and real `COSE_Sign1` vectors extracted from `protocol/vectors/*.json` (`signatures_created = 0`).

## Anomaly Protocol

- Any disagreement between Sounio and the C++23 twin (on accept/reject, re-encoded bytes, or `Sig_structure` output) will be logged verbatim with the exact input as an **ANOMALY** *before* deciding which side is wrong or editing either implementation.
- Any Madaros compiler crash (`SIGSEGV`), miscompile, or capacity wall encountered while building `stdlib/crypto/cbor.sio` or the Sounio tools will be recorded verbatim as an **ANOMALY** rather than dismissed as "just a bug".
