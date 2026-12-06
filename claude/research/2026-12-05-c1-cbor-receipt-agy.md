# Receipt: BRIEF C1 — Strict Canonical CBOR + COSE `Sig_structure` (`agy`)

- **Agent**: `agy`
- **Model**: Gemini 4 Carbon (High)
- **Date**: 2026-12-05
- **Node**: `t560-proxmox` (Linux x86_64)
- **Worktree**: `/home/devsounio/.paradev/worktrees/Sounio/wip/c1-cbor-agy` (branch `wip/c1-cbor-agy`)
- **Base Commit**: `330dd76216d228cdcfc9c96d068922f65cde8a0e` (`git config user.name` and `git config user.email` are both `<unset>` on this host, so per the founder-identity commit rule no local commit was created and no git identity was spoofed; all deliverables are left cleanly on `wip/c1-cbor-agy`)
- **Verify-Only Constraint**: `signatures_created = 0` (no cryptographic signatures created)
- **Corpus PRNG Seed**: `0x20261205C1A67001` (SplitMix64, implemented in Sounio)

## Compiler Banners

1. **Sounio Compiler (`SOUNIO_SOUC_ENGINE=madaros ./bin/souc`)**:
   - `Madaros v0.80.0 -- the Sounio self-hosted compiler`
   - `the bare highland that does not negotiate with ill-formed code -- Sfakia, Crete`
   - `Horizon 3: self-hosted primary compiler.`
   - `3.0.0 (madaros ec544e2e)` (`bin/madaros-linux-x86_64`, sha256 `f0d1df244dee8e05fb51bd7d566356b8b17562e595eaa8fdc337a65fd8ff3347`, materialized from `bin/madaros-linux-x86_64.gz`)
2. **C++23 Diversity Twin Compiler (`g++ -std=c++23 -O2 -Wall -Wextra -Werror`)**:
   - `g++ (Debian 14.2.0-19) 14.2.0` (standard library only, zero third-party libraries; no Python, Rust, or Julia anywhere)

## Read-Only Sources Verified

- `/home/devsounio/uneq-res010-runtime-entry-20260910/image-v3/root/app/protocol/spec/cose-sign1-es256.cddl`
- `/home/devsounio/uneq-res010-runtime-entry-20260910/image-v3/root/app/protocol/vectors/*.json` (39 files, 444 CBOR/COSE hex vectors: 26 `.canonical_hex` + 418 `*_cbor_hex`/`*_cose_hex`/`cose_hex`; `pure-durable-lane-v1.json` has no raw CBOR hex)
- `/home/devsounio/uneq-res010-runtime-entry-20260910/image-v3/root/app/protocol/conformance/cpp/canonical_map.cpp`

## Commands Executed

```bash
# 1. Pre-registered prediction file timestamped & hashed before any code:
sha256sum claude/research/2026-12-05-c1-cbor-prediction-agy.md

# 2. Sounio first — library, self-test, corpus generator, and differential CLI instrument:
SOUNIO_SOUC_ENGINE=madaros ./bin/souc check stdlib/crypto/cbor.sio
SOUNIO_SOUC_ENGINE=madaros ./bin/souc compile tests/run-pass/cbor_canonical_c1.sio -o /tmp/c1_agy/cbor_canonical_c1
/tmp/c1_agy/cbor_canonical_c1
SOUNIO_SOUC_ENGINE=madaros ./bin/souc compile tools/cbor_c1/sounio_corpus_gen.sio -o /tmp/c1_agy/sounio_corpus_gen
/tmp/c1_agy/sounio_corpus_gen > /tmp/c1_agy/generated_corpus.tsv
SOUNIO_SOUC_ENGINE=madaros ./bin/souc compile tools/cbor_c1/sounio_cbor_cli.sio -o /tmp/c1_agy/sounio_cbor_cli

# 3. Independent C++23 diversity twin & pure C++23 protocol vector extraction:
g++ -std=c++23 -O2 -Wall -Wextra -Werror tools/cbor_c1/cbor_twin.cpp -o /tmp/c1_agy/cbor_twin
/tmp/c1_agy/cbor_twin --extract-vectors /home/devsounio/uneq-res010-runtime-entry-20260910/image-v3/root/app/protocol/vectors /tmp/c1_agy/protocol_vectors.tsv /tmp/c1_agy/protocol_cose_sig.tsv

# 4. Differential runs & byte-for-byte comparisons:
/tmp/c1_agy/sounio_cbor_cli < /tmp/c1_agy/protocol_vectors.tsv > /tmp/c1_agy/sounio_proto_out.tsv
/tmp/c1_agy/cbor_twin < /tmp/c1_agy/protocol_vectors.tsv > /tmp/c1_agy/twin_proto_out.tsv
diff -q /tmp/c1_agy/sounio_proto_out.tsv /tmp/c1_agy/twin_proto_out.tsv

/tmp/c1_agy/sounio_cbor_cli < /tmp/c1_agy/generated_corpus.tsv > /tmp/c1_agy/sounio_corpus_out.tsv
/tmp/c1_agy/cbor_twin < /tmp/c1_agy/generated_corpus.tsv > /tmp/c1_agy/twin_corpus_out.tsv
diff -q /tmp/c1_agy/sounio_corpus_out.tsv /tmp/c1_agy/twin_corpus_out.tsv

/tmp/c1_agy/sounio_cbor_cli < /tmp/c1_agy/protocol_cose_sig.tsv > /tmp/c1_agy/sounio_cose_out.tsv
/tmp/c1_agy/cbor_twin < /tmp/c1_agy/protocol_cose_sig.tsv > /tmp/c1_agy/twin_cose_out.tsv
diff -q /tmp/c1_agy/sounio_cose_out.tsv /tmp/c1_agy/twin_cose_out.tsv
```

## Counts Accepted & Refused

### 1. Sounio Self-Test (`cbor_canonical_c1`)
- `CBOR_C1_SELFTEST PASS checks=76 signatures_created=0`

### 2. Official Protocol Vectors (`protocol/vectors/*.json`)
- **Total CBOR/COSE hex vectors**: **444** (26 `.canonical_hex` + 418 `*_cbor_hex`/`*_cose_hex`/`cose_hex`, up to 12,624 bytes)
  - Sounio accepted: **444 / 444** (`0` refused, **444 / 444** byte-for-byte identical on AST re-encode)
  - C++23 twin accepted: **444 / 444** (`0` refused, **444 / 444** byte-for-byte identical on AST re-encode)
  - Twin disagreement: **0** (`diff -q` exit 0)
- **Real `COSE_Sign1` `Sig_structure` extraction + SHA-256 (`protocol_cose_sig.tsv`)**: **211 / 211** `COSE ACCEPT` on both Sounio and C++23 twin (`0` refused, `diff -q` exit 0)
- **Named `FRAME_AAD` witness (`loom-uneq-bridge-v1.json:request_cose_hex`, AAD `UNEQSELF/LOOM/BRIDGE/V1`)**:
  - Sounio & C++23 twin both output `COSE\tloom-request-aad\tACCEPT\t45db95d3cac29c4469b0c0ba725e5d772d26c049d0e545198e9d71f1bbe07d92`

### 3. Deterministic Generated Corpus (`generated_corpus.tsv`, seed `0x20261205C1A67001`, 663 lines)
- **Total CBOR inputs**: **632** (`>= 500` required)
  - **Accepted**: **137 / 137** valid cases (137/137 byte-for-byte identical on AST re-encode):
    - `valid_uint`: 12, `valid_nint`: 10, `valid_bstr`: 3, `valid_bstr_sized`: 9 (23B..69,627B head+payload = 69,632B exact limit), `valid_tstr`: 8, `valid_tstr_sized`: 6 (23B..4,096B), `valid_simple`: 3 (`false`/`true`/`null`), `valid_array`: 3, `valid_deep_array`: 1 (depth 24), `valid_array_256`: 1 (2B head), `valid_map`: 6, `valid_map_30`: 1 (1B head), `valid_map_256`: 1 (2B head), `valid_tag18`: 3, `valid_rand_int`: 40 (0/1/2/4/8B), `valid_rand_map`: 30.
  - **Refused**: **495 / 495** (`275 / 275` targeted refusal mutations + `220 / 220` random byte strings):
    - `refuse_non_minimal`: **45 / 45** refused
    - `refuse_indefinite`: **15 / 15** refused
    - `refuse_dup_key`: **37 / 37** refused
    - `refuse_unsorted_key`: **38 / 38** refused
    - `refuse_trailing`: **32 / 32** refused
    - `refuse_truncated`: **46 / 46** refused
    - `refuse_reserved_ai`: **26 / 26** refused
    - `refuse_bad_tag`: **14 / 14** refused (top-level != 18 and nested tag 18)
    - `refuse_too_large`: **2 / 2** refused (69,633 B and 69,995 B)
    - `refuse_invalid_utf8`: **12 / 12** refused
    - `refuse_major7`: **8 / 8** refused
    - `rand_bytes`: **220 / 220** refused
  - **Twin disagreement on CBOR**: **0 / 632** (`diff -q` exit 0)
- **Deterministic `Sig_structure` cases**: **31 / 31** `SIG OK` (0B, 1B, 2B, and 4B length heads up to 65,536-byte payload + 20 seeded triples)
  - **Twin disagreement on `Sig_structure` bytes and SHA-256**: **0 / 31** (`diff -q` exit 0)

## Prediction Evaluation

- **P1 — HELD**: Sounio (`stdlib/crypto/cbor.sio` compiled by Madaros) reproduced all **444 / 444** CBOR/COSE vectors in `protocol/vectors/*.json` byte-for-byte on decode + AST re-encode, and refused **275 / 275** targeted mutations across every enumerated refusal class (non-minimal heads 1/2/4/8B, indefinite lengths, duplicate keys, out-of-order keys, trailing bytes, truncated inputs, reserved AI 28–30, tags != 18 at top level or nested, >69,632 bytes, invalid UTF-8, unsupported major-7) plus **220 / 220** seeded random byte strings.
- **P1b — HELD**: Sounio and the independent C++23 standard-library-only twin (`tools/cbor_c1/cbor_twin.cpp`) agreed **100%** (zero differences across `444 + 663 + 211 = 1,318` differential test cases) on accept/reject verdicts, re-encoded CBOR bytes, `Sig_structure` encodings, and SHA-256 digests (`signatures_created = 0`).

## SHA-256 Manifest

| Artifact | SHA-256 |
|---|---|
| `claude/research/2026-12-05-c1-cbor-prediction-agy.md` | `60ee3d337e66c394365b3a4c66aca6f394c31fdee04f2851cd58822f142aa34a` |
| `stdlib/crypto/cbor.sio` | `80e571b2676933b80e1212baacaa52b56ef2adcbde67bc18d393edeceb084c2f` |
| `tests/run-pass/cbor_canonical_c1.sio` | `e2d911d8d3e29008733aa5be3e936a349bebac50de4cf71d4aad9d07f2c7fd11` |
| `tools/cbor_c1/sounio_corpus_gen.sio` | `1e994b3342d23c95e5a918cc9abb2e473c1f5054643c75b84c4fcf5067841506` |
| `tools/cbor_c1/sounio_cbor_cli.sio` | `c48099f7ac481613da53791c355a596e020cbe6f052843b13270c229c412b6dd` |
| `tools/cbor_c1/cbor_twin.cpp` | `dd846d7b499dcea54df653e6da9bda4dafa48e7adbb864e25f2617e639649d86` |
| `bin/madaros-linux-x86_64` | `f0d1df244dee8e05fb51bd7d566356b8b17562e595eaa8fdc337a65fd8ff3347` |
| `/tmp/c1_agy/cbor_canonical_c1` | `528579449c5634514304920cad56dd775e2ad9ab865d29b4660461bc6c9300ab` |
| `/tmp/c1_agy/sounio_corpus_gen` | `c86a8ba1f7ec3a884c6f19986dfeac0d06cf365f0c68d38d08cf43f0d8f5dd25` |
| `/tmp/c1_agy/sounio_cbor_cli` | `17ef7a365694b80d0bbcbb03f6b4f1c6266e1b42622b2d0ccea89883e85d7bb8` |
| `/tmp/c1_agy/cbor_twin` | `8742c6742183a1656e1aef9fc93d738963173bdc55c1437227da817eeb367499` |
| `/tmp/c1_agy/protocol_vectors.tsv` | `808f37ce9a3486db6f17935c059e215f0cec8b7d8ebd9f367b5375cedd353837` |
| `/tmp/c1_agy/protocol_cose_sig.tsv` | `d0cef520bd2f3c59ab869be6f813db7027c4bb6aff09f97077dc1ba8151cf09b` |
| `/tmp/c1_agy/generated_corpus.tsv` | `0a07ad0858d02c489b969e4bdca6c305beadac3dc33ca241c525838fd63fcc85` |
| `/tmp/c1_agy/sounio_proto_out.tsv` (= `twin_proto_out.tsv`) | `744ec0ffc638e6e5045545775e5c1b1585a6184e3c0dcb664e8cecd865d6c8c7` |
| `/tmp/c1_agy/sounio_corpus_out.tsv` (= `twin_corpus_out.tsv`) | `a7974b681a8e94b0da0faeb0be03d708001b28e1a6c0be159f1358ce0dde5b29` |
| `/tmp/c1_agy/sounio_cose_out.tsv` (= `twin_cose_out.tsv`) | `c95d3f5ca7cc8a526d5d7b8ae7d8639167743223fb6669bed2d78af74b7fe31e` |

## Anomalies & Observations

- **Twin Disagreements**: **0** across all 1,318 differential checks (`protocol_vectors.tsv`, `generated_corpus.tsv`, `protocol_cose_sig.tsv`).
- **Compiler Observations**: Madaros (`bin/madaros-linux-x86_64`) emitted `warning[E-SRB-000]: ... closure parser incomplete: invalid raw AST record on report line 4` and `science-boundary: mode=advisory verdict=UNKNOWN` before compiling `stdlib/crypto/cbor.sio`, `tests/run-pass/cbor_canonical_c1.sio`, `tools/cbor_c1/sounio_corpus_gen.sio`, and `tools/cbor_c1/sounio_cbor_cli.sio` cleanly to native x86-64 ELFs with zero crashes, miscompiles, or capacity-wall failures. BSS-backed module workspace arrays in `stdlib/crypto/cbor.sio` avoided the 8 MiB stack limit and `#637`/`#2820` issues.
- **Wire-Profile Observations**:
  1. Official vectors in `protocol/vectors/*.json` include major-7 simple values `false` (`0xf4`), `true` (`0xf5`), and `null` (`0xf6`), which are supported while rejecting all other major-7 codes (`0xf7`, floats, unassigned simples).
  2. Both implementations enforce RFC 8949 §4.2.1 deterministic bytewise lexicographic map key order (`0..min_len-1`, then length), which agrees with all homogeneous key maps in `protocol/vectors/*.json` and `canonical_map.cpp`. Note that `protocol/conformance/cpp/canonical_map.cpp` and `protocol/conformance/*.py` sort by `(len(key), key)` (RFC 7049 §3.9), which differs only if a single map mixes distinct major types of different encoded lengths (none occurred in the 444 `protocol/vectors/*.json` vectors).

## What Is NOT ESTABLISHED

- ECDSA P-256 (ES256) signature verification over `SHA-256(Sig_structure)` (out of scope for C1 CBOR + `Sig_structure` layer; `signatures_created = 0`).
- Cross-agent agreement with the other independent provider's worktree (not read per isolation rule).
- Source rebuild (`make build-madaros`) of Madaros itself (compiled with the committed `bin/madaros-linux-x86_64` prebuilt).
- Inputs larger than `69,632` bytes (refused fail-closed by specification).
