# C3 — COSE_Sign1 with SLH-DSA-SHA2-128s (alg -51), verify-only

Module: `stdlib/crypto/cose_sign1_slh.sio`, a composition of `crypto::cbor` (C1)
and `crypto::slh_dsa_sha2_128s` (C2), both unmodified. Unit test:
`tests/run-pass/cose_sign1_slh_c3.sio`. Predictions (written before the code):
`PREDICTIONS.md`.

Algorithm and mode: draft-ietf-cose-sphincs-plus-11 (sha256
`993166792b29a8689039efda7fb60024557e8d42080d6f3f5ea949dd4f18d0b9`), pure
SLH-DSA with a zero-length context string.

## Refusal stages (first one that fails)

| code | stage | covers |
|---|---|---|
| 1 | size | object or external_aad above 69,632 bytes |
| 2 | CBOR | C1 rules: non-deterministic, tag other than root 18, trailing bytes, ... |
| 3 | profile | untagged, shape, protected header, unprotected, payload, signature length |
| 4 | kid | public key not 32 bytes, or kid != SHA-256(pk)[0..16] |
| 5 | signature | SLH-DSA verification returned false |

The SLH-DSA verifier is entered only for stage 5 and for acceptance. The count
is a field of the caller's `CoseSlhReport` (not a module global: Madaros defect
A-C2-2). C2's compression counter, itself stored negated, is read as a second
witness: it must be zero exactly when the call count is zero.

The 69,632-byte bound on external_aad is a limit of the C1 Sig_structure encoder.

## Files

| file | role |
|---|---|
| `cose_verify_cli.sio` | Sounio side of the differential protocol |
| `cose_twin.cpp` | independent C++23 verifier from RFC 9052 + profile; assembles envelopes |
| `slh_fips205.hpp` | the twin's SHA-256 and FIPS 205 verifier (from the C2 lane's twin) |
| `c3_harness.sio` | corpus generator (`gen`) and differential runner (`run`) |
| `planted-defects.sh` | proves the corpus detects deliberately broken verifiers |
| `run.sbatch` | the Slurm job |

OpenSSL signs the Sig_structure bytes produced by the C1 encoder. Nothing in
Sounio signs.
