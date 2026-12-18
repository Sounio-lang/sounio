# C3 predictions — COSE_Sign1 alg -51 verify-only — lane claude

Written before any C3 code. Base: origin/main 5a113f018657ae7c86ce0418de331e7e3354e229.
C1 stdlib/crypto/cbor.sio sha256 80e571b2676933b80e1212baacaa52b56ef2adcbde67bc18d393edeceb084c2f
C2 stdlib/crypto/slh_dsa_sha2_128s.sio sha256 214f9b5e56bf89d01823f1ece06e40e1f6603e9f0c48e3bf4c49fa3722352ac1
Draft draft-ietf-cose-sphincs-plus-11 (https://www.ietf.org/archive/id/draft-ietf-cose-sphincs-plus-11.txt)
sha256 993166792b29a8689039efda7fb60024557e8d42080d6f3f5ea949dd4f18d0b9
  §5: ctx MUST be the empty string; §3: pure SLH-DSA (slh_sign/slh_verify). Matches the brief.

## Predictions (verbatim from the brief)
Model: C3 is a pure composition of C1 and C2 on main plus a fixed profile; the verdict is determined by the profile and by C2.
- P3a >= 200 valid objects (payload 0..~61 KB, object <= 69,632 B) are accepted by the Sounio verifier and by the C++23 twin; OpenSSL verifies the same Sig_structure bytes.
- P3b every profile mutation is refused by both with 0 SLH-DSA verifier calls: alg != -51 (incl. -7, -52, -48, -49, -50), extra or missing protected keys, crit, non-empty unprotected, nil payload, signature length != 7,856, kid length != 16, kid != SHA-256(pk)[0..16], tag != 18 or nested, array != 4, non-canonical encodings, trailing bytes.
- P3c 100% of single-bit flips in protected, payload, external_aad and signature are refused by both (all bits for >= 3 objects, random flips on the rest).
- P3d an otherwise valid object of exactly 69,632 bytes is accepted; 69,633 refused.
- P3e signatures_created=0 in Sounio; C1 and C2 used unmodified (sha256 equal to main's).
Anomaly rule: a Sounio/twin disagreement is logged with the full input before deciding who is wrong.
