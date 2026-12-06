# C2 layer 1: SLH-DSA-SHA2-128s verification in Sounio -- PREDICTIONS (fixed 2026-12-06, before any code)

Lane: claude. Branch: wip/c2-slh-dsa-claude. Verification only (signatures_created=0).

Model: SLH-DSA verification is a fixed, deterministic computation over SHA-256; a correct implementation agrees with the reference bit for bit, and every bit of the signature is consumed.

- P2a Sounio verdict == ACVP testPassed for 100% of SHA2-128s pure cases (external and internal), including every case ACVP marks invalid.
- P2b Sounio, C++23 twin and OpenSSL >= 3.5 agree on >= 200 OpenSSL-generated SHA2-128s signatures over messages of 0..69,632 bytes (OpenSSL signs; Sounio never signs).
- P2c 100% of single-bit flips of signature, public key or message are rejected by all implementations (all bits of >= 3 signatures; random flips on the rest).
- P2d wrong signature length (!= 7,856) or public key length (!= 32) is rejected before any hash.
- P2e one verification ~ 2,100 sha256_compress calls; report the measured count and wall time per verification.

Anomaly rule: if OpenSSL and the C++23 twin agree with each other but not with ACVP, log it as an anomaly first (possible vector-set issue); never resolve by majority.
