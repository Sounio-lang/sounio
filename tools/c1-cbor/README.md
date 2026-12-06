# C1 canonical CBOR

Both Linux executables read binary standard input. Success writes the entire
encoded result and exits 0. Refusal exits 1 with empty stdout. Invalid CLI
usage exits 64. I/O errors exit 74.

| Invocation | Input and result |
|---|---|
| No arguments | Round-trip one canonical unsigned/negative integer, byte/text string, array, map, tag 18, false, true or null. Tag 18 is allowed only at the root of the item. Text must be valid UTF-8. Compare entire encoded map keys lexicographically as unsigned bytes. |
| `sign1` | Round-trip the CDDL envelope and validate its embedded protected map, empty unprotected map, carried payload and 64-byte signature field. The payload and signature bytes are opaque. |
| `sig` | Read a canonical array of three byte strings containing protected bytes, external AAD and payload. Emit the canonical four-element COSE Sig_structure. |
| `archive` | Compatibility alias for the default strict decoder. |

Each invocation accepts at most 69,632 input bytes. The Sounio decoder uses an
explicit container stack and emits each decoded head anew. The C++23 twin
tokenizes the input, resolves subtree spans in reverse order and re-encodes the
resulting tree. Both defer output until the entire input passes.

Build from the repository root on Linux x86-64.

```sh
SOUNIO_SOUC_ENGINE=madaros ./bin/souc check tools/c1-cbor/cbor.sio
SOUNIO_SOUC_ENGINE=madaros ./bin/souc compile tools/c1-cbor/cbor.sio -o /tmp/c1-sio
g++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Werror tools/c1-cbor/twin.cpp -o /tmp/c1-twin
SOUNIO_SOUC_ENGINE=madaros ./bin/souc check tools/c1-cbor/corpus.sio
SOUNIO_SOUC_ENGINE=madaros ./bin/souc compile tools/c1-cbor/corpus.sio -o /tmp/c1-corpus-sio
SOUNIO_SOUC_ENGINE=madaros ./bin/souc check tools/c1-cbor/harness.sio
SOUNIO_SOUC_ENGINE=madaros ./bin/souc compile tools/c1-cbor/harness.sio -o /tmp/c1-harness-sio
g++ -std=c++23 -O2 -static -Wall -Wextra -Wpedantic -Werror tools/c1-cbor/harness_twin.cpp -o /tmp/c1-harness-cpp
```

The dated receipt in `claude/research` records the pinned protocol snapshot,
Slurm runs and full artifact hashes. Authoritative corpus generation,
two-way conformance and four-way cross-check runs use the Madaros-compiled
Sounio harness (`tools/c1-cbor/corpus.sio`, `tools/c1-cbor/harness.sio`) and
its independent C++23 twin (`tools/c1-cbor/harness_twin.cpp`).

The legacy Perl scripts (`tools/c1-cbor/corpus.pl`, `tools/c1-cbor/compare.pl`,
and `tools/c1-cbor/cross-check.pl`) are **superseded** by the Sounio and C++23
harness above; they are retained in the repository and Git history solely to
preserve reproducibility of pre-port runs (Slurm jobs 34281–34804). The
separate ES256 fixture check uses jq and OpenSSL verification with the
existing request/result public keys.
