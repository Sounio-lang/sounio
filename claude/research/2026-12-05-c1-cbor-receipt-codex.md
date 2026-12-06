# C1 canonical CBOR receipt · founder amendment · 2026-12-05

**Latest result, 2026-12-06.** The integrated `main` AGY source (`0b5b0aa9`, PR #3850) replayed identically against Codex under both the Sounio and C++23 harnesses in Slurm job 35717. See [Integrated-source replay](#integrated-source-replay), [Harness port](#harness-port), and [A2 results](#a2-results). Earlier sections record the pre-A2 runs.

**P1′ and P1b′ held.** The default strict Sounio decoder and its independent C++23 twin each reproduced all 26 declared canonical vectors byte for byte. Both agreed on all 1,777 verdicts and every output byte. Each accepted 988 cases and refused 789 with empty stdout.

| Evidence | Pre-amendment job 34285 | Amended job 34317 |
|---|---:|---:|
| Strict canonical vectors reproduced | 20/26 | 26/26 |
| Additional strict CBOR fields reproduced | 84/206 | 206/206 |
| COSE envelopes structurally reproduced | 212/212 | 212/212 |
| Archive alias, vectors and additional fields reproduced | 232/232 | 232/232 |
| Generated cases accepted / refused | 300 / 496 | 312 / 789 |
| All cases accepted / refused | 848 / 624 | 988 / 789 |
| Verdict or output disagreements | 0 | 0 |

Both parsers now check the initial major-type-7 byte and accept exactly f4, f5 and f6. The archive CLI remains a compatibility alias. The harness requires every declared vector to pass and compares actual bytes on acceptance. C4 signed-object policy remains a separate qualification.

## Corpus continuity and controls

The prediction file was updated before the amended instruments ran. Its SHA-256 at that point was `635e7ae3aa461b2c9aaa4ee4ba05bc5461690c041cde0c87ef9eee858e7b34c5`. The submitted stage contains a byte-identical copy. All 42 pinned protocol inputs matched their previous checksums.

The seed remains `0xc1cb0526`. We verified the original 1,472 case identifiers, modes, order and wire inputs against the amended corpus. Five old generated expectations changed from refusal to acceptance. Of those original cases, six canonical vectors, 122 additional CBOR fields and the five generated cases changed verdict as required. The other 1,339 had identical verdicts and output digests in both runs. The original and amended corpus hashes are `96f3b3ce40aa6f70164b46199a59c5f587d79a4b64256424c44ac98d267856a3` and `f2f3e0a5f42740f546f5d870bda0010b39a5a40a7d77fb7817e2fd793aaeafcb`, respectively. Regenerating the amended corpus reproduced the TSV exactly.

All 305 appended strict cases passed their expected verdict and byte checks, with 7 accepted and 298 refused. They cover every immediate simple value, all 256 arguments following f8, undefined, reserved heads, break, and half-, single- and double-precision float examples. Nested map, array and tag cases exercised the three accepted values. Duplicate keys, out-of-order keys and trailing bytes still produced refusal. The full corpus contains 1,101 generated cases with 1,035 distinct generated input byte strings.

## Amended execution

Slurm job 34317 completed in 17 seconds with exit 0 on `gpuorangefs-multi-r740-proxmox`, using partition `cpu-hpc`, QOS `normal`, and node-local XFS scratch on `/dev/nvme0n1p2`. The submission excluded `dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox`. The check and native compile both printed `Madaros v0.80.0 -- the Sounio self-hosted compiler`. The materialized compiler SHA-256 was `f0d1df244dee8e05fb51bd7d566356b8b17562e595eaa8fdc337a65fd8ff3347`. The standard-library-only twin was built with GCC 14.2.0 on the client and staged as a static executable.

```sh
SOUNIO_SOUC_ENGINE=madaros ./bin/souc check tools/c1-cbor/cbor.sio
g++ -std=c++23 -O2 -static -Wall -Wextra -Wpedantic -Werror tools/c1-cbor/twin.cpp -o cbor-twin
perl tools/c1-cbor/corpus.pl "$protocol" > corpus.tsv
/usr/local/bin/sbatch --parsable tools/c1-cbor/run.sbatch
# In the allocation, after checking the stage manifest
SOUNIO_SOUC_ENGINE=madaros ./bin/souc compile tools/c1-cbor/cbor.sio -o ./cbor-sio
perl tools/c1-cbor/compare.pl corpus.tsv ./cbor-sio ./cbor-twin "$run"
# On the client, with the returned binaries
tools/c1-cbor/verify-fixtures.sh "$protocol/vectors/loom-uneq-bridge-v1.json" "$run/cbor-sio" "$run/cbor-twin"
```

The existing request and result ES256 signatures both verified over the amended instruments' identical Sig_structure bytes. Both payload mutations failed verification. **signatures_created=0.** Cross-provider agreement remains unestablished.

The local check repeated the previously recorded E-SRB-000 advisory. No new anomaly, compiler crash, corpus mismatch or process failure occurred. The worktree base is `330dd76216d228cdcfc9c96d068922f65cde8a0e`. The amendment is uncommitted because the founder's Git identity is unset. No issue, PR or push was made.

## Amended artifact hashes

The 55-entry `ARTIFACTS.sha256` at the CephFS output root has SHA-256 `a5677f283970e04e07184bfb7a3d278a7b194cbd1785c99a72892f09278aa856`. It includes the new evidence and the detached seal for the historical snapshot. The submitted stage contains its own per-file manifest. The output root is `/var/lib/cephfs-slurm/training/claude/c1-codex/`.

| Artifact | SHA-256 |
|---|---|
| Sounio source | `294f10e4399ee28b50f1deb74b4a03c7540d012c9b3e5a98dd3f9d9f53f1c904` |
| C++23 source | `1afde9529bf7365c95bd3f96bc3eaf05624e3096c05eb448a7056ac8b9aabdcb` |
| Sounio executable | `2cf22cba572301d9fe67c35afc399897de3be14351e55c1b68e0e74d80438edc` |
| C++23 executable | `6a8c28e1324ad16779e596772e42f9d0f2dc6282db5d1c12d719745ee72cc3f5` |
| Per-case results | `5a6282d66ca63f6b7ecc7a1e5f4e067355abf4ae4297709274253741dbbba795` |

Verify both generations from the output root.

```sh
sha256sum -c RECEIPT.sha256 && sha256sum -c ARTIFACTS.sha256
(cd pre-amendment && sha256sum -c RECEIPT.sha256 && sha256sum -c ARTIFACTS.sha256)
```

## Pre-amendment run

The remainder records the original result and predictions. The original files, receipt and checksums can be read and verified under `pre-amendment/`. Relative artifact paths in this historical account refer to that snapshot.

**P1 failed for strict vector reproduction. P1b held.** On 1,472 executions per instrument, Sounio and the independent C++23 twin agreed on the verdict and every output byte. Each accepted 848 cases and refused 624. Every refusal produced empty stdout. The strict decoder reproduced 20 of 26 declared canonical vectors. Six contain CBOR simple values outside the requested subset. The subsequent opt-in archive mode reproduced 26 of 26.

**Commit and environment.** Worktree base `330dd76216d228cdcfc9c96d068922f65cde8a0e`, branch `wip/c1-cbor-codex`. Implementation and receipt are uncommitted. This checkout had neither `git user.name` nor `git user.email` configured and `git var GIT_AUTHOR_IDENT` failed. No PR, issue or push. The client was `t560-proxmox`. Jobs 34281, 34282 and 34285 ran on `dl380-dl380-proxmox` using the `cpu-hpc` partition, normal QOS and node-local XFS scratch. All three completed with exit 0. No other provider's outputs were inspected.

**Compiler.** The check and compile logs report `Madaros v0.80.0 -- the Sounio self-hosted compiler`. The materialized, repository-distributed x86-64 ELF has SHA-256 `f0d1df244dee8e05fb51bd7d566356b8b17562e595eaa8fdc337a65fd8ff3347`. This is the shipped compiler. GCC 14.2.0 compiled the standard-library-only C++23 twin on the client as a static executable. Slurm ran both executables on the same bytes.

### Corpus and predictions

| Case group | Accepted | Refused | Outcome |
|---|---:|---:|---|
| Strict, declared `canonical_hex` | 20 | 6 | Every acceptance byte-identical. P1 missed six. |
| Strict, additional `*_cbor_hex` occurrences | 84 | 122 | First unsupported item was false in 50 and null in 72. |
| Strict CDDL, `*_cose_hex` occurrences | 212 | 0 | Every envelope byte-identical, including structurally valid altered-signature fixtures. |
| Archive, same declared vectors | 26 | 0 | Every output byte-identical. |
| Archive, same additional CBOR fields | 206 | 0 | Every output byte-identical. |
| Generated, all entrypoints | 300 | 496 | All predetermined controls passed; random inputs were checked for differential agreement. |

The generated corpus used xorshift32 with seed `0xc1cb0526`. Its 796 rows contained 739 distinct input byte strings. The default strict decoder alone received 718 generated rows, 673 distinct byte strings, with 245 accepted and 473 refused. P1b also held on the initial 748 generated rows before the archive work. The original 1,192 rows are a byte-identical prefix of the final corpus. Corpus SHA-256 was `07372832a70aedfb697efabc25e870e5b23bb55c77e1d139ff72aca727b56417` initially and `96f3b3ce40aa6f70164b46199a59c5f587d79a4b64256424c44ac98d267856a3` finally. The generator reproduced the final TSV exactly on a second invocation.

The refusal portion of P1 held for every tested class. Coverage included non-minimal heads with complete bodies, all four indefinite container/string forms, duplicate and unordered compound keys, trailing bytes, truncation, reserved additional information 28–30, foreign tags and oversized inputs. Both accepted a 69,632-byte structurally valid Sign1 envelope and refused its 69,633-byte neighbor. Both accepted 69,631 nested singleton arrays around a scalar. Full-width positive and negative integer arguments ran through the 8-byte path. A minimal 8-byte length denotes at least 2³² elements or bytes, so all such length cases necessarily exceed the object limit. The bytewise mixed-key control accepted `a21818002000` and refused `a22000181800`.

| Refused declared vector | First out-of-profile byte, zero-based offset |
|---|---|
| epistemic-blocker-permission-required-v1 | 535, f5 (true) |
| epistemic-blocker-source-unavailable-v1 | 527, f5 (true) |
| forget-completion-destroyed-v1 | 258, f6 (null) |
| forget-completion-incomplete-v1 | 258, f6 (null) |
| membership-manifest-v1 | 26, f6 (null) |
| merge-proposal-v1 | 348, f6 (null) |

### Sources and verification boundary

Read-only protocol root on the client was `/home/devsounio/uneq-res010-runtime-entry-20260910/image-v3/root/app/protocol`. Its parent `candidate.json` pins the protocol origin to `ea4cc5ea3d905c0ac80f2fe43fb2a6f4b80f1359` and has SHA-256 `060a3323c1b81992cb1ba51fdd05e3e728c69b703aaaf2f4dba443c168d3cba8`. All 39 vector JSON files, the CDDL, bootstrap twin and LAB-001 AAD specification matched their snapshot hashes. The source manifest lists the 42 hashes. The extraction traversed explicit canonical/CBOR/COSE hex fields, including arrays, in 38 JSON files. The remaining file, `pure-durable-lane-v1.json`, supplies semantic cases with no such wire field. The receipt counts occurrences rather than unique archived objects.

The Sounio encoder produced the four-element Sig_structure with protected bytes, AAD and payload preserved independently. The twin agreed on all 50 positive and 6 negative generated encoder controls. In a separate public-key-only test on the client, OpenSSL verified the archive's existing LAB-001 request and result signatures against both instruments' identical bytes using the fixture keys and the specified `UNEQSELF/LOOM/BRIDGE/V1` AAD. Both one-byte payload mutations failed verification. **signatures_created=0**. ES256 curve arithmetic was exercised through OpenSSL. Trust-chain/authority admission, an in-language ES256 primitive, exhaustive correctness and cross-provider agreement remain unestablished.

### Commands and anomalies

From the repository root, the core commands were

```sh
SOUNIO_SOUC_ENGINE=madaros ./bin/souc check tools/c1-cbor/cbor.sio
SOUNIO_SOUC_ENGINE=madaros ./bin/souc compile tools/c1-cbor/cbor.sio -o ./cbor-sio
g++ -std=c++23 -O2 -static -Wall -Wextra -Wpedantic -Werror tools/c1-cbor/twin.cpp -o cbor-twin
perl tools/c1-cbor/corpus.pl "$protocol" > corpus.tsv
/usr/local/bin/sbatch --parsable tools/c1-cbor/run.sbatch
# Inside the allocation, after checking all staged hashes:
perl tools/c1-cbor/compare.pl corpus.tsv ./cbor-sio ./cbor-twin "$run"
# On the client, using byte-verified copies of the returned executables:
tools/c1-cbor/verify-fixtures.sh "$protocol/vectors/loom-uneq-bridge-v1.json" "$run/cbor-sio" "$run/cbor-twin"
```

The submitted script declares `--exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox`. The retained `stage.tar` is sufficient to repeat the final submission. It contains the compiler launchers, compressed compiler, materialization scripts, instruments, harness, corpus and their internal hash list. The two preceding stage archives preserve the inputs used in 34281 and 34282. Jobs 34282 and 34285 yielded identical Sounio and twin executables and identical `results.tsv` and `disagreements.tsv`.

- A01. Before the twin existed, input `8340404100` in Sounio `sig` mode initially returned the original bytes. An argv probe showed Madaros excludes the executable from `arg_count()`. Correcting the index yielded `846a5369676e61747572653140404100`. The witness is in the corpus.
- A02. Strict/archive type mismatch falsified P1 as recorded above. Archive mode was added after observation. The original prediction and strict corpus expectations were preserved.
- A03. Worker path probe 34279 failed with signal 53 using the client mount spelling. Probe 34280 succeeded with the documented worker mount `/orangefs/training` and showed that node lacked a C++ compiler. The short static twin build ran locally.
- The client compiler wrapper emitted an advisory E-SRB-000 for its science-boundary closure parser. The actual Madaros checks, native builds and runtime tests succeeded. No compiler crash or capacity wall was observed on this instrument. No Sounio/C++ disagreement occurred. The comparison harness persists the full input and both outputs before classifying a disagreement.

### SHA-256 inventory

All paths below are relative to the saved `pre-amendment/` directory. The retained `ARTIFACTS.sha256` has SHA-256 `4a223a320356d0cf0229b96012faa9d6d8fb3c83a1175cfbb83b85a551f28826`. The detached `RECEIPT.sha256` seals this receipt and the inventory. Verify both with `sha256sum -c RECEIPT.sha256` and `sha256sum -c ARTIFACTS.sha256` from that directory.

```text
1f187b9b0dbc51a24b2bbc3fffca6844031e6c97d45fab131427bd6927ff1711  ./2026-12-05-c1-cbor-prediction-codex.md
bd9608d6b537e5c039b9bc51c20866ab0ebc01e0b3c1aec0eded73e72408e72d  ./client-check.log
96f3b3ce40aa6f70164b46199a59c5f587d79a4b64256424c44ac98d267856a3  ./corpus.tsv
8b01a67bbcc477577d74ebd49d377e1e7bbdfb8d936c6b25e1ebc90ceb804ad3  ./path-34280.log
cd5c6dc8e0a2835878d9f45670140aa6af37c96cc77c3f842d320377e0fdddad  ./run-34281/cbor-sio
8d0f06c95366c21b78cfa07cf816c45310dc86ff75af1c97aef44f9a7bd0e8b1  ./run-34281/cbor-twin
fdaf44750b728b105272745d6da404046dc2691f7202c41c98e354abfd472403  ./run-34281/check.log
15362e25dcc8237f2e9625ec15001c5c3d299051fdc5c125b646de137e8e9b81  ./run-34281/compile.log
009143fd4f488fab54913936313ff2e30f475c802ada56b4f41e6ae4d4683fe5  ./run-34281/counts.txt
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  ./run-34281/disagreements.tsv
2b45d1ff09a178ba33a0c6376ed6761d838e642b10060d52896681617d59f4c8  ./run-34281/results.tsv
b5cdf4fc34c1cb5a5f60f8c507c81376e4e5977aeb40e8cea0ba48eff01ac174  ./run-34282/cbor-sio
9e144e4158cf3465a0b4165e1052bbe3c00568fabba66666274fd1b3be01920e  ./run-34282/cbor-twin
fdaf44750b728b105272745d6da404046dc2691f7202c41c98e354abfd472403  ./run-34282/check.log
15362e25dcc8237f2e9625ec15001c5c3d299051fdc5c125b646de137e8e9b81  ./run-34282/compile.log
e1ca11158b893d9dc96a4a00e5c620638557fbc8957b5ce0cf24262479f95f3b  ./run-34282/counts.txt
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  ./run-34282/disagreements.tsv
84eaf07bbb7db4c0d0c02eb361fffa44d9f92310900b37e16e21b85e18661065  ./run-34282/results.tsv
b5cdf4fc34c1cb5a5f60f8c507c81376e4e5977aeb40e8cea0ba48eff01ac174  ./run-34285/cbor-sio
9e144e4158cf3465a0b4165e1052bbe3c00568fabba66666274fd1b3be01920e  ./run-34285/cbor-twin
fdaf44750b728b105272745d6da404046dc2691f7202c41c98e354abfd472403  ./run-34285/check.log
15362e25dcc8237f2e9625ec15001c5c3d299051fdc5c125b646de137e8e9b81  ./run-34285/compile.log
0f697ca4d04e4bad38dcac188ebbe838d6f7001c3dd77af9ccd3aec0f7f8a5c8  ./run-34285/counts.txt
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  ./run-34285/disagreements.tsv
84eaf07bbb7db4c0d0c02eb361fffa44d9f92310900b37e16e21b85e18661065  ./run-34285/results.tsv
6a063a97f54e5f87b42eb4f6e44d1ac79ad9823398228a9ce0586c6dc4d23e25  ./slurm-34281.log
b0122889d54fd2efe70a95e75f710a859a90a98f696d6bc73c515cf4177662c6  ./slurm-34282.log
d4391eba41bf63feccc33ee095191df03fb68f25e17efa67389cb8ae2dd937a8  ./slurm-34285.log
5ea5644e632deae28a58bd30e698077ceb9213364ede6f10108cf33e9f5418bf  ./slurm-accounting.tsv
e543d310a88e692c9081f972b5593e0db26abf7041e9feba21fa768b6e2373b9  ./source-check.log
1c88bdb377a1762d0a19caf6fb3816641c535a11e410591fbcb15ad17a286eaa  ./source-inputs.sha256
f33ca3a998ff0d9bbf13af295f64e78e8c6d244595ec1b2472ac393c5a131a46  ./stage-34281.tar
211728e45959edb578daf1737d85ed918e54231793ed1858662fe31b107b868b  ./stage-34282.tar
d2e730966f5798e9c718379f72da6ce363b1ae8eb565b7a460b9161651c99c1a  ./stage.tar
556367c329a0eaeec4a7d5a5190163eb71368777c0c0159bff9e59977bae14a0  ./tools/c1-cbor/README.md
60438e0790ff8cc1f8e2a27908627cc929a1070184bf35b90903c4d5182dd213  ./tools/c1-cbor/anomalies.md
11e036988cc9538cf5efbe210b9c6adeaea074ff1070e7da2992bf0c9dd4b9a9  ./tools/c1-cbor/cbor.sio
e5cd364895f89fe7bc9abe60a3a9e5bcdd5489dab98958cd246fc6a3fb077ddb  ./tools/c1-cbor/compare.pl
0e13d208ab4fbebd6b9da5c8a4f49c7019441568575826a1c33cfed6a8bf6d96  ./tools/c1-cbor/corpus.pl
b234cee711cb0c0c29844f6e4afa8a49fe22a331d223870e502308ed108ec055  ./tools/c1-cbor/run.sbatch
cb473316dba872e4c079cac09cc57f2f502f93ca55d7c6969d3e2358497bf5a8  ./tools/c1-cbor/twin.cpp
6f5290b61af3767f04ded1f976b7d0c23754adc690974c947f60f05284b95583  ./tools/c1-cbor/verify-fixtures.sh
cc96a67a98b3990528122a0c878b26b344891dd468b0afbb524c35856a772d39  ./verify-es256.log
b516197e9e73c7145974b43a6fa589120458d8f8dbc1a5b411911173b426afad  ./verify-stage.sha256
```

## Cross-check prediction · recorded before inspection or execution

On the union of the two lanes' corpora and all 444 protocol vector fields,
the two independently written strict decoders will agree on every accept/refuse
verdict and every re-encoded byte. The same prediction covers their two C++23
twins. Each instrument will receive the same raw CBOR bytes in its general
strict decoding mode. Every disagreement will be logged with the complete
input hex and all four outcomes before adjudication.

### Cross-check result

**The prediction failed on four nested-tag inputs. All four builds reproduced all 444 protocol fields byte for byte.** Across 2,056 distinct strict inputs, all four accepted the same bytes on 892 inputs and refused 1,160. On the remaining four, both Codex instruments accepted and both AGY instruments refused. No common acceptance had a byte mismatch. No instrument crashed or timed out.

### Vector coverage

Both extractors opened all 39 JSON files under `/home/devsounio/uneq-res010-runtime-entry-20260910/image-v3/root/app/protocol/vectors`. The earlier **26** counts only top-level `canonical_hex` fields. Codex also extracted 206 CBOR fields and 212 COSE fields, including array elements, and originally ran the latter through its envelope check. AGY's **444** counts all three classes. This cross-check matched all 444 by **filename, JSON path and exact bytes** against both pinned extractors and the JSON files. There were 442 distinct byte strings. The file `pure-durable-lane-v1.json` was read and contributed zero wire fields. The 232 extra Codex archive-mode checks in the earlier receipt are repeats of the 26 and 206 fields.

The [exact vector inventory](2026-12-05-c1-cbor-vector-paths-codex.tsv) enumerates all 39 filenames, every selected JSON Pointer, both lanes' path notation, byte length, and wire SHA-256. Its SHA-256 is `bcb6af7efcd7e3e96df41edd5e63c73f7af07562335320f3ad6b6a88df833f27`. The CephFS copy is `cross-check/vector-paths.tsv`.

### Four-way agreement

Each implementation column gives accepted / refused. A unanimous acceptance requires identical output bytes. The first three rows are input occurrences. The distinct union removes repeats across and within those rows. The last row tests the encoder operation separately.

| Source | Cases | Codex Sounio | Codex C++23 | AGY Sounio | AGY C++23 | Four-way agreement |
|---|---:|---:|---:|---:|---:|---:|
| Protocol wire fields | 444 | 444 / 0 | 444 / 0 | 444 / 0 | 444 / 0 | 444 |
| Codex corpus, strict decode | 1,777 | 997 / 780 | 997 / 780 | 997 / 780 | 997 / 780 | 1,777 |
| AGY corpus, strict decode | 663 | 172 / 491 | 172 / 491 | 168 / 495 | 168 / 495 | 659 |
| **Distinct strict union** | **2,056** | **896 / 1,160** | **896 / 1,160** | **892 / 1,164** | **892 / 1,164** | **2,052** |
| AGY native Sig_structure triples | 31 | 31 / 0 | 31 / 0 | 31 / 0 | 31 / 0 | 31 |

Each strict occurrence ran in a fresh process for each of the four executables. The common entrypoint was the Codex CLI with no arguments and AGY's `CBOR` command. This explains the difference between the 997 / 780 here and the 988 / 789 in the earlier Codex run, which used the operation selected by each row. AGY supplied 632 raw decoder inputs and 31 triples of protected bytes, AAD and payload. For the decoder comparison, each triple was transported as the same canonical three-bstr array to all four executables. The 31 triples also ran through all four native Sig_structure encoders and matched the independently framed expected bytes. In total, 2,880 of 2,884 strict occurrences agreed. Duplicate occurrences produced consistent outcomes. `signatures_created=0`.

### Anomalies logged before adjudication

| AGY case | Complete input hex | Codex Sounio and C++23 | AGY Sounio and C++23 |
|---|---|---|---|
| c387 | `81d200` | Both emitted `81d200` | Both refused |
| c388 | `a100d200` | Both emitted `a100d200` | Both refused |
| c389 | `d2d200` | Both emitted `d2d200` | Both refused |
| c390 | `d281d200` | Both emitted `d281d200` | Both refused |

The harness flushed the input and all four outcomes to `run-34764/anomalies.tsv` at comparison time. The witnesses put tag 18 inside an array, a map value, another tag or a tagged array. At the pinned commits, Codex checks the tag number in `tools/c1-cbor/cbor.sio:154` and `tools/c1-cbor/twin.cpp:82`. AGY also requires an empty container stack in `stdlib/crypto/cbor.sio:418` and `tools/cbor_c1/cbor_twin.cpp:347`. AGY's corpus labels all four as refusals. The signed-lab-manifest payload profile explicitly prohibits nested tags in `protocol/spec/signed-lab-manifest-v1.md:49`. The C1 brief specifies refusal of non-18 top-level tags and does not explicitly settle nested tag 18 for a *general strict decoder*. Both pinned implementations were tested as written. Agreement on that general rule remains open.

### Rebuild and readback

The client extracted Codex `abb6af9b0b16f190cc655945a9a43c89b3af7b04` and AGY `1ab32877fcf1a1fe8150de4653f329685043f1c4` with `git archive` into scratch. Both Sounio CLIs were checked and compiled with `SOUNIO_SOUC_ENGINE=madaros ./bin/souc compile SRC -o OUT`. Both banners were `Madaros v0.80.0`. Both twins used GCC 14.2.0 and C++23. The exercised Sounio binaries reproduced the original published hashes. During build verification, setting an explicit absolute `SOUNIO_STDLIB_PATH` yielded a different AGY ELF hash. Repeating the build with normal repo-relative resolution reproduced the AGY artifact exactly; this was the executable used. AGY's dynamically linked C++ build also reproduced its published hash. Both executed C++ twins were statically linked from the pinned sources for the worker.

Both prior manifests verified. Re-extracting the Codex corpus and AGY vector TSV gave byte-identical files to the original lane outputs. One Slurm job, 34764, ran the comparison on node-local XFS scratch on `dl380-dl380-proxmox`, partition `cpu-hpc`, QOS `normal`, with both prescribed node exclusions. It completed in 20 seconds, exit 0. That exit records completion of the comparison, including the four disagreements.

The new CephFS evidence is under `/var/lib/cephfs-slurm/training/claude/c1-codex/cross-check/`. Its `SHA256SUMS` has SHA-256 `42f7e0c44f8fdce868df5757ef94de847794854a642ad9256169df884ceb5b33`. It covers the pre-run prediction, compiled stage, input manifest, job script, logs, vector inventory, per-occurrence results, anomaly log and summary. The stored stage and the [comparison harness](../../tools/c1-cbor/cross-check.pl) reproduce the test. The per-case results SHA-256 is `1bdedc63bd66ddfe1e7a08d3ad982cb5ac7bb9c473abca529a9a6c666178a76f`. The anomaly log SHA-256 is `939eed742ceb7482c47d3369dca1ad84e6601b6914f545ce57e222ce2445f748`.

## A2 results

**P1b″ held.** Slurm job 34804 found unanimous verdicts and identical bytes on every acceptance across all 2,056 distinct inputs from job 34764. All four implementations refused each previously disputed input. The 11 added Codex rows brought the distinct union to 2,063. The entire expanded union passed.

| Cohort | Cases | Accepted by all four, byte-exact | Refused by all four | Disagreements |
|---|---:|---:|---:|---:|
| Frozen pre-A2 strict union | 2,056 | 892 | 1,164 | 0 |
| Expanded strict union | 2,063 | 895 | 1,168 | 0 |
| Official protocol field occurrences | 444 | 444 | 0 | 0 |
| Native Sig_structure triples | 31 | 31 | 0 | 0 |

The 444 vector occurrences are included in the strict union. The final row compares the encoder operation separately. Each strict occurrence was rerun in a fresh process for each executable. The corpus retained the first 1,777 Codex rows byte for byte. All pre-A2 inputs, identifiers and AGY outcomes matched the prior per-case results. Exactly four pre-A2 occurrences changed verdict in the Codex instruments.

| Pre-A2 AGY ID | Complete input hex | Pre-A2 Codex / AGY | A2, all four |
|---|---|---|---|
| c387 | `81d200` | Accept / refuse | Refuse |
| c388 | `a100d200` | Accept / refuse | Refuse |
| c389 | `d2d200` | Accept / refuse | Refuse |
| c390 | `d281d200` | Accept / refuse | Refuse |

The Sounio decoder checks container depth when it encounters a tag. The C++23 twin checks the token's starting offset. Tag 18 must start the top-level item. The corpus now includes the four witnesses plus nested map keys, an array inside a map value, a map value inside a root tag, and a later array element. Positive controls exercised a root tag around a map, a root tag around a byte string containing `d200`, and an untagged map with the same opaque bytes. All four builds passed all 11 expectations. No new anomaly, crash or timeout occurred.

### Build, execution and artifacts

The prediction was written to the prediction file and copied to `a2/prediction-before-code.md` before the decoder edits. Its SHA-256 is `3b6451be24b6cf9c77336a4cf504e589c27bc130fc894a004e90b52e65a70cfd`. Codex code started at `4b0b24a3e2543dea89a82d17bc42c5b0a52bb3bc`. Both original Codex executables were observed accepting the four witnesses before the fix. The AGY executables came from the hash-verified stage of job 34764, from commit `1ab32877fcf1a1fe8150de4653f329685043f1c4`.

Codex Sounio was checked and compiled with `SOUNIO_SOUC_ENGINE=madaros ./bin/souc compile tools/c1-cbor/cbor.sio -o OUT` after a separate `./bin/souc check`. Both logs report `Madaros v0.80.0 -- the Sounio self-hosted compiler`. The Codex C++23 build used `g++ -std=c++23 -O2 -static -Wall -Wextra -Wpedantic -Werror`. The four-way harness, four executables, before/after corpus inputs and baseline per-case results are in the A2 stage.

| Executed instrument | SHA-256 |
|---|---|
| Codex Sounio | `16f653af7040d1f7c19d64cf26e86b18925e128633a893e13a54b08ff493e7a1` |
| Codex C++23 | `668f56dfcb2b29ec2b149204562e7f47828cb71ac5993ac45fe4aa78a1a38f99` |
| AGY Sounio | `17ef7a365694b80d0bbcbb03f6b4f1c6266e1b42622b2d0ccea89883e85d7bb8` |
| AGY C++23 | `6337882dcbd2d3fe18b11d95af5b27b4c359cd00ffff34dc1ee8a72b88e95b0d` |

The single A2 submission was `/usr/local/bin/sbatch --parsable /var/lib/cephfs-slurm/training/claude/c1-codex/a2/run.sbatch`. Job 34804 used the `cpu-hpc` partition, normal QOS and node-local scratch on `dl380-dl380-proxmox`, with both prescribed node exclusions. It completed in 24 seconds, exit 0. In that allocation the four-way harness ran 2,895 strict occurrences and 31 native encoder cases per executable. The same job ran all 1,788 Codex corpus rows in their original CLI modes on both Codex builds, with 991 accepted, 797 refused and zero expectation failures. Both existing bridge signatures verified in a separate client replay, and both payload mutations failed verification. **signatures_created=0**.

The A2 corpus SHA-256 is `ece92aba5788b141a0ff83eb6d23f4d04de16cc7df7081e3ca594398482fdf2a`. The A2 evidence directory is `/var/lib/cephfs-slurm/training/claude/c1-codex/a2/`. Its 22-entry `SHA256SUMS` has SHA-256 `4be364e861a7a07bc6bcf81bf6bfc17776d077c322b6801b05ed913ae4d6467b`. The per-case `run-34804/results.tsv` hash is `bdc6a7b9a730007c1f76176f503df61749a8fe0d0a037fb9fc3341428ca8f1b5`. The prior receipt, original four anomaly rows, artifacts and manifests are preserved together under `pre-a2/`. Both generations can be verified from the output root.

```sh
sha256sum -c RECEIPT.sha256 && sha256sum -c ARTIFACTS.sha256
(cd a2 && sha256sum -c SHA256SUMS)
(cd pre-a2 && sha256sum -c RECEIPT.sha256 && sha256sum -c ARTIFACTS.sha256)
(cd pre-a2/cross-check && sha256sum -c SHA256SUMS)
```

## Harness port

**H1, H2, and H3 held (`ESTABLISHED`).** The C1 canonical-CBOR corpus generator (`tools/c1-cbor/corpus.sio`) and four-way/two-way conformance harness (`tools/c1-cbor/harness.sio`) were ported to Sounio compiled by Madaros alongside an independent ADR-009 C++23 harness twin (`tools/c1-cbor/harness_twin.cpp`), with zero Perl invocations in the measurement run. The legacy Perl scripts (`corpus.pl`, `compare.pl`, `cross-check.pl`) are marked superseded in `tools/c1-cbor/README.md` and retained in Git history for reproducibility of pre-port runs.

- **Commits and scope (`OBSERVED`)**: Base commit `eb329063f6104da2b13591574460f723393b832e`; exercised harness source commit `b71782028d9bc2069785b9657616f058e5d45a4e` on `wip/c1-cbor-codex`. `stdlib/`, `self-hosted/`, seeds, `lean_single`, `tools/c1-cbor/cbor.sio`, and `tools/c1-cbor/twin.cpp` were left untouched.
- **Execution (`OBSERVED`)**: Single Slurm job `35572` on `gpuorangefs-multi-r740-proxmox`, partition `cpu-hpc`, QOS `normal`, `--exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox`, node-local XFS `/tmp`, `COMPLETED` (`ExitCode 0:0`, `Elapsed 00:01:47`, `MaxRSS 538832K`).
- **Toolchains and process isolation (`OBSERVED`)**: Sounio check and native compile ran under `SOUNIO_SOUC_ENGINE=madaros SOUNIO_REQUIRE_COMMITTED_MADAROS=1 ./bin/souc`, reporting `Madaros v0.80.0 -- the Sounio self-hosted compiler` (`bin/madaros-linux-x86_64` SHA-256 `f0d1df244dee8e05fb51bd7d566356b8b17562e595eaa8fdc337a65fd8ff3347`). The C++23 harness twin was built statically on `t560-proxmox` with `g++ (Debian 14.2.0-19) 14.2.0` (`-std=c++23 -O2 -static -Wall -Wextra -Wpedantic -Werror`). Both harnesses spawn each tested executable in a fresh process via `pipe2` + `fork` + `execve` + nonblocking `poll` + `wait4`, keeping `stdout` strictly separate from `stderr` and assigning monotonic sequence IDs so two timeouts never compare equal.

### Verdicts (`ESTABLISHED`)

- **H1 (`PASS`)**: `run-35572/sio/results.tsv` and `run-35572/cpp/results.tsv` are byte-identical (`bdc6a7b9a730007c1f76176f503df61749a8fe0d0a037fb9fc3341428ca8f1b5`), as are `summary.tsv` (`506454e30bdb6aaa3b5b2d7274d91f35d22a8ee32d42907b7bd371a75977feec`), `anomalies.tsv` (`8698dfac2fa1d172fc1825ffc0b313be5ccf59af9df058f73e185cad8ee6d3db`), `prediction-audit.txt` (`645e78ca760dd590140cea6359ba4a1cb28a10d7febdf0d1e9d92c5462d12642`), and two-way `compare` `results.tsv` (`0d121cbcaf0e6f1ccb48ba92e036c0148001a81287be2e2c970868a477cfd2e1`).
- **H2 (`PASS`)**: Both four-way runs equal Perl `a2/run-34804/results.tsv` (`bdc6a7b9a730007c1f76176f503df61749a8fe0d0a037fb9fc3341428ca8f1b5`) byte for byte in format and row order (`reconcile-anomalies.tsv` empty beyond header, `a978d1ada9f47431aee6fa80924e46b5b59efe61d799262dc5d949885bd095c9`), confirming 2,063 distinct strict inputs, 895 accepted byte-exact by all four, 1,168 refused by all four, 0 disagreements, 444/444 protocol fields, and 31/31 `Sig_structure` triples (`signatures_created=0`).
- **H3 (`PASS`)**: `run-35572/corpus-sio.tsv` and `run-35572/corpus-cpp.tsv` both reproduce A2 `codex.tsv` byte for byte (`ece92aba5788b141a0ff83eb6d23f4d04de16cc7df7081e3ca594398482fdf2a`).

### Harness port artifact hashes (`OBSERVED`)

Evidence root: `/var/lib/cephfs-slurm/training/claude/c1-codex/harness-port/` (pre-port snapshot preserved under `pre-harness-port/`).

| Artifact | SHA-256 |
|---|---|
| Pre-code prediction (`harness-port/prediction-before-code.md`) | `6482980e37776ec823cda11916bea45ca93711539e1074dc189248048d72d3ff` |
| Sounio corpus generator (`tools/c1-cbor/corpus.sio`) | `250362f465fdb8497ccb5b8c25c199766ed1e6e00e963eefd91314a334cbbd82` |
| Sounio conformance harness (`tools/c1-cbor/harness.sio`) | `ceaef09e99f4efb0cc8b3f2f1b0118259e9054496b2d654d20174c4c8866fdab` |
| C++23 harness twin (`tools/c1-cbor/harness_twin.cpp`) | `b61c608aafddd9c70bae6820f1cdc6d375e679a042a78c20de6f501ac75f2236` |
| Slurm script (`tools/c1-cbor/run.sbatch`) | `3d2cd6012dba7828a6818a19707eea2ebbc0178b24725cf1bdba7a23f7e16b10` |
| Compiled `corpus-sio` (`run-35572/corpus-sio`) | `13da39279411f6a7a770f11e1a18774394cbb8a263e69d09c71eba662ed28c0e` |
| Compiled `harness-sio` (`run-35572/harness-sio`) | `f52dbad49ebe05ece38d7d28f6d566455d95e674cc9601638c4a952936c14fcb` |
| Compiled `harness-cpp` (`run-35572/harness-cpp`) | `0f820a9791179b2fa41a45a6f576ea08f60576f842d07915f2fb9a55c95e0a35` |
| Generated corpus (`run-35572/corpus-sio.tsv`, `corpus-cpp.tsv`) | `ece92aba5788b141a0ff83eb6d23f4d04de16cc7df7081e3ca594398482fdf2a` |
| Four-way results (`run-35572/sio/results.tsv`, `cpp/results.tsv`) | `bdc6a7b9a730007c1f76176f503df61749a8fe0d0a037fb9fc3341428ca8f1b5` |
| Two-way results (`run-35572/sio-two-way/results.tsv`, `cpp-two-way/results.tsv`) | `0d121cbcaf0e6f1ccb48ba92e036c0148001a81287be2e2c970868a477cfd2e1` |
| Slurm job log (`harness-port/slurm-35572.log`) | `770d60e673508e95a79c14eb3e1e228ef7ec6f17640de3177cf10d85c778aa16` |
| `harness-port/SHA256SUMS` (35 entries) | `2945465f87e53d64fb50d1de55b0dd8a91f65e3422c954c518bfa194bcf4902b` |
| Root `ARTIFACTS.sha256` | `19f07e51cd9d3f22b3999dbc3c665604d4af1b4f4adb231ebb005db1ad2a0c97` |

```sh
sha256sum -c RECEIPT.sha256 && sha256sum -c ARTIFACTS.sha256
(cd harness-port && sha256sum -c SHA256SUMS)
(cd a2 && sha256sum -c SHA256SUMS)
(cd pre-harness-port && sha256sum -c RECEIPT.sha256 && sha256sum -c ARTIFACTS.sha256)
(cd pre-a2 && sha256sum -c RECEIPT.sha256 && sha256sum -c ARTIFACTS.sha256)
(cd pre-a2/cross-check && sha256sum -c SHA256SUMS)
```

## Integrated-source replay

**R1 and R2 held (`ESTABLISHED`).** The integrated AGY implementation on `main` (PR #3850 merge commit `0b5b0aa9f633f2894251bd44812c88366fee35f0`, file commit `615a203ba558b42a74ea00377e99288fedf79232` for `stdlib/crypto/cbor.sio`, `tools/cbor_c1/sounio_cbor_cli.sio`, and `tools/cbor_c1/cbor_twin.cpp`) was built and replayed against the hash-verified Codex Sounio and C++23 executables of job 34804 on the A2 corpus using both `tools/c1-cbor/harness.sio` and `tools/c1-cbor/harness_twin.cpp`.

### Source comparison (`0b5b0aa9` vs `1ab32877`, `OBSERVED`)

- `stdlib/crypto/cbor.sio`: **byte-identical** (`80e571b2676933b80e1212baacaa52b56ef2adcbde67bc18d393edeceb084c2f`).
- `tools/cbor_c1/cbor_twin.cpp`: **byte-identical** (`dd846d7b499dcea54df653e6da9bda4dafa48e7adbb864e25f2617e639649d86`); the static GCC 14.2.0 build reproduced `6337882dcbd2d3fe18b11d95af5b27b4c359cd00ffff34dc1ee8a72b88e95b0d`.
- `tools/cbor_c1/sounio_corpus_gen.sio`: **byte-identical** (`1e994b3342d23c95e5a918cc9abb2e473c1f5054643c75b84c4fcf5067841506`).
- `tools/cbor_c1/sounio_cbor_cli.sio`: **NOT byte-identical** (`1ab32877`: `c48099f7ac481613da53791c355a596e020cbe6f052843b13270c229c412b6dd`; `0b5b0aa9`: `8df4ada85971590528e44ba9d5fd536067547ae858c5e7dea3d7a2892adc48c4`, rewriting the 8 module-global `CLI_*` initializers to inline struct literals; `stdlib/crypto/lib.sio` was also removed on `main`). Compiling `0b5b0aa9:tools/cbor_c1/sounio_cbor_cli.sio` with Madaros produced a new executable (`24bc7e6271130e1b31cbc461cdb7cc51fabda793ea631a4876e33f14d9c0cc9e`).

### Execution and verdicts (`OBSERVED` / `ESTABLISHED`)

- **Commits**: `main` `0b5b0aa9f633f2894251bd44812c88366fee35f0` (AGY sources) and `wip/c1-cbor-codex` `bb4da4a0e8066a8fc93ca4cd1d4b6923272a5f45` (`tools/c1-cbor/replay-main.sbatch` and pre-run predictions).
- **Slurm job**: `35717` on `dl380-dl380-proxmox`, partition `cpu-hpc`, QOS `normal`, `--exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox`, node-local XFS `/tmp`, `COMPLETED` (`ExitCode 0:0`, `Elapsed 00:01:13`, `MaxRSS 763176K`).
- **Compilers**: `Madaros v0.80.0 -- the Sounio self-hosted compiler` (`bin/madaros-linux-x86_64` `f0d1df244dee8e05fb51bd7d566356b8b17562e595eaa8fdc337a65fd8ff3347`) and `g++ (Debian 14.2.0-19) 14.2.0` (`-std=c++23 -O2 -static -Wall -Wextra -Wpedantic -Werror`).
- **R1 (`PASS`)**: `run-35717/sio/results.tsv` and `run-35717/cpp/results.tsv` are byte-identical (`bdc6a7b9a730007c1f76176f503df61749a8fe0d0a037fb9fc3341428ca8f1b5`), as are `summary.tsv` (`506454e30bdb6aaa3b5b2d7274d91f35d22a8ee32d42907b7bd371a75977feec`), `anomalies.tsv` (`8698dfac2fa1d172fc1825ffc0b313be5ccf59af9df058f73e185cad8ee6d3db`), and `prediction-audit.txt` (`645e78ca760dd590140cea6359ba4a1cb28a10d7febdf0d1e9d92c5462d12642`).
- **R2 (`PASS`)**: Both `results.tsv` files equal job `35572`'s `results.tsv` (`bdc6a7b9a730007c1f76176f503df61749a8fe0d0a037fb9fc3341428ca8f1b5`) byte for byte (`reconcile-anomalies.tsv` empty beyond header, `a978d1ada9f47431aee6fa80924e46b5b59efe61d799262dc5d949885bd095c9`), with 2,063 distinct strict inputs, 895 accepted by all four, 1,168 refused by all four, 0 disagreements, 444/444 protocol fields, and 31/31 `Sig_structure` triples (`signatures_created=0`).

### Integrated replay artifact hashes (`OBSERVED`)

| Artifact | SHA-256 |
|---|---|
| Pre-run prediction (`integrated-replay/prediction-before-run.md`) | `c962157f65456fcb90fa1cdcf3d2bb3887642b3eaf1073c350314888d9702e9b` |
| Replay sbatch (`tools/c1-cbor/replay-main.sbatch`) | `065d7e8ef47f50dd987cd74c784b7e14dc121cd656158f09d8bf8c081e67034f` |
| Codex Sounio (`build/codex-sio`, from job 34804) | `16f653af7040d1f7c19d64cf26e86b18925e128633a893e13a54b08ff493e7a1` |
| Codex C++23 (`build/codex-cpp`, from job 34804) | `668f56dfcb2b29ec2b149204562e7f47828cb71ac5993ac45fe4aa78a1a38f99` |
| Integrated AGY Sounio (`0b5b0aa9`, `run-35717/agy-sio`) | `24bc7e6271130e1b31cbc461cdb7cc51fabda793ea631a4876e33f14d9c0cc9e` |
| Integrated AGY C++23 (`0b5b0aa9`, `run-35717/agy-cpp`) | `6337882dcbd2d3fe18b11d95af5b27b4c359cd00ffff34dc1ee8a72b88e95b0d` |
| Sounio harness (`run-35717/harness-sio`) | `f52dbad49ebe05ece38d7d28f6d566455d95e674cc9601638c4a952936c14fcb` |
| C++23 harness (`run-35717/harness-cpp`) | `0f820a9791179b2fa41a45a6f576ea08f60576f842d07915f2fb9a55c95e0a35` |
| Four-way results (`run-35717/sio/results.tsv`, `cpp/results.tsv`) | `bdc6a7b9a730007c1f76176f503df61749a8fe0d0a037fb9fc3341428ca8f1b5` |
| Slurm job log (`integrated-replay/slurm-35717.log`) | `d82dee1725787ef0b1d1b661b6a63f98ec6393c4d9678df8059c36144c76dbec` |
| `integrated-replay/SHA256SUMS` (26 entries) | `b39be8eab6d3f1f151a227e7fa35c92f7c4935dd4c404e89dcf068609e93e6c4` |
| Root `ARTIFACTS.sha256` (66 entries) | `513d5e44a4d189be009a6851658d597fcb0d9c7ba78c2080fef852c018656207` |

### Manifest verification audit (`OBSERVED`)

Read-only `sha256sum -c` over every `RECEIPT.sha256`, `ARTIFACTS.sha256`, and `SHA256SUMS` under `/var/lib/cephfs-slurm/training/claude/c1-codex/` (47 manifests, 0 failures):

| Manifest | OK | FAILED |
|---|---:|---:|
| `ARTIFACTS.sha256` | 66 | 0 |
| `RECEIPT.sha256` | 8 | 0 |
| `a2/SHA256SUMS` | 22 | 0 |
| `cross-check/SHA256SUMS` | 21 | 0 |
| `harness-port/SHA256SUMS` | 35 | 0 |
| `integrated-replay/SHA256SUMS` | 26 | 0 |
| `pre-a2/` (5 manifests: root, `cross-check/`, `pre-amendment/`) | 125 | 0 |
| `pre-amendment/` (2 manifests: `ARTIFACTS.sha256`, `RECEIPT.sha256`) | 46 | 0 |
| `pre-harness-port/` (11 manifests, including nested `a2`, `cross-check`, `pre-a2`, `pre-amendment`) | 276 | 0 |
| `pre-integrated-replay/` (23 manifests, including all prior snapshots) | 594 | 0 |
| **Total (47 manifests)** | **1,219** | **0** |

```sh
sha256sum -c RECEIPT.sha256 && sha256sum -c ARTIFACTS.sha256
(cd integrated-replay && sha256sum -c SHA256SUMS)
(cd harness-port && sha256sum -c SHA256SUMS)
(cd a2 && sha256sum -c SHA256SUMS)
(cd pre-integrated-replay && sha256sum -c RECEIPT.sha256 && sha256sum -c ARTIFACTS.sha256)
```
