# tools/slh_dsa: C2 layer-1 evidence tooling (claude lane)

ADR009 forbids Python in project tooling. The evidence harness is therefore Sounio.

| Superseded (kept in history) | Replaced by | Sub-command |
|---|---|---|
| `acvp_to_lines.py` | `c2_harness.sio` | `c2_harness acvp <acvp-dir> <out-prefix>` |
| `gen_openssl_corpus.py` | `c2_harness.sio` | `c2_harness gen <outdir> <openssl cmd...>` |
| `run_c2.py` | `c2_harness.sio` | `c2_harness run --work D --cli E --twin E --acvp-dir D --corpus F --jobs N --openssl CMD...` |

The three `.py` files are **superseded**. Evidence from job 35762 was produced with them
and does not count on its own; the Sounio rerun (see the receipt) is the evidence.
They are not deleted so the history of job 35762 stays reproducible.

Not ported (not Python): `sounio_slh_verify_cli.sio` (the Sounio verifier CLI, reads TSV on
stdin), `slh_dsa_twin.cpp` (independent C++23 verifier), `c2_slh_dsa_claude.sbatch`,
`c2_slh_dsa_port.sbatch`.

## c2_harness.sio design

- One binary, built with `SOUNIO_SOUC_ENGINE=madaros ./bin/souc compile`.
- Children (Sounio CLI, C++23 twin, OpenSSL) are started with `syscall6`: `fork`, `execve`,
  `wait4` polled with `nanosleep`. stdin, stdout and stderr of every child are separate files,
  so stdout is never merged with stderr.
- A timeout kills the child and is reported as `-(1000+n)` (n = the process' n-th timeout);
  any non-zero exit or timeout aborts the run, so a timeout is never a verdict and two
  timeouts are never equal. Exit 127 (execve failed) aborts too.
- Parallelism: `fork`ed workers read task indices from a pipe (4-byte records, dynamic queue)
  and write their own result file; the parent sums them (order independent).
- `gen`: OpenSSL signs (`dgst -sign`, or `pkeyutl -sign` for the internal interface); Sounio
  never signs. The message/context byte stream is Python's `random.Random(20261206)`
  (MT19937: `getrandbits`, `randint`, `choice`) re-implemented, so message lengths, contexts and
  messages equal the Python-generated corpus. The 8 keys come from fixed 48-byte seeds
  (`genpkey -pkeyopt hexseed:`; byte = `(x >> 16) & 255`, `x = x*1103515245+12345 & 0x7fffffff`
  from `x0 = 7001+key`). SLH-DSA signing in OpenSSL is hedged (randomized) except with
  `deterministic:1`, used for vectors `i % 5 == 3`.
- `run --quick` / `--quick-allrnd` shrink the flip phase for local smoke tests only.
