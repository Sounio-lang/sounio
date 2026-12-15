<!-- docs:meta
topic_id: repo.docs.gpu.receipts.2026-12-15-pireus-l4-guarded-d-39162
authority: repo_only
audience: users
last_validated: 2026-12-15
validated_by: slurm-39162-39167
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.gpu.receipts.2026-12-15-pireus-l4-guarded-d-39162
-->

# D with guarded Q18 lifting and Q20 fallback

The [guarded implementation](../../../scripts/benchmarks/pireus_lift_l4/README.md)
matched Q20 at all sampled states and recovered the starting states on
NVIDIA L4 sm_89 (Slurm 39162, COMPLETED 0:0, 34 seconds). Q20 alone was
faster in both directions. The standalone PTX witness uses a predicated
coefficient selection on a shared 64-bit arithmetic path. The compiler
checks the Sounio API, not the separately emitted PTX.

## Domain and checks

The two panels share 256 centered SplitMix64 streams 768–1023, live D
cross-before shear at 2/32, and b0 = 5. Initial doubled adaptation states
are (−9, 2, −6, 5) and (262149, 2, −6, 262147). The latter forces both
[first odd mismatches](2026-12-15-pireus-q18-q20-bounds.md) at step one
of stream 768. Without fallback, 256 of 256 stress lanes disagreed with
Q20 at the first step, versus zero normal lanes.

For each method, all 2560 compressed GPU endpoints agreed exactly with
the independent C Q20 oracle at 1, 250, 4000, 1M and 10M steps. All 2560
inverses per method returned to the seed. GPU checks include parity and
physical bounds. No full intermediate GPU trace was collected. The
normal CPU 1M and 10M endpoints also matched all 512 archived Q20
checkpoints from job 39116.

The CPU oracle counted the following sites along 256 × 10M forward
stress steps. These are logical fallback decisions, not branch profiler
counts. No normal inputs exceeded either cutoff.

| Sites | Above cutoff | Q18 differs from Q20 on this input |
|---|---:|---:|
| 4/5 | 718047608 | 143620878 |
| 2/3, both applications | 919598983 | 306527395 |
| Total of 7680000000 guarded sites | 1637646591 | 450148273 |

The rebuilt Madaros (CPU job 39167, COMPLETED 0:0) ran the mixed
recurrence test over five states, 4096 steps each, including negative,
even and intermediate-crossing inputs. E355 rejected overlarge forward
and inverse cutoffs. Existing bound, enumeration, E344 and E349 tests
passed. Both checked state limits are applied before committing the
physical state.

## Kernel throughput

Millions of updates per second from median CUDA event times over 21
measurements after two warmups, alternating method order. Round trip
counts both directions divided by the median of paired time sums.
4000 chains reuse streams modulo 256.

| Panel | Chains × steps | Method | Forward | Reverse | Round trip |
|---|---|---|---:|---:|---:|
| Normal | 250 × 4000 | Q20 | 685.698 | 665.205 | 675.347 |
| Normal | 250 × 4000 | Guarded | 677.125 | 603.573 | 638.217 |
| Stress | 250 × 4000 | Q20 | 685.728 | 665.177 | 675.325 |
| Stress | 250 × 4000 | Guarded | 677.169 | 603.410 | 638.172 |
| Normal | 4000 × 250 | Q20 | 10235.834 | 10057.934 | 10151.047 |
| Normal | 4000 × 250 | Guarded | 10087.153 | 9177.680 | 9613.905 |
| Stress | 4000 × 250 | Q20 | 10212.418 | 10038.548 | 10134.587 |
| Stress | 4000 × 250 | Guarded | 10103.459 | 9210.139 | 9628.717 |

Separately stored evidence (SHA-256)

    3ba3e3f5aaefd34d39b151cad956bccaf79e528595ae46dfcd29c058ae1b037d  gpu.log
    b1bed64b131e8d66696ed791b2cab6c58562dbd0a1c7e4abfc3ce795d1db199b  oracle.json
    317e5f96dda8ef025f0bc6e91fc4980681a341b8fe577cdaca414e987cded577  both.log
