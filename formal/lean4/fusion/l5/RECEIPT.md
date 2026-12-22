# Line 5, step 1a · 2026-12-21

| Item | Record |
|---|---|
| Branch | formal/l5-rounding-bound |
| Verified origin/main base | 8f23004cee92bd3dd65cb88473dd85d6fc0f97df |
| Prediction | 56913cd250e4909d9c308ac493ddc273f6cb899e |
| Proof, guide and verification commit | 47b0e81600f349c6885815cf165aaf94695df3bb |
| Agent | Codex |
| Model | GPT-6 |
| Lean | 4.33.0, d8b18978322de05a8f3dba51ef03cf5461676c17 |
| Mathlib | db584cd6d46c92f209a44c0f1c829460d327499d |
| Evidence directory | /var/lib/cephfs-slurm/training/claude/l5-rounding-bound/ |

The preceding gpt-6.2-astra run was stopped for a model change. Its signed-off
prediction was already the only commit above origin/main and the worktree was
clean. I read it and agreed before any derivation, proof check or estimator run
in this continuation. The prediction remains unchanged as the first commit.
This receipt follows the measured commit so its hash can be recorded here.

## Result and limits

The real-arithmetic expressions for direct, endpoint, difference, tie, correction
and finite Jacobi joint means have conditional absolute bounds. The proof uses
outward interval evaluation and the observed finite mean, including differences
between real and floating branch choices. It covers the final width, absolute
coefficient amplification through nested nodes and optional upward rounding of
a/√3 on read. See README.md for the formula, status checks and storage contract.

The kernel proof assumes exact real square-root properties and outward endpoint
inequalities. The nearest-neighbour lemma justifies the endpoint method under
correct rounding. No binary64 backend, API status equivalence or translation
from Sounio source was mechanically verified. Tree propagation requires
enclosures of the exact weight metadata. No stdlib implementation was changed.
Where an exact execution refuses, no target exists. A finite width for every
successful floating execution is **NOT ESTABLISHED**. Ambiguous validity,
range failure, an inseparable denominator or a branch budget overrun must
leave the certificate unavailable.

## Prediction and anomalies

The prediction held in part. Sequential and correction cases certified with
separated divisors. Joint certification worked for both diagonal and rotated
examples. For the unit-diagonal matrix with off-diagonal 1−2⁻⁵² the small
eigenvalue enclosure reached zero, preventing division. At 1−2⁻³⁶ the error
was zero and the width was about 0.000680. Positive widths at exact results
and very loose estimates under cancellation occurred as predicted.

The expectation of several to tens of times nonzero error was optimistic for
the regular correction (130.56×). Direct gave 87.5× and diagonal joint 75×.
The near-proportional case reached about 2126×. On the switch fixture the
floating comparison took direct while the real comparison took difference.
No observed ratio was used in the proof. The tests are Python arithmetic
models with rational references, including a restricted two-axis joint oracle.
They do not measure Madaros or validate provenance guards.

## Execution

All Lean checks ran on Slurm. The development allocation included editing waits
and intermediate elaboration errors in the reciprocal, width and amplitude
proofs. The clean job used a fresh temporary directory, staged toolchain and
dependency archives from l5-joint, and the pinned sibling joint Lake files.
It checked the package revisions, ran Lean with warnings as errors, matched
every theorem and report, scanned for proof holes and ran the arithmetic
fixtures. MaxRSS is batch accounting including staging, sampled at one second.
The two jobs occupied 459 seconds altogether. Clean verification took 61 seconds.

```text
JobID|NodeList|Partition|Start|End|Elapsed|MaxRSS|State|ExitCode
48973|r740b-r740b-proxmox|cpu-hpc|2026-12-21T23:35:56|2026-12-21T23:42:34|00:06:38||COMPLETED|0:0
48973.batch|r740b-r740b-proxmox||2026-12-21T23:35:56|2026-12-21T23:42:34|00:06:38|7139612K|COMPLETED|0:0
48973.extern|r740b-r740b-proxmox||2026-12-21T23:35:56|2026-12-21T23:42:34|00:06:38||COMPLETED|0:0
48988|dl380p-dl380p-proxmox|cpu-hpc|2026-12-21T23:42:39|2026-12-21T23:43:40|00:01:01||COMPLETED|0:0
48988.batch|dl380p-dl380p-proxmox||2026-12-21T23:42:39|2026-12-21T23:43:40|00:01:01|10522972K|COMPLETED|0:0
48988.extern|dl380p-dl380p-proxmox||2026-12-21T23:42:39|2026-12-21T23:43:40|00:01:01||COMPLETED|0:0
```

## Clean run including every theorem and its axioms

```text
Lean (version 4.33.0, x86_64-unknown-linux-gnu, commit d8b18978322de05a8f3dba51ef03cf5461676c17, Release)
dl380p-dl380p-proxmox
4ea2640c726b84eee016e0d7f77c3637190b6ddea86bf2988667ad9e8bccbd4c  Rounding.lean
562d63696b70540afa5e93dbf818102f9680c7194c1d5ad8d511c05ae2928924  cases.py
Lean (version 4.33.0, x86_64-unknown-linux-gnu, commit d8b18978322de05a8f3dba51ef03cf5461676c17, Release)
'Fusion.L5.guard_le' depends on axioms: [propext, Classical.choice, Quot.sound]
'Fusion.L5.gain_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
'Fusion.L5.nested' depends on axioms: [propext, Classical.choice, Quot.sound]
'Fusion.L5.read_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
'Fusion.L5.domain' depends on axioms: [propext, Classical.choice, Quot.sound]
'Fusion.L5.diagonal' depends on axioms: [propext, Classical.choice, Quot.sound]
'Fusion.L5.amp_real' depends on axioms: [propext, Classical.choice, Quot.sound]
'Fusion.L5.bracket' depends on axioms: [propext, Classical.choice, Quot.sound]
'Fusion.L5.Root.mono' depends on axioms: [propext, Classical.choice, Quot.sound]
'Fusion.L5.product' depends on axioms: [propext, Classical.choice, Quot.sound]
'Fusion.L5.branch' depends on axioms: [propext, Classical.choice, Quot.sound]
'Fusion.L5.enclosure' depends on axioms: [propext, Classical.choice, Quot.sound]
'Fusion.L5.certificate' depends on axioms: [propext, Classical.choice, Quot.sound]
'Fusion.L5.accumulate' depends on axioms: [propext, Classical.choice, Quot.sound]
'Fusion.L5.seq_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
'Fusion.L5.correction_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
'Fusion.L5.joint_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
17 axiom reports verified
case path(float/real) mean abs_error width width/error
endpoint             vx=c              7 0 4.52971e-14 exact
direct               direct/direct     1.4 8.88178e-17 7.77156e-15 87.5
large-w              diff/diff         -3002399751580330 0.333333 26.5 79.5
near-proportional    diff/diff         -366666670.1811942 8.69009e-10 1.84774e-06 2126.3
switch               direct/diff       -6321.555316643457 3.69662e-06 0.000498609 134.88
tie-distinct         tie/tie           2 0 4.88498e-15 exact
tie-duplicate        tie/tie           2 0 1.33227e-15 exact
correction           correction        3.148367952522255 1.53065e-16 1.9984e-14 130.56
zero variance        correction        2 0 0 exact
diagonal             joint2            1.4 1.33227e-16 9.99201e-15 75
rotated              joint2            1.25 0 2.90878e-14 exact
ill-conditioned      joint2            2 0 0.000679858 exact
near singular NOT ESTABLISHED denominator
overflow NOT ESTABLISHED range
underflow NOT ESTABLISHED denominator
nested signed weights error 1.8626450937198058e-09 width 1.8626450937198064e-09
1000 exact rational arithmetic checks passed
```

## SHA-256 of evidence and source artifacts

Paths are relative to the evidence directory. The receipt excludes its own
digest. The shared and committed copies are compared byte for byte.

```text
a76aa40729e02bf3cfd9c574f684b16c60c59a43139a3a3aa1a305ce7996c9c0  PREDICTION.md
4ea2640c726b84eee016e0d7f77c3637190b6ddea86bf2988667ad9e8bccbd4c  Rounding.lean
562d63696b70540afa5e93dbf818102f9680c7194c1d5ad8d511c05ae2928924  cases.py
3203384472b52c4f856d4a71fe9cf28f632b7880bcad665d917a3bc329ff2cf1  README.md
66735b70e58a372f9efbab3d6f33974a8759a718a19a13184066a06941309205  verify.sbatch
a6ce9d3a1d392d68c3d5ba9da68ebc534b3bf1b394ed4c990b389559860a1dae  project.tar
1932838621397dc53d963c5752ab5d81a1b4a138b5a8bc2b398b56f71fed909c  slurm-48973.out
b3381f8a5f172ce99844dcd6e58b4dbcbb5bf0c4daaf140d6948e2bb7dd6863b  slurm-48988.out
2f11c6eeb38035e5a6860fbb8a4733841687cc845b957ce0d83cd37f1bfd13ec  dev.log
edbef9efe2f76b4b59aaf22a593c243f43031a243e9b0783bcf2bebe6382ac37  accounting.txt
```

## C++23 port verification · 2026-12-21

| Item | Record |
|---|---|
| Agent | Codex |
| Model | gpt-5.6-luna |
| Slurm job | 49626 |
| Allocation | `cpu-hpc`, QOS `normal`, node `r740b-r740b-proxmox` |
| Compile | `g++ -std=c++23 -O2 -ffp-contract=off -fno-fast-math cases.cpp -o cases` with assertions enabled |
| Lean result | 17 axiom reports verified; `Rounding.lean` unchanged |
| Fixture result | All fixtures passed; seeded rational loop passed 1000/1000 checks |
| Table comparison | `TABLE_MATCH bit-for-bit`; zero anomalies; no tuning performed |
| RNG result | The seeded MT19937/53-bit generator was reproduced; no input dump was required |
| Removed | `cases.py` |

The pre-run prediction expected every existing table row to match bit for bit.
The Slurm output matched every row in the table above, including all
`NOT ESTABLISHED` rows and the nested signed-weights line. The job completed
with exit code `0:0`, elapsed `00:01:08`, and batch MaxRSS `10539704K`.

SHA-256 of the new or updated branch files (the receipt digest is intentionally
excluded):

```text
98954c1c1c74b9e6f4e85422c65f2248f2d598dc94fbb7c88fabfafde85a4ebd  cases.cpp
a4ed4f10270ad4c63b41bd9ef7ab6730dc2d33960113d816d18a55e5e54ddeb6  PREDICTION.md
2a90fbd3c0dfb9f6ecf06598d88b6663a5efb907143985cee4152515f1ed8477  README.md
3ccdf6308c3c90a89dc59d419663324eaa8158258fc23e138597cf03bba57b08  verify.sbatch
dd91cca59eb1c4c9dc486ff4d893a61f4216dc9a97b4c55f51fc8077ba1fe73f  slurm-49626.out
```
