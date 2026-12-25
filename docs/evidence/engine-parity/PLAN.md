<!-- docs:meta
topic_id: repo.docs.evidence.engine-parity.plan
authority: repo_only
audience: users
last_validated: 2026-12-25
validated_by: slurm-55681
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.evidence.engine-parity.plan
-->

# Engine parity recovery

## Reference and acceptance

Freeze the [December 25 run](https://github.com/Sounio-lang/sounio/actions/runs/51777273052)
at `7fb5dca1eb8c528c31e0e40cd84e4a8d8ea3a03d`. The 3,023 programs produced
2,052 byte agreements and 971 other results. The 1,011-row reference lost
370 rows and gained 330. The two sets share 165 paths, so there are 535
distinct paths to account for. In particular, 155 changed from NEITHER to
MADAROS-ONLY. A change of category still fails the gate.

1. Rebuild Madaros from the checkout. Preserve the independent lean_single
   seed, the corpus selector (including engine-specific programs), four
   workers, 8,000,000 KiB compiler limit, 120-second deadlines, byte comparison
   and repeated execution. Record compiler and child exit codes independently.
2. Join verdicts by program. Verify one result per selected path, distinguish
   newly eligible cases from known categories and require positive AGREE
   evidence before retiring any reference entry. Never bless a new failure.
3. Reproduce the Lorenz effect errors, memory exhaustion, implicit global
   aliasing and missing syntax separately. Preserve the scientific oracles,
   effect enforcement, negative tests and original exit checks. For disagreements
   inspect both outputs against the program's own contract.
4. After compiler changes recheck both fixed points, relevant subsystem gates
   and the full differential suite. Compare the final programs against both
   the original reference and each previously observed failure. Verify the
   actual workflow from a clean checkout before claiming closure.

## Implementation and controls

The reference SHA-256 was
`b4c6b67904220abe69f8c55d840a88bbd4b03786f83b0d148318f4296457ac40`.
The [previous run](https://github.com/Sounio-lang/sounio/actions/runs/51573141614)
had the same 700 signed rows. The old report printed a plus for a missing
reference row even if the same path appeared under a different verdict.
There were 205 transitions to agreement, 165 category changes and 165
additional failures. The latter two groups comprised 298 Madaros-only,
22 differing outputs, seven lean-only, two neither and one timeout.

### Compiler changes

* The bootstrap compiler keeps module identities and local shadowing separate.
  It copies inline tuple fields, preserves aggregate lifetimes and fills packed
  arrays including the partial last word. The signed i256 implementation uses
  four limbs. Each Lorenz witness declares a local marker for the imported
  `with Mod` signatures. This gives the seed a distinct effect bit without
  reserving a builtin. Substituting a different local effect in the caller
  still produces E035. The closed-list count stays at 2,824.
* The x86 path carries measurement sensitivities through calls, aggregates and
  literal array indices. It distinguishes an unavailable channel from a known
  zero. The decision frontend uses the shared EL classifier. The two compilers
  still build and execute each source independently.
* Reversible schedules rewind, intervene and restore the observed suffix.
  Unary single-shot i64 handlers check linear consumption and return to the
  matching dynamic frame. The GPU launch witnesses here exercise CPU fallback.
* Madaros initializes empty HLIR blocks without constructing their entire
  instruction capacity, preserves by-value aggregates, and consults IR tag
  metadata for nested fields. The two native paths agree on the KL-16 tanh
  zero and the reduced trigonometric polynomials.
* The NATR test still runs both implementations. Its dedicated benchmark gate
  requests timing output explicitly with `--benchmark`. The parity path compares
  the numerical outputs without a wall-clock measurement.

### Reproduction

The committed compiler input at `065b188a365bf9bbd111bc896c8f9b3c1b6b5e70`
produced the following x86-64 artifacts.

| Artifact | SHA-256 |
| --- | --- |
| lean_single, identical final two generations | `5d7ddf4f8862204540b6d96ae0b980d51c17402e017f4dff5c05b55452cc8324` |
| source-built Madaros, independent builds 55625 and 55626 | `c01ae7cd2282d980cc5918b68c1595d0964717d798b09b682b73dda534ec09fd` |

Slurm 55628 passed all 25 component gates. The self-parse gate checked 596
tracked sources with seven previously recorded exceptions and no additions.
The import-error gate requires the valid projection `.2` of a triple to
print 1234 and the invalid `.3` to fail without writing an ELF.
The committed seed rejected 90 focused negative controls without producing
executables. Both engines agreed on all seven decision programs. The separate
C++ checker in `tests/oracles/judgement/check_cert.cpp` accepted all 1,322
certificates extracted from their byte-identical outputs.

Run from a clean Linux x86-64 checkout.

```bash
ulimit -s unlimited
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
export SOUNIO_PARITY_JOBS=4 SOUNIO_PARITY_TIMEOUT=120
python3 -B scripts/ci/test_engine_parity_compare.py
bash scripts/ci/lean_single_fixed_point_gate.sh
bash scripts/ci/build_modular_madaros.sh "$PWD/artifacts/self-hosted/madaros"
bash scripts/ci/engine_parity_gate.sh
```

Use `--only` for triage. Only a full `--update-baseline` run with no new,
changed or missing verdicts can retire entries. Every retired path must have
an AGREE observation. The updater cannot add or reclassify failures.

## Reconciliation

Slurm 55625 recorded 3,029 verdicts with four workers. The diagnostic
copy of the worker retained compiler logs and exit codes. Replaying the
original sorted set difference also yielded zero new rows. All 3,023
original programs remained in the selection. Six new witnesses cover
i256 arithmetic, GPU coordinates, bare break in a match arm, nested
record projection, byte-array tails and local shadowing.

| Verdict | December 25 nightly | Slurm 55625 |
| --- | ---: | ---: |
| AGREE | 2,052 | 2,474 |
| DIVERGE | 52 | 14 |
| MADAROS-ONLY | 886 | 517 |
| LEAN-ONLY | 21 | 15 |
| NEITHER | 10 | 8 |
| TIMEOUT | 1 | 0 |
| NONDETERMINISTIC | 1 | 1 |

The [per-program ledger](reconciliation.tsv) covers the 535 paths in the
alert and 87 additional retirements. Columns give the previous reference,
the failing nightly, the final observation and both compiler and program
exit codes. A dash means no program ran. The 456 deletions from the reference
are all AGREE. There were no additions or verdict substitutions. The remaining
555 entries retain their exact original classifications.

Of the 535 paths, 534 produced byte-identical stdout. The remaining witness,
`ns_unknown_absorb_trace.sio`, returned from NEITHER to the recorded LEAN-ONLY.
Madaros must reject this operation under the default checker. The separate
`ns_dataflow_trace_gate.sh` confirmed E230 and verified the trace in its
dedicated diagnostic mode. The nightly always uses the default checker.

AGREE compares stdout. Of those 534 programs, 531 also exited zero in both
engines. Three existing failures returned 1 on both sides. Their checks
remain in force.

* `darwin_venlafaxine_xr_odv_ratio_literature.sio` measures the published-band mismatch.
* `lorenz_i256_cover_child1_obligation_seed_imported.sio` rejects the artifact fingerprint.
* `pbpk28_m5_gum_4th_order.sio` retains its pinned fourth-order budget claim.

Outside the incident, `kl14d_dlopen.sio` returned 1 in both engines without
the shared library. The dedicated Madaros gate and a separate lean_single
run both passed with `libkl14d_dl.so` built from the repository fixture.

| Slurm 55625 data | SHA-256 |
| --- | --- |
| Selected paths | `b0d49795207b9811a2c968c79971f3d93976e7a8ca2b6ac0e2dc6acfcd8d725a` |
| Sorted verdicts | `a816333a8b1c221e698c8c534a2012ac03fd5787bdfbf5051bf2d55e881cc21a` |
| Retained reference | `b42521987fa1716f416478a3dba02af1aa3f7d9eb4b6e322637cfca36dd04376` |

Slurm 55681 repeated the standard gate without diagnostic instrumentation
from a clean checkout at `2a8fdfcc5b17545e59e3ad879ba3533b792b4564`.
It rebuilt Madaros byte-for-byte, ran the comparator controls, returned
the same counts and reported zero new agreements, unexpected results or
missing paths against the reduced reference. The tracked tree stayed clean.
Slurm 55690 independently verified the three nonzero exits in the alert,
including `outside_mask=9` and the pinned M5 output marker.

The nightly contract is a differential regression check. In particular,
`madaros_struct_reassign_store_no_alias.sio` is outside the alert and remains
MADAROS-ONLY. The lean_single child exited 139 on both the original and final
instrumented runs. Three other pre-existing DIVERGE cases in the GPU ABI
group depend on the host. On the 5860, intermediate run 55621 recorded
lean_single runtime timeouts for `gpu_param_names_read_mut`,
`gpu_param_names_readonly_pair` and `gpu_readonly_multi_slice`. Their original
DIVERGE entries remain unchanged on the nightly CPU configuration. These
runs establish no hardware GPU equivalence.
