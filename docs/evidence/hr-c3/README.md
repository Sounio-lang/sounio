<!-- docs:meta
topic_id: repo.docs.evidence.hr-c3.readme
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.evidence.hr-c3.readme
-->

# HR-C.3 · Reproducing the integrated bootstrap

See the [receipt report](../gen2-fixpoint/8327ef84506046135b796a189de1480169901c6372851db4d9c5c2ba73e7aa0b.md).
This directory holds the job definition, accounting, measured logs,
test input manifests and replay scripts. The large binaries and raw
data remain in the lab. There is no need for an FPGA or GPU allocation.

## Check the receipt

In the checkout containing the receipt, run the following without
pending mode. The source commit in the receipt must be available locally.

```bash
set -eo pipefail
bash scripts/ci/gen2_receipt_gate.sh --selftest
bash scripts/ci/gen2_receipt_gate.sh
bash scripts/ci/gen2_receipt_gate.sh --strict-if-key-differs ace9aa3014787f48cf45ad19a06ff613ff3eeaac
D="$PWD/docs/evidence/hr-c3"
training=/var/lib/cephfs-slurm/training
root="$training/hr-c3-20261221"
sacct -j47740 --format=JobID,State,ExitCode,ElapsedRaw,MaxRSS,NodeList -P
python3 -B "$D/supplement.py" "$training" | cmp - "$D/supplement.json"
```

## Rebuild on Slurm

The [job](bootstrap.sbatch) uses a local Git pack of the commit and
its complete tree. The revision was local when measured. The Git pack
omits history, which the worker marks with a shallow boundary. The job
checks the transport hash, checks out the pinned commit, validates its
tree and input key and runs the unmodified build and fixed-point gates.
The work directory, home, cache and lock are private to the job.
The following commands recreate the pack in a fresh directory. Its
transport hash can vary with Git packing, so use the digest of that
pack in a private copy of the job. Preserve the source and tree checks.

```bash
pin=75c4083228db5ffa4a37b34c822bac7ff669074b
{
    echo "$pin"
    git rev-parse "$pin^{tree}"
    git ls-tree -rt "$pin" | awk '$2!="commit"{print $3}'
} | git pack-objects --stdout --threads=2 --window=0 > "$OUT/source.pack"
sha256sum "$OUT/source.pack"
```

To use the historical pack already at the job-visible path
`/orangefs/training/hr-c3-20261221/source.pack`, submit
`sbatch "$D/bootstrap.sbatch"`. Each run writes its own job directory.
A completed step, the fixed-point marker, the IR parity result and a
byte comparison are required before recording a new measurement.

## Replay the original result

Keep D pointing to this directory. Use a clean detached worktree of
the measured revision, the HR-C.0 lab archive and fresh output paths.
The replay expects a local Lean toolchain, g++, Python and XRT headers
from the archive. The repository resolver and suite wrapper receive
the freshly built raw ELF. The C.2 archive script is copied temporarily
to allow this exact evidence-only descendant of the correction.

```bash
git worktree add --detach "$OUT/src" "$pin"
cd "$OUT/src"
lab=/data/devsounio/work/hr-c0-archive/lab
bash "$D/replay.sh" "$root/47740" "$lab" "$OUT/replay"
bash "$D/stack.sh" "$root/47740" "$OUT/stack" | cmp - "$D/stack.tsv"
```

The stack diagnostic intentionally records a process crash on gen1
with core dumps disabled. The supplement uses the C.2 extra.sbatch
collector with the job-visible replay directory under the same root
and modes default and high. It retains C.2's data.tar, data.list and
lane.list and replaces the compiler path and hash in variants. Consult
the recorded suite statuses, since the collector preserves failing
runs too. The full Forge corpus and physical tests were outside this
bootstrap replay. Previous [HR-C.2 findings](../hr-c2/README.md)
remain tracked separately.
