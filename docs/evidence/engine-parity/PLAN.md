<!-- docs:meta
topic_id: repo.docs.evidence.engine-parity.plan
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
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
