<!-- docs:meta
topic_id: repo.docs.evidence.engine-parity.absolute
authority: repo_only
audience: users
last_validated: 2026-12-26
validated_by: slurm-56854
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.evidence.engine-parity.absolute
-->

# Removing the historical engine parity baseline

## Acceptance

Start at d4d9e1b0c7409de28e4c006e92ae73c35923abcd. Preserve all 3,043
selected paths, including the 551 rows of tests/engine_parity_baseline.txt.
Cover later additions too. The original gate permits equal stdout with
different process status. Require two successful builds per engine, two
stable executions, identical stdout bytes and identical exit status.
A rejection, a missing artifact, a signal, a deadline or a failed repeat
cannot count as a running agreement. Keep the 120-second deadlines and
8,000,000 KiB build limit. Run each scientific oracle separately because
the same wrong answer can be reproduced by both engines.

## Work sequence

1. Build Madaros from the pinned checkout and retain separate observations
   for each engine and path. Run the original gate as a control. Slurm 56854
   recorded 1,102 engine observations. Of the lean_single compilations,
   519 failed. On Madaros 17 failed and six executables lacked fixture
   libraries. These are overlapping populations.
2. For E035, check the signatures transitively, including local helper
   functions. Keep each certificate calculation and expected fingerprint
   intact. Verify a missing or unrelated effect still fails. Run the
   closed-list accusation gate without raising its ceiling.
3. Isolate host dependencies. Build and load the existing dynamic-link
   fixtures for both engines. Test symbol resolution and alignment.
   Preserve CUDA diagnostics and the EL+ measurements on stderr, keep the
   time bounds and compare all deterministic outputs without filtering.
4. Exercise compiler features by family. Start with memory ownership,
   signed widths, arrays, generic calls, effects and closures. Check
   overflow, high limbs and sign extension separately. Keep fail-closed
   checks on operations outside each implemented domain. Validate math,
   GUM, noise symbols and Knowledge against their own oracles. Where two
   contracts disagree, preserve the original refusal test and its default
   diagnostics. Never disable a checker to obtain a runnable pair.
5. Regenerate the seed with the official script after founder authorization.
   Check independent bootstrap, fixed points, source-built Madaros, all
   negative controls and both suites. Retire rows only from a complete
   successful run. Recheck the empty reference on a clean checkout and
   through GitHub on the merged revision. Publish path-level evidence and
   distinguish execution agreement from diagnostic conformance.
