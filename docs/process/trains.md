<!-- docs:meta
topic_id: repo.docs.process.trains
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.process.trains
-->

# Train merge procedure

Trains are the single merge lane for changes that touch a gen2 receipt input.
The train integrator merges each selected pull request with a merge commit and
records the required sign-off in the merge commit body:

```sh
gh pr merge <PR> --merge \
  --body 'Signed-off-by: Demetrios Chiuratto Agourakis <demetrios@agourakis.med.br>'
```

Before merging, the integrator confirms that CI Decision is green and that the
pull request is current with `main` (`behind_by=0`). The gen2 merge-lane gate
allows an input-changing pull request only when its head ref starts with
`train/`; ordinary branches should wait for the next train or be renamed to
`train/<date>-<name>` by the train integrator. The body sign-off is mandatory:
Train 3 merge `fc4477db7` lacked it and must not establish a precedent.

## Local Gen2 preflight

From a trusted checkout (Git 2.38+, Bash 4+, sha256sum), fetch the target
and run on the local branch with the **same name as the PR source**:

```sh
git fetch origin main
bash scripts/dev/gen2_preflight.sh origin/main
```

The optional argument is the local target revision (default `origin/main`).
The command runs the committed lane gate on the tip and the strict receipt
gate on a temporary merge with the target, even when the lane refuses.
It executes scripts from those snapshots; it neither fetches nor installs
hooks. Local edits and untracked receipts do not count.

- `GEN2_MERGE_LANE_REFUSED`: send the change to the train integrator.
- `GEN2_RECEIPT_MISSING`: the **combined** inputs need a Slurm receipt,
  even on a train. A bad receipt is a separate error, not a missing one.
- `GEN2_INPUTS_UNCOVERED`: the input list does not cover the build.
  Review the reported dependencies before requesting a receipt.
- Exit 1 means refusal; 2 means indeterminate (for example a conflict,
  missing history or unavailable receipt commit). Resolve the conflict or
  fetch the missing history before checking again.

Exit 0 predicts only these two checks for the printed snapshot. Refresh and
repeat if the target, tip or branch name changes. This does not qualify a
train, generate a receipt, or replace CI Decision.
