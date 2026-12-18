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
