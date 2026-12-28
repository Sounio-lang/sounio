<!-- docs:meta
topic_id: repo.examples.pbpk.readme
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.examples.pbpk.readme
-->

# PBPK: compare two uncertainty estimates

The [three-compartment example](../pbpk_gum_vs_montecarlo.sio) compares
first-order uncertainty propagation using finite differences (GUM) with
Monte Carlo sampling in a physiologically based pharmacokinetic (PBPK) model.

## Run the example

From the repository root on Linux x86-64, use the bundled Madaros compiler
and the standard library from the same checkout (see [setup](../../INSTALL.md)):

```bash
./bin/souc check examples/pbpk_gum_vs_montecarlo.sio
./bin/souc run examples/pbpk_gum_vs_montecarlo.sio
```

Look for `check: OK`, then these final lines from the program:

```text
Passed: 7
Failed: 0
ALL PASS
```

Both commands should exit with status 0. The checks exercise this simulation
only. They do not establish clinical validity or reproduce a multi-drug
validation study.

## Older Darwin examples

The [14-compartment source](../_attic/pbpk/darwin_pbpk_14comp.sio) is archived,
not the program above. The local `darwin_calibrated_10drugs.sio` is empty;
a successful type check on that file does not run a model.
