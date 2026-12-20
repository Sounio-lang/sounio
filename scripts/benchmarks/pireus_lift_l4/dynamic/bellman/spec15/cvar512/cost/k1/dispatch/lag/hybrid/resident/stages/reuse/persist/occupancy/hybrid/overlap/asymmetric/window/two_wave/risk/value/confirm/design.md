# Prospective L4 confirmation

Reuse both frozen trees without training. Value-10/20/30 use strict
thresholds on the smaller of two mean savings before margin subtraction.
Value-W232 permits only the prior W232 leaf. Risk-W232 uses the previous
risk tree's fixed 232 option. Masked computes Value but stores zero width.
Value-20, Value-30 and Value-W232 are action-equivalent on every leaf.
Measure each separately. Treat their differences as timing variation.

Four randomized sequences per dwell and transition shape, 48 total.
Generate 64 panels (1664 through 1727) disjoint from all ten parent
cohorts. Allocate disjoint eligible and other records round-robin after
shuffling. Reset history per sequence, shuffle sequence order and give
each arm each timing position once per batch. No label-dependent tuning.
If fewer than 48 eligible records exist, extend the pool in blocks of
16 panels starting at 1728 before measuring. Keep every original case.

Use paired stratified sequence bootstrap, 20000 draws with replacement
of four whole sequences in each of twelve dwell/shape strata. Share
the draws across all arms. Percentile 95% intervals are marginal,
conditional on this workload family. Sum batch medians to compute rates,
mean time savings and mean total ramp regret over ages -3 through 0
at gradual noninitial transitions. Compare to Lagged, Masked and Risk232.
Positive savings or regret reduction favors the candidate. Primary
contrast is Value-W232 vs Masked on ramps. Report conditional intervention
savings as descriptive secondary evidence.
