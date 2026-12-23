# Counterfactual on the 52355 panel

Keep the 22,016 maps, record bank, Value policy, RP, all auxiliary cubins
and the original natural split. No training. Compare W0, W232 and Value
on private histories from identical initial states. Every graph computes
the next natural action. Override only the width in the dispatch record
with one equally sized copy per arm. A previous D bypasses the first B
worker and uses the same correction path in every arm. The first tick
starts from B, excluded from transition contrasts.

For each sequence use all six permutations once in each of two blocks.
First measure wall throughput via the median of six uninstrumented chain
times per arm. Then measure graph latency per batch via CUDA events,
averaging the six balanced passes. Use 50,000 paired bootstrap draws of
whole sequences within each of six families, seed 52355. Report marginal
two-sided percentile intervals. Verify all actions, prior routes, CPU
states, policy fields and rollback controls outside timing.

On observed B to D events let S be the 1032 interventions and U the 1241
other events. Decompose the new natural contrast Value(S) - Value(U)
into three terms in microseconds.

* Action on S = W232(S) - W0(S).
* Selection under W0 = W0(S) - W0(U).
* Replay residual = Value(S) - W232(S) + W0(U) - Value(U).

Also report the paired action on U, the action on all B to D cases,
and the change in natural contrast from the historical 342.876891 us.
The historical job supplies a fixed descriptive benchmark. Its graph
did not include the additional matched width copy.
