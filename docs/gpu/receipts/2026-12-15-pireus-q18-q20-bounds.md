<!-- docs:meta
topic_id: repo.docs.gpu.receipts.2026-12-15-pireus-q18-q20-bounds
authority: repo_only
audience: users
last_validated: 2026-12-15
validated_by: sedenion_q18_q20_bounds
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.gpu.receipts.2026-12-15-pireus-q18-q20-bounds
-->

# Exact Q18 and Q20 lifting bounds for PIREUS D

For a same-sign pair of coefficient magnitudes, the symmetric even increment
has magnitude twice the floor of (k times |x| plus 2^q) divided by 2^(q+1).
Multiply the Q18 numerator and denominator by four. Both quotients now
have denominator 2097152 and offset 1048576. Their slopes are 4 k18 and
k20. Equal slopes certify every mathematical integer input. Implementations
must still avoid overflow in the product and state update.

For unequal slopes, each difference of floors has the same weak sign on
nonnegative inputs. A zero sum over a prefix proves pointwise equality
on the prefix. The checker uses Euclidean floor sums on the requested
arithmetic progression and binary search for the first nonzero prefix.
Every x at least 2097152 separates unequal slopes, so the search can stop
at 2097153 even for the odd-only domain. Signed inputs follow by oddness.

| Magnitude | k18 | k20 | First disagreement, any parity | First even | First odd | D source |
|---|---:|---:|---:|---:|---:|---|
| 1/2 | 131072 | 524288 | none | none | none | even |
| 4/5 | 209715 | 838861 | 262149 | 262154 | 262149 | odd |
| 2/3 | 174763 | 699051 | 262144 | 262144 | 262147 | odd |
| 12/13 | 241979 | 967916 | none | none | none | even |

The largest inclusive integer radius is one less than the first witness.
With D's seed (−9, 2, −6, 5) and even drive, shear and lift increments,
the two middle coordinates stay even and the outer ones stay odd.
A common radius of 262146 works under these parities. Without a parity
assumption use 262143. In the odd domain the last tested odd magnitude
for the 2/3 coefficient is 262145.

Direct calls to the stdlib predicate require literal coefficient magnitudes,
a parity selector (0 even, 1 odd, 2 both) and a nonnegative inclusive bound.
For example, `sedenion_certify_q18_q20(174763, 699051, 1, 262146)` succeeds.
Raising the last argument to 262147 gives E355. The dynamic witness API
returns zero on success, the first counterexample on failure and −1 for
invalid parameters.

## Scope

This proves a local identity under a supplied domain. To use induction
over a trajectory, check the actual input to each shear after preceding
updates, keep the same phase schedule and inputs, and rule out overflow.
Madaros does not infer that invariant or automatically rewrite kernels.
The symmetric certificate does not cover arbitrary stochastic rounding.
For the exact half coefficient the two precisions also have identical
ties when driven by the same random bit.

A CPU replay of the [39116 protocol](https://github.com/Sounio-lang/sounio/blob/0b45423b64d48499d6dc199fdcfbc2c4b381a092/docs/gpu/receipts/2026-12-15-pireus-l4-qscan.md)
checked parity and compared Q18 and Q20 increments at every application.
The respective peak absolute source operands in table order were
59484, 82571, 47105, 79722 for symmetric rounding and
56392, 77347, 44727, 75776 with randomized half ties. Those finite
observations are specific to streams 768–1023 and ten million steps.

## Validation

Slurm CPU job 39138 rebuilt Madaros from source with the committed
lean_single seed. The positive bounds and existing chiral round trip
executed successfully. All four E355 fixtures and the E344 and E349
regressions failed with their expected diagnostics. A separate local
stdlib run compared 2048 witness calls with direct enumeration.
