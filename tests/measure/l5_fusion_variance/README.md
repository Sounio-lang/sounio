# Fusion variance replay

From the repository root on a compute node with GCC and binary128 support, run

```sh
set -e
ulimit -Ss 1048576
src=tests/measure/l5_fusion_variance
work=$(mktemp -d)
./bin/souc check "$src/replay.sio"
./bin/souc compile "$src/replay.sio" -o "$work/sample"
chmod +x "$work/sample"
"$work/sample" > "$work/rows"
g++ -std=c++23 -O2 -ffp-contract=off "$src/replay.cpp" -o "$work/check"
"$work/check" < "$work/rows"
```

Each I row gives the case, variant, shared-addition flag and two readings.
Each reading has two signed amplitudes, a private standard uncertainty and
an added amplitude. Observation 3 is independent with unit variance.
Each R row gives the operation, status, three observation weights and variance.
Real fields use signed decimal binary64 bit patterns.

Cases 0–255 vary one magnitude from one by 1–64 representable steps
toward zero and away from zero, then reverse both signs. Case 7 is the
ADR-034 cancellation example. Cases 256–767 use seed 20261228.
Variants 0 and 1 put observation 1 first, variants 2 and 3 reverse order.
Odd variants reduce only observation 1's confidence.

| Kind | Operation |
|---|---|
| 0, 1 | Joint and sequential pair |
| 2, 3 | Sequentially repeat the first operand after 0 and 1 |
| 4 | Add zero to 0, then jointly fuse with observation 3 |
| 5 | Jointly repeat the first operand after 0 |
| 6, 7 | Fuse 1 with observation 3 jointly and sequentially |

The independent checker combines signed components at the returned total
weights before squaring. A solver addition is shared, a distinct tag is
independent, and repeated readings retain their private error identity.
The checker uses binary128 and requires all 24,576 rows to succeed with
absolute variance error at most 64 × 2⁻⁵³ times the direct variance. There
is no absolute floor. A zero reference requires zero reported variance.
The maximum ratio uses 0/0 = 0 and positive/0 = infinity. This measures
reconstruction at stored weights, independently of their optimality.

## Capacity

The replay above can use only four distinct source IDs. To measure wider
supports, compile and run `capacity.sio` in the same way as `replay.sio`.
It enumerates all 56 × 56 ordered pairs of nonempty subsets of size at most
four from six possible IDs. Each reading has private variance 16 and each
source j has amplitude j/8. Both weights are positive, so the union size
determines the number of surviving sources. For a union of size k ≤ 4,
each ID can occur on the left, right or both. Excluding the two empty-side
assignments gives 3^k − 2 pairs per union. Summing over unions gives 1,796
representable pairs and 1,340 expected R5 refusals. This distribution is a
controlled example, not a population estimate.
