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
The floor A uses original amplitudes and private standard uncertainties.
The relative term B includes additions through the direct variance.
The criterion is error ≤ A + B. Individual ratios describe scale, with
0/0 recorded as zero and positive/0 as infinity. The test never requires
a particular unresolved variance to be returned as zero.
