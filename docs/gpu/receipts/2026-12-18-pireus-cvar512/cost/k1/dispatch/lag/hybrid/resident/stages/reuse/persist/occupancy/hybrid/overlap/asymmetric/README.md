# Asymmetric speculative dispatch on NVIDIA L4

[Implementation and replay](../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/README.md) ·
[Parent experiment](../README.md) · [Frozen protocol](protocol.sha) ·
[Binary hashes](tested.sha) · [Held-out seeds](unseen.csv) ·
[Primary log](asym.log) · [Paired medians](batches.csv) ·
[Primary summary](summary.csv) · [Exploratory replay](sensitivity.csv).

## Design

The four policies were frozen at 7fbb9fd1a5 before CPU jobs 43485,
43487, 43488 and 43490 generated panels 2010–2025. They yielded 690
synthetic crossings including 15 eligible cases. The seed IDs were
disjoint from the four earlier cohorts (688, 673, 689 and 656).
Repetitions and permutations of these records simulate load. They
do not represent independent scientific observations.

Job 43491 tested seven arms on 1,872 batches of 65,536 lanes with two
warmups, nine rotating event measurements and an independent audit.
The four speculative policies were Lagged, DOnly, Veto (wait after
B when the previous frozen table margin is at most 42.08 µs) and
Limited (58 CTAs each claiming one B tile before confirmation).
Serial, persistent B and standalone D supplied timing references.
All online arms include probe and routing costs. Compare mean batch
medians, using the same confirmed transitions for all arms.

The B to D comparison uses the confirmed previous B and current D,
even for policies that never speculate B. Transition overhead is
the difference from Serial on these same batches. Total regret is
the excess over the per-batch minimum of standalone B and D. The
144 ramps use ages −3 to 0 of gradual changes. Since the current probe
always determines the final route, selection regret alone is identical
by construction.

![Throughput, transition costs and ramp regret](asym.png)

## Main results

Slurm completed 43491 in 277 seconds with exit 0. All times below
are microseconds per batch. The B to D column uses 38 matched switches.

| Arm | M decisions/s | Mean latency | B to D excess vs Serial | Total ramp regret |
|---|---:|---:|---:|---:|
| Lagged | 97.04 | 675.36 | 424.72 | 91.36 |
| DOnly | 79.61 | 823.21 | −42.11 | 180.22 |
| Veto | 97.64 | 671.19 | 359.83 | 91.29 |
| Limited | 89.38 | 733.24 | 55.00 | 116.14 |
| Serial | 94.19 | 695.79 | 0 | 71.71 |

Limited saved 369.72 µs on the average B to D switch, reducing the
excess by 87.05%. It cost 116.63 µs more than Lagged on each of the
1,033 B to B batches on average. DOnly beat Serial on all B to D
switches in aggregate but required 1,059 corrections elsewhere.
Veto waited once in 1,872 batches, on a B to B ramp. Its timing
difference from Lagged cannot be attributed to avoiding B to D
mispredictions. All four arms had identical ramp selection regret
of 14.976 µs and greater total ramp regret than Serial.

As an arithmetic counterfactual, replacing Lagged with Serial on only
the 38 B to D switches at zero detection cost would save 8.62 µs
averaged over the schedule. This would yield 98.29 M/s. The 100 M/s
target requires a mean below 655.36 µs. No measured policy met it.

## Exploratory threshold check

After the first batches showed no vetoes, job 43501 replayed the
same first 250 batches with a 59.76 µs cutoff (the total excess in
job 43408). It completed in 40 seconds with exit 0. This was a
post hoc check, not a second prospective cohort. Only the host
executable and Veto.cubin differed in the tested file manifests.
There were 32 waits, one of them on the 19 B to D switches. Mean
B to D latency was 999.98 µs with Veto and 999.86 µs with Lagged.
Overall rates were 92.35 and 92.54 M/s respectively.

Both jobs passed CPU/PTX checks on the separate audit of every arm
and batch. Each passed 50 full-window controls over the two cohorts.
The same 357 original and 13 new rollbacks matched Fixed16 bit for
bit after the boundary, including final state, excluding the forecast
already delivered at sample 16. Repeated checks reuse the same events.
