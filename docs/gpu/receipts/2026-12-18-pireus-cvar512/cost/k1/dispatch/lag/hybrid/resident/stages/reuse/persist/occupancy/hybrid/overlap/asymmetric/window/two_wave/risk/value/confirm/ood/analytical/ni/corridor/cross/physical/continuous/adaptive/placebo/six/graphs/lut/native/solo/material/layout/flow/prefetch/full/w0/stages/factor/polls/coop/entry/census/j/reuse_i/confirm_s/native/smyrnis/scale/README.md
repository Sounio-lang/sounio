# Fast-channel scale replay · 2027-01-01 UTC

L4 pod gp2-scale-0101 and GB10 Spark 3c59 Slurm 65493 and 65494
(COMPLETED, 0:0). Source and reproduction in confirm_s/native/oracle/smyrnis/scale.
Protocol SHA-256 recorded before measurement at 22:42:16 UTC
`23b0b55e5e21b34a0ef91182a0d28e532fbde023592f06c427f9d29cead09398`.

The first four channels are the GP2 fast components for insula, PCC,
vmPFC and IPS/DLPFC. Wider banks combine quartets from different
participants. All time measurements are kernel microbenchmarks on
resident buffers, not full inference or new biological observations.

| Layout | Active B/ch | Protection B/ch | Total B/ch |
|---|---:|---:|---:|
| A independent i64 | 24 | 24 | 48 |
| B contiguous linear i64 | 24 | 24 | 48 |
| C PIREUS i64 | 32 | 32 | 64 |
| D PIREUS i32 storage | 16 | 16 | 32 |
| E PIREUS i64 with eight inverse entries | 32 | 64 | 96 |

A–D keep the window-start checkpoint. E keeps eight reversible records.
Sizes exclude the shared input stream and execution and audit workspace.
For 4096 banks of 64 channels D uses 8 MiB including protection.

## Throughput with recovery available, Gchannel-steps/s

| GPU | Channels | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|---:|
| L4 | 4 | 17.89 | 16.38 | 16.25 | 16.32 | 12.64 |
| L4 | 8 | 30.34 | 29.05 | 28.35 | 29.68 | 24.24 |
| L4 | 16 | 47.77 | 45.13 | 42.78 | 48.05 | 43.81 |
| L4 | 32 | 69.57 | 65.80 | 61.59 | 68.41 | 62.42 |
| L4 | 64 | 89.41 | 82.96 | 77.56 | 90.77 | 71.16 |
| GB10 | 4 | 16.38 | 13.04 | 13.04 | 13.04 | 13.04 |
| GB10 | 8 | 32.25 | 26.17 | 26.09 | 26.09 | 26.09 |
| GB10 | 16 | 52.18 | 51.52 | 42.89 | 52.18 | 43.00 |
| GB10 | 32 | 64.76 | 57.59 | 43.00 | 64.76 | 23.27 |
| GB10 | 64 | 34.73 | 33.17 | 22.58 | 68.84 | 15.76 |

At 64 channels D/A was 1.98 on GB10 and 1.02 on L4. Reversing
layout and measurement order gave 1.70 and 0.95 respectively.
There is no stable L4 winner between A and D. The equal-width linear
control was faster than C at 64 channels on both GPUs. D changes the
storage precision. A matched i32 linear control would be needed to
separate its advantage from compression.

Each GPU in each pass matched 100 CPU buffer digests, with no detected
narrowing overflow. All 102400 selective restores matched the expected
physical bytes. Zero of 2437120 protected channel states changed in
response to the injected pulse. These are repeated systems tests.

The main and reverse directories contain per-cell medians, quartiles
of ready time and full CUDA event samples. Integer layout keys 0–4
in raw samples map to A–E. Checkpoint timing for E is incremental
logging cost, not a separate copy. See the source README for details.
