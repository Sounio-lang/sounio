# Cancellable persistent dispatch on L4

Extend the [asymmetric experiment](../README.md). Keep the previous GPU
decision as the hint and the current four-warp decision as the authority.
On predicted B, launch all 464 CTAs. Before each tile, a CTA leader reads
the publication flag with GPU acquire semantics. Confirmed B opens the
normal queue. Confirmed D sends the entire CTA through the existing
end-of-work barrier. When still pending, only the first W tickets grant
work (W = 32, 58, 116, 232). A granted tile may finish after publication.
The observation-16 cancellation check remains in place.

Separate ticket and work counters keep tile indices contiguous even
when CTAs retire. An excess ticket triggers at most 128 sleep/poll
iterations. A CTA that exhausts them exits without acquiring a tile.
After joining the probe, Rescue continues the queue on final B if any
CTA timed out or D was predicted. On final D, the original D correction
reads the immutable snapshot. No path depends on concurrent scheduling
for eventual completion. The exploratory immediate replay replaces the
polling loop with one final acquire. Its timeout field counts immediate
retirements. These counts come from untimed audits only.

## Reproduce

Use the parent build directory contents listed in base.sha in a separate
directory. Export NVIDIA pointing to the toolkit with bin/ptxas and
include/cuda.h. Set q to this source directory. This uses the existing
C++ CUDA Driver harness and generated PTX. It requires slurm-live.

```bash
set -eo pipefail
bash "$q/freeze.sh"
bash "$q/panels.sh" 2>&1 | tee panels.log
bash "$q/run.sh"
bash "$q/immediate.sh"
python3 "$q/report.py"
(cd immediate && python3 "$q/report.py")
python3 "$q/compare.py"
```

The three Python analysis commands also work from the receipt.
Each batch records the same fields as the parent through the previous
decision, followed by nine CUDA event times per arm in W32, B, Serial,
Limited, D, W58, Lagged, W116, W232 order. Claims record window, hint,
final route, work counter, retired CTA count, pending ticket attempts
and full-control flag. When B finishes, each active CTA takes one terminal
ticket in addition to the 1,024 tiles. Rescue adds 464 terminal tickets
if it runs. On D the B work counter must equal min(W, pending attempts).

Report means of per-batch medians including all online dispatch costs
and excluding setup, state restore and audit. Throughput is 65,536
divided by mean microseconds. For each batch, subtract Serial to measure
transition overhead and subtract the faster standalone B or D to measure
total regret. Selection regret uses only the confirmed standalone time
relative to the faster standalone time. The 144 ramps include ages −3
through 0 of noninitial gradual phases. Each of the twelve runs starts
with a B hint. compare.py also checks transitions omitting those hints.
