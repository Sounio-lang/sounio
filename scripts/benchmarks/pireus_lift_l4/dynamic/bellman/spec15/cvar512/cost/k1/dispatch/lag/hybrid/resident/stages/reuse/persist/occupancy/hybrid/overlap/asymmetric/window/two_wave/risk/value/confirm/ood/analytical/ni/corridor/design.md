# Frozen corridor confirmation on L4

Keep job 44277 workers, schedule, Value-W232 and Distance unchanged.
Given a completed B probe, Corridor selects 232 tiles for the next
batch if hits equal four and votes lie in [91,97]. Union selects 232
if either Corridor or Distance (Q16 distance at most 2048) fires.
All triggers are disabled after D and on reset. No fitting.

Reuse the 48 templates four times with fresh partitions and order seeds.
Panel indices 1160–1479 now use offset 131072 instead of 0 or 65536.
Use all selected records in 192 disjoint sequences. Require at least
one eligible and one ineligible per sequence. If insufficient, append
four panels at a time from 1480 before any measurement. No interim tests.

Measure Value, B, Distance, D, Corridor, Union and four corresponding
prerecorded policies (Value, Distance, Corridor, Union). Compute the
causal traces by CPU before timing each sequence, upload to VRAM and
feed the same workers without predictor launch. Check the online GPU
predictions against the tape. Use two warmups and ten timed rotations
per batch. Restore inputs outside timing and include prediction and
corrections online. Require CPU/PTX parity on separate audits and exact
rollback for new and legacy controls. Use the median of each arm's
timings per batch. Regret subtracts min(B,D) on the same batch.

The only primary comparison is online Union versus online Value.
Require BOTH lower bound above −0.5 percent for 100 times (throughput
ratio minus one) over all batches AND upper bound below +5 microseconds
for mean excess regret on ramp batches (span positive and age at most
zero). Use unrounded bounds of paired two-sided 95% percentile intervals
from 20000 whole-sequence resamples stratified by six families, 32 draws
per family, NumPy default_rng seed 44138192 as in 44277. Throughput
divides total decisions by summed time. Replay contrasts are secondary,
including comparisons when widths agree. Online minus replay includes
memory access and scheduling differences as well as prediction.
