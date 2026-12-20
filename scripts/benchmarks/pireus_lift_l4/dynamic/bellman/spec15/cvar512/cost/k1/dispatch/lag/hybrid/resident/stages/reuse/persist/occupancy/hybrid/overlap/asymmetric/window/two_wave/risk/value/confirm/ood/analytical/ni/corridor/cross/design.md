# L4 seed panel by timing protocol crossover

Primary response per cell is Distance minus Value-W232 mean ramp
regret in microseconds per batch. The common B/D oracle cancels.
Secondary response is 100 times (Distance throughput divided by Value
throughput minus one), in percent. Contrasts on this scale use percentage
points. No new training, seeds, thresholds or significance gates.

A = job 44277 panel with four arms, B = 44277 with ten arms,
C = 44507 with four arms, D = 44507 with ten arms. Panel includes
fixtures, partition, lane and order RNG seeds. Protocol includes arm
composition, rotation count, shuffled order induced by the arm count
and any rehearsal or replay work. Keep all shared cubins identical.
Use two warmups and 8 or 10 balanced timings respectively. The four-arm
protocol has no prerecorded arms. Both protocols must reproduce the
original panel's probes, routes and Value/Distance decisions exactly.

Rerun all four cells on one L4. Each of four 48-sequence blocks contains
one copy of every workload template. Use a Williams order ABDC, BCAD,
CDBA, DACB across blocks, with all four positions and each directed
within-block predecessor pair represented once. Repeat the original
250-step rollback controls in every block. Compare identical sequence
indices across cells. Panel streams are disjoint across panels and
identical across protocols within a panel.

For a cell response y, panel effect = ((C-A)+(D-B))/2, protocol effect
= ((B-A)+(D-C))/2 and interaction = (D-C)-(B-A). Report simple effects
and diagonal D-A too. Bootstrap paired whole sequences within family,
using the same 32 draws in each of six families for all four cells,
20000 replicates with NumPy default_rng(44138192), marginal percentile
95% intervals. Use batch weighting and retain all observed timings.
This is conditional on the two panels, templates and device. The design
does not estimate between-run variance or separate protocol components.
