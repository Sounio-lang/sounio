# Prospective I confirmation and exploratory entry ablations

Before GPU submission, lock the J executable, six-node graph, N and I
cubins and both new entry variants. Keep 2048 blocks of 32 threads,
pending sample-16 checks and all retries. Slots N R I S use J ordering.
R moves the prior guard after the warp acquire and broadcast, allowing
independent loads. S keeps the prior guard and caches the acquired decision
per lane without shuffle. Both reuse confirmed D until the final check.

Five new W0 panels use offsets 1026048 + 4096 c and partition seeds
375253000 + c, lane seeds 525253000 + 1024 c + sequence and order seeds
24926107 + 1024 c + sequence. Keep all 192 schedule templates per panel,
the shared reference bank and controls. Check panel disjointness.

Confirm I versus N if paired 95% lower bounds exceed zero for wall rate
gain and D to B savings and all correctness gates pass. Also report
D to D cost and absolute throughput against the earlier 83 M/s target.
Explore R and S versus I for D to D savings, D to B retention and wall
rate. Predict I beats N overall and S saves D to D time versus I.
Use two event and two wall passes with reversed pairs, rotated capture
and execution as in J. Pointwise paired percentile bootstrap with 50000
draws (56800) over five job-panel pairs then sequences within six families.
No production changes or tuning on this panel.
