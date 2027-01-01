# Paired 3 by 2 fast-controller replay

Freeze independent, linear sum/difference and PIREUS dyads at i32
and i64. Use widened i64 arithmetic and checked i32 stores for all
three. Use the previous 8-step Smyrnis fast-controller window pool.
The wider banks are scale fixtures, not additional anatomical regions.

For 32, 48, 64, 96, 128 and 256 channels measure three regimes.
Primary: 18 MiB total active and checkpoint per layout, including
padding to 16 words per quartet. Within a width every arm processes
the same banks and inputs. Secondary: same budget using natural
strides (12,12,16 words), and same 4096 banks using natural strides.
Input streams and audit workspace are excluded from state budgets.

Run six separate sequential jobs per GPU. Rotate layout and size order,
reverse on alternate jobs. Per cell take median of 12 CUDA event
samples after three warmups, including checkpoint and eight updates.
Also measure unprotected advance and selective rollback separately.
Primary endpoint is PIREUS32 / linear32 protected throughput. Use
geometric mean paired job ratios and two-sided 95% Student t intervals
on their logs, df=5. Also aggregate over sizes within each job before
interval estimation. Per-size intervals nominal. Report job-level
throughput intervals analogously. Count no timing round as a job.

Require CPU byte digest agreement on clean, perturbed, checkpoint
and selectively restored device states. Inject +512 in one channel
per bank at step zero, roll it back after eight steps and check all
other channels remain at their updated values. Require zero narrowing
errors. Replay the same data across jobs and both GPUs.
