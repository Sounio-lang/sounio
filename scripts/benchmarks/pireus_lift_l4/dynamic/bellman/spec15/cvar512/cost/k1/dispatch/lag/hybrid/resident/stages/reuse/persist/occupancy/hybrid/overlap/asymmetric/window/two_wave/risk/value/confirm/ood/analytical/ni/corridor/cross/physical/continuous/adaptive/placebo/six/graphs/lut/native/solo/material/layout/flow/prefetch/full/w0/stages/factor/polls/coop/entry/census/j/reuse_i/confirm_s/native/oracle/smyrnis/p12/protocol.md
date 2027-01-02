# PIREUS-12

Reuse the factor32 fast-controller workload, 32/48/64/96/128/256
channels, all i32 storage with checked writes and i64 arithmetic.
A contiguous linear 12, B signed PIREUS 16, C manually packed
PIREUS 12, D same packing via a Madaros-checked static projection.
Only ungated fast banks qualify. Omit logical coordinates 8 through
11. Validate against the original full layout with zero extension.
Explicitly reject a gate request or any use of omitted indices.

Keep matched (16-word stride, 18 MiB), budget (natural stride,
18 MiB) and fixed (4096 banks, natural stride). Per GPU six jobs,
three warmups and twelve samples per cell, rotating layout order.
Primary D/A and D/B protected throughput at natural stride. Include
D/C as the certification control. Report paired log t intervals
across jobs, nominal 95%, aggregate across sizes within each job.
Check all four CPU digests per cell and compare compiled PTX bodies.
