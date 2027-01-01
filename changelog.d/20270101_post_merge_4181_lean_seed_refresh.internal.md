Refreshed the canonical Linux x86-64 `lean_single` bootstrap seed
`bin/souc-lean-single-x86_64` and `bin/souc-lean-single-x86_64.SeedReceipt.json`
after merging `origin/main@76b904110b` (`#4159`, `#4172`, `#4181`) via Slurm
(`srun/cpu-ops`, job `65254` on `r740b-r740b-proxmox`).

- Fixed point: `g1 == g2`, `md5=62b9942906e01b8659f09f7a9fad9c47`,
  `sha256` prefix `b162874036b4ef20`.
- DDC convergence verified from `f6ebdc7b66875259`:
  `f6ebdc7b66875259 -> b162874036b4ef20 -> b162874036b4ef20`.
