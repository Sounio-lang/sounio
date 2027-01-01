Refreshed the canonical Linux x86-64 `lean_single` bootstrap seed
`bin/souc-lean-single-x86_64` and its provenance receipt
`bin/souc-lean-single-x86_64.SeedReceipt.json` via Slurm (`srun/cpu-ops`,
job `64938` on `r740b-r740b-proxmox`).

- Fixed point: `g1 == g2`, `md5=eb02a7c26187b8248e958832b0225961`,
  `sha256=f6ebdc7b668752592ff28cabc1df0f15d9019b7ef0994ae63e3453666a37ddf6`.
- DDC convergence verified from previous seed `bba4a318407d48fb`:
  `bba4a318407d48fb -> f6ebdc7b66875259 -> f6ebdc7b66875259`.
- Full Stage 2 `madaros_prebuilt_agrees_with_seed_gate.sh` passed byte-for-byte:
  `Madaros(S')(S') == bin/souc-lean-single-x86_64 == f6ebdc7b668752592ff28cabc1df0f15d9019b7ef0994ae63e3453666a37ddf6`.
