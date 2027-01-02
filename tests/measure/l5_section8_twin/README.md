# ADR-034 Section 8 — Instrument C (C++23 + GMP Twin)

Independent C++23 + GMP rational (`mpq_class`) instrument for the ADR-034 §8
contract measurement (`SPEC.md` sha256
`688ba178365bdbf7f895d216e9bb97474fc011c74ceecf76bd14cbae42cc7fd4`).

## Contents

- `twin_c.cpp`: standalone C++23 source implementing:
  - exact MINSTD generators (`start = 20261226` for Families A–D, 2,000 cases
    each; `start = 912367` for the 8 half-neighbour input perturbations);
  - closed-form self-checks over $\mathbb{Q}$ (two independent readings, one
    shared source, proportional pairs, ADR-034 Witness 1, and nested joint
    reopening) and IEEE-754 binary64 round-to-nearest-even conversion checks;
  - exact rational reference evaluator for `fuse_seq` (committed operand +
    ADR-034 §3 tie-break) and `fuse_joint2..4` (reopened joint axes + KKT
    stationarity certificate);
  - bit-by-bit comparison of `C/inputs.tsv` against `S/inputs.tsv`, and exact
    rational verdict judgement of `S/outputs.tsv` producing `C/table.tsv` and
    `C/summary.txt`.
- `run_twin_c.sbatch`: Slurm batch job (`cpu-hpc`, QOS `normal`,
  `--chdir=/tmp`, `--exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox`)
  that unpacks the C++23 + GMP static toolchain in worker `/tmp` and runs
  `prepare` or `judge`.
