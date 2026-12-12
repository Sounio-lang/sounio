# Raw records of the stage-1 proof run of 5 December 2026

These are the unedited outputs of Slurm job 34252 (DARWIN cluster), which built and checked the stage-1 proofs at repository commit `5c0675427da8192030e59b9a07996ffda2eb87a9` with Lean 4.33.0.

| File | What it is |
|---|---|
| `n01_stage1_proofs_main.sbatch` | The job file as submitted. Its header carries the predictions written before submission. |
| `run.log` | Full output of `bootstrap/model/sporos_stage1_proofs.sh` (7,095 lines). The axiom report is at lines 7092 to 7094, followed by `SPOROS_STAGE1_PROOFS_OK`. |
| `axioms.txt` | The three `#print axioms` lines. |
| `scan.txt` | Per-file count of `sorry` and top-level `axiom` in the nine proof files, with the sha256 of each file. |
| `sorry_files_all.txt` | Result of the wide scan of `formal/Bootstrap` and `formal/Sporos` (one hit, a doc comment). |
| `lean_tree.txt` | File manifest of the Lean 4.33.0 toolchain the job used. |
| `SHA256SUMS` | sha256 of the six files above. |

Scheduler record (from `sacct`): proof step 00:37:42, MaxRSS 47434400K (45.2 GiB), 32 CPUs, state COMPLETED, exit 0:0. The scheduler accounting itself is not a file and is reported here as read.
