# GP2 seed replay and native CPU reference · 2026-12-31 UTC

Scope is the archived confirm_s input stream. The seed selection, policy,
schedule, synthetic scene and controller parameters were held fixed.
These CPU jobs do not measure GPU performance or provide a new prospective
sample. The [previous GPU comparisons](../README.md) remain separate.

## Regeneration

Job 63990 reconstructed the five panels from the archived seeds.csv
manifests. Job 63991 reconstructed the shared controls using the first
seed field of each frozen expected row. Both ran x86-64 Sounio programs.
The 44,049,096 panel bytes and 13,974,400 control bytes matched the archived
fixtures by cmp and SHA-256. Neither generator reads the archived states.
The expected scores remain a check on the independent predictor.
Panel 0 verification started with the archived control bytes while 63991
was running. Panels 1 through 4 used its regenerated output.

|Panel|Seeded records|Eligible|H16K1 rollbacks|
|---|---:|---:|---:|
|0|13,692|316|228|
|1|13,555|283|230|
|2|13,588|306|221|
|3|13,494|307|227|
|4|13,648|316|245|
|Total|67,977|1,528|1,151|

The 21,835 shared controls include 486 eligible cases. The rollback
counts are 181 for Guard, 357 for H16K1 and 277 for H16K8. Count each
control once across all panels. Rollback checks the 17 state words,
tail loss and trace with the single speculative prediction excluded.
The complete serialized bank, including that prediction, is compared
with the frozen implementation.

## Independent check

Each panel has 22,016 scheduled batches plus two control batches.
The [validation table](validation.csv) records byte counts checked by
cmp against a new run of the architecture-specific frozen C++ oracle.
The Sounio outputs were also checked against the preexisting panel.sha
and data.sha manifests. Both hosts consumed the same x86-generated
fixtures. On physical ARM64 the first three fresh records per panel
and the first three controls were also generated locally. The generator
smoke and rejection tests passed on x86-64 and Spark 3c59 (64026).

The first panel attempt on each host (64003 and 64005) failed the ID
digest alone. The first disagreement was byte 262,145, the first lane
after the two controls. The C++ cold pool uses the absolute pre-shuffle
lane index. Subtracting the hot count shifted cold IDs while leaving
eligibility and probe totals unchanged. The corrected runs retain the
original digest requirements.

See [Slurm accounting](jobs.psv), [executed binary hashes](compiled.sha)
and [verification logs](checks.txt). The build used the repository
madaros-linux-x86_64 and the [rebuilt AArch64 cross compiler](../arm64/build.sha).
Combined source names in the hash list are the staging names for the
concatenated common, stimulus and entry point files. Binary hashes
identify these runs and can depend on build paths.
