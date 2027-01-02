# Native PIREUS-12, 2027-01-02

Six Kubernetes jobs on one L4 and six tasks of array 66133 on one GB10.
See native/oracle/smyrnis/n12 for scripts. Protocol SHA256
1115b3e8b7f4451b1aed340fa1fef15b62f559a5832c2d8e0266c98078b1dfe8.
The final rebuilt Madaros emitted byte-identical native.ptx to the tested
build after adding a diagnostic for the rejected gated mode. The CLI
matched the independently compiled emitter. The 54 CPU references matched
the corresponding previous p12 images. No new participants or accuracy
endpoint. The pool repeats 16 windows from each of 26 subjects.

Geometric means of channel Gsteps/s including one checkpoint per eight
steps. Each job uses medians over 12 rounds after three warmups. The six
channel counts (32, 48, 64, 96, 128, 256) have equal log weight within job.
Brackets give nominal paired 95% log-t intervals over jobs, without
multiplicity correction. Order rotates and reverses across jobs.

| GPU | mode | linear | manual | native | vs linear % | vs manual % |
|---|---|---:|---:|---:|---:|---:|
| L4 | budget |100.981|100.947|107.846|6.80 [6.60,6.99]|6.83 [6.72,6.95]|
| GB10 | budget |34.391|34.343|34.600|0.61 [0.17,1.05]|0.75 [0.36,1.14]|
| L4 | fixed |81.720|81.754|83.987|2.77 [2.60,2.95]|2.73 [2.53,2.93]|
| GB10 | fixed |61.936|62.148|62.561|1.01 [-1.65,3.75]|0.67 [-1.71,3.10]|
| L4 | matched |94.284|94.171|100.341|6.42 [6.23,6.62]|6.55 [6.44,6.66]|
| GB10 | matched |32.016|32.089|32.110|0.30 [0.02,0.57]|0.07 [-0.49,0.62]|

Budget covers 9 MiB active plus 9 MiB snapshot at 12 bytes/channel
per image. Matched pads to 16 bytes/channel at the same total. Fixed
uses 4096 banks at natural stride. Host overhead, setup and undo are
excluded from protected throughput. At budget, native selective undo
costs 6.648 us/batch on L4 and 15.185 us/batch on GB10, increases
of 3.88% [3.64,4.13] and 6.71% [2.23,11.39] over manual.
The native kernel decodes each pair together and re-encodes the full
quartet. The manual implementation updates individual logical values.
This comparison includes scheduling and implementation differences.
The linear control retains the earlier sum/difference encoding.

All 648 job cells matched the CPU checkpoint, clean, shocked and restored
SHA256 images with zero narrowing failures. The +512 impulse changes
one target per bank. Expected recovery restores its initial value and
keeps every other channel at its clean final value. The 5,336,064
restores and 383,947,776 peer checks include repeated inputs.
ptxas.txt lists native then CUDA sm_89 offline assembly statistics.
rounds.csv and audit.csv reproduce the tables with report.py.
