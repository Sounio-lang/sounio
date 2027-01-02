# PIREUS-12 on NVIDIA L4 and GB10, 2027-01-02

Source under the native benchmark tree in oracle/smyrnis/p12.
Protocol SHA256 c438f6a1bc4b007733a3e7d8dbf05669ac046dff8e4e16aba8e77d752af358b9.
Madaros from 8226f89ed8 accepted the ungated projection and rejected
all 73 mutations with E042. CUDA 13.0.88 emitted a single compute_89
PTX module for both GPUs. C and D advance bodies match after renaming
parameters and local labels. Setup and undo bodies differ.

Geometric means in billions of channel steps/s including checkpoint.
A is linear12, B full PIREUS, C manual12, D checked12. Intervals are
nominal paired 95% Student intervals on log ratios over six jobs per
device. Each job uses the median of 12 rounds after three warmups and
equal log weight for each of 32, 48, 64, 96, 128 and 256 channels.

| GPU | mode | A | B | C | D | D/B gain % [95%] | D/A gain % [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| L4 | matched |94.217|94.077|94.195|94.146|0.07 [-0.05,0.20]|-0.08 [-0.26,0.11]|
| L4 | budget |100.910|94.078|100.825|100.885|7.24 [7.03,7.44]|-0.03 [-0.13,0.08]|
| L4 | fixed |81.687|76.722|81.677|81.670|6.45 [6.31,6.59]|-0.02 [-0.12,0.07]|
| GB10 | matched |32.468|32.530|32.541|32.567|0.11 [-0.38,0.62]|0.31 [-0.47,1.09]|
| GB10 | budget |34.419|32.519|34.434|34.401|5.79 [4.76,6.82]|-0.05 [-0.48,0.38]|
| GB10 | fixed |61.228|48.238|61.665|61.577|27.65 [26.31,29.01]|0.57 [-0.19,1.34]|

Matched pads every quartet to 16 words. Budget uses natural stride
and, like matched, touches 9 MiB live plus 9 MiB checkpoint. Fixed
uses 4096 banks and natural stride. D uses 12 bytes per channel live,
24 including snapshot, versus B at 16 and 32. These are working sets.
The harness preallocates common maximum buffers. The advantage over B
disappears under padding. No pooled D/A or D/C interval excludes zero.
The GB10 fixed result varies with size and does not establish a cause.

Each job matched all 288 CPU SHA256 checks over checkpoint, clean,
shocked and restored images. A +512 impulse hits one channel per bank.
The expected rollback image joins that channel's initial state to the
other channels' clean final states. Across 12 jobs this covers 6,902,784
target restores and 497,986,560 untargeted channel checks, with no
i32 narrowing errors. These repeat the same drives from 26 subjects
and 16 windows. They measure fast-state isolation and performance,
with no new independent subjects or predictive accuracy claims.

audit.csv records identities and digest of each job's complete hash
manifest against reference.sha. rounds.csv contains the event samples.
report.py regenerates jobs.csv, summary.csv and ratios.csv.
