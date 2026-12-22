# Four layouts for indirect GP2 reads

Start in an empty directory with the pinned Madaros and the same
NVIDIA toolkit as the [material experiment](../README.md). Set x to
this directory and provide the previous material (50238) and resident
(49840) build directories.

```bash
bash "$x/build.sh" "$material" "$resident"
bash "$x/submit.sh"
# After successful completion
bash "$x/collect.sh"
```

The comparison uses the native GP2 ELF in benchmarks/gpu/gp2_layout_l4.sio.
The build requires byte identity of all nine original indirect cubins.
The benchmark uses four graph handles and the same immutable input bank
for validation of every layout. Layout conversion happens once on the GPU.
The bank containing the oracle remains allocated throughout the benchmark.

* Indirect uses 3272-byte records (640 input bytes plus CPU gold).
* Compact strips the CPU gold. Each 640-byte input starts with 17 i64 state
  words followed by 252 i16 samples, including metadata.
* Column moves the state into 17 arrays of 35564 contiguous words.
  Samples stay in record order, 504 bytes per record.
* Grouped uses Column, plus a timed warp-local bitonic sort on (ID, logical
  lane). Flow and the dense D workers read the sorted map. The probe and
  queue-indexed FinishD retain logical indices. No cross-warp changes occur.
  During audits a second kernel checks strict key ordering, original ID,
  warp membership and map consistency. Strict ordering of 32 valid keys
  establishes a permutation even with repeated IDs.

Every arm gets the same sequence of independent snapshots. Modes 0–2
check 250 steps with natural, forced B and forced D routes. Mode 3
checks each prefix, output fields, trace, four warp counts and routing.
Mode 4 checks every warmup output, records a separate diagnostic replay
and times twelve rounds ordered by a four-arm balanced square repeated
three times. The last batch is audited after each timed chain. Timing
includes preparing the map for every batch, submission and the final
stream fence per sequence. The CPU oracle, input uploads, initial layout
conversion, graph preparation and audit launches are outside timing.

Copy inputs.sha, layout.sha, job.log.gz and job.sensors.gz to a child
of the previous material receipt. Run the following from that child.

```bash
OPENBLAS_NUM_THREADS=1 python3 "$x/report.py"
python3 "$x/locality.py" "$resident/ids" >locality.csv
```

The report uses the median time per arm and sequence, summing medians
before computing throughput. Intervals are marginal paired percentiles
from 20000 bootstrap draws of 32 whole sequence IDs per family across
six families. The same weights are used for all arms. The separate
diagnostic replay reports arithmetic means by route. locality.py measures
runs of identical IDs on the input maps, not cache hits or DRAM traffic.
