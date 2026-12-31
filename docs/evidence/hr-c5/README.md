<!-- docs:meta
topic_id: repo.docs.evidence.hr-c5.readme
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.evidence.hr-c5.readme
-->

# HR-C.5 · U250 replay after integration

On 2026-12-21 six Slurm allocations on `dl380-dl380-proxmox` ran five
existing U250 images on PCI device `0000:d8:00.1`. XRT 2.23.0 reported
the data clocks below. The [accounting](slurm.psv) includes setup jobs
and unsuccessful attempts. The [results](results.json) bind the six
completed tests to image, output and log hashes.

| Stage | Job | MHz | Measured result |
|---|---:|---:|---|
| HR7 | 48980 | 137 | 3,209 batch cases, zero differing words |
| HR8 | 48981 | 250 | Same 1,061,170 events and 51,344 output words, zero differences |
| HR9 | 48982 | 250 | 5,276 persistent queries, 84,416 words matched |
| HR10.7 | 48984 | 250 | Identical HR9 trace. UUID, lease, reserved and absent commands, injected acknowledgement loss, recovery and reopen passed |
| HR12 | 48985 | 250 | Three frames, 49,155 forward words, 49,154 exact inverses and one expected intervention. Four rejected commands |
| HR12 with HR-C.4 witness | 49045 | 250 | Two frames, 32,770 exact round trips and six rejected commands with payload and guard intact |

The [integer oracle](../hr-c1/f32.py) checked both new batch streams
and both persistent streams. There were 3,191 distinct batch traces.
Only host timings were excluded from historical batch equality.
The persistent traces and original HR12 board trace matched byte for byte.
The [HR12 auditor](../../../scripts/ci/hr120_audit.py) also reproduced
the archived HLS and route record with the new board output.

The [XRT adapter](../../../tests/hardware/hr120_xrt_witness.cpp) supplies
the kernel symbol to the unchanged [CPU witness](../../../tests/hardware/hr120_frame_witness.cpp).
Two passes cover every 9-bit tag at each of the 64 starting bit offsets
with side words zero and all ones respectively. Each pass covers half
the tags. The independent trace check rejected four separate one-bit
mutations in a forward word, a rejected payload, an inverse word and
the final guard. These controls ran on temporary copies.

## Provenance and limits

The integration base is `baf94346ead257d3161a2bd5c0a779fa1ef080fd`.
The [HR-C.3 receipt](../gen2-fixpoint/8327ef84506046135b796a189de1480169901c6372851db4d9c5c2ba73e7aa0b.receipt)
passed the strict receipt gate. Both archived compiler generations
matched its SHA-256. An exec trace confirmed the resolver's wrapper ran
gen2 for all three emissions. Generated C++ matched HR7 and HR8
(batch), HR10.7 (persistent), and HR12 (frames) byte for byte. HR9
is the historical adapter control. Its C++ differs from HR10.7.

The [manifest pins](images.tsv) match the frozen HR-C.0 inventory.
The launcher checked all staged inputs before and after execution.
For HR12 the archived manifest binds the board executable and UUID
obtained from the historical Slurm directory. The local archive
contains the image and manifest but omits those two files.

This replay establishes functional agreement on these inputs. It reuses
archived CPU and GPU traces, synthesis and routing. It makes no new
timing closure, throughput, power or physical reversibility claim.
XRT reported extra copies for unaligned batch buffers. The compiler
reported advisory `E-SRB-000` with an unknown science-boundary verdict.
The [recovery preconditions](../../guide/information-recovery.md) still apply.

## Reproduction in the lab

Run from the repository root. Set LAB to the HR-C.0 lab archive,
GEN2 to the receipt-matched ELF, and EMIT to a writable scratch directory.
RUN is the retained Slurm directory `/orangefs/training/hr-c5-20261221`
(mounted locally under `/var/lib/cephfs-slurm/training`).
The repository stores hashes and accounting. Raw files stay in the lab.

```bash
set -eo pipefail
D=docs/evidence/hr-c5
bash scripts/ci/gen2_receipt_gate.sh
python3 -B docs/evidence/hr-c0/verify.py --lab "$LAB"
ulimit -Ss 1048576
export MADAROS_RAW_BIN="$GEN2" SOUNIO_MADAROS_BIN="$GEN2"
export SOUNIO_STDLIB_PATH="$PWD/stdlib" SOUNIO_MADAROS_NOCACHE=1 MADAROS_VMEM_LIMIT_KB=unlimited
source scripts/lib/resolve_souc.sh
for f in hr63_reversible_batch hr102_accumulator hr120_recover; do
  "$SOUC_BIN" compile "examples/fpga/$f.sio" -t fpga-u250 -o "$EMIT/$f.cpp"
done
python3 -B "$D/verify.py" "$LAB" "$RUN" "$EMIT" | cmp - "$D/results.json"
```

For a fresh run use a new sibling directory visible on the submit and
compute hosts. Set RUN to its cluster path. Job 48987 stopped before
execution because the worker lacked g++. The pending library copy
48990 was cancelled. CPU job 49044 copied the worker's
`/opt/xilinx/xrt/lib/libxrt_coreutil.so.2` to `$RUN/libxrt_copy.so`.
The successful witness job logged the runtime library hash. The verifier
matched it to the local copy. Build and link on the submit host.

```bash
cp "$D/images.tsv" "$RUN/"
g++ -std=c++17 -O2 -I"$LAB/hr10.7/include" -c tests/hardware/hr120_xrt_witness.cpp -o "$RUN/adapter.o"
g++ -std=c++17 -O2 -c tests/hardware/hr120_frame_witness.cpp -o "$RUN/witness.o"
(cd "$RUN" && g++ adapter.o witness.o ./libxrt_copy.so -pthread -luuid -o witness &&
  sha256sum adapter.o witness.o witness >objects.sha256)
for stage in hr7 hr8 hr9 hr107 hr120 witness; do
  job=$(sbatch --parsable --wait --output="$RUN/u250-%j.log" "$D/physical.sbatch" "$RUN" "$stage")
  echo "$stage $job" >>"$RUN/jobs"
done
sacct -X -j "$(awk '{print $2}' "$RUN/jobs" | paste -sd,)" -P \
  -o JobID,Partition,State,ExitCode,Elapsed,NodeList,AllocTRES%100 >"$RUN/slurm.psv"
python3 -B "$D/verify.py" "$LAB" "$RUN" "$EMIT"
```

The launcher consolidates the two submission variants. The first five
jobs used four CPUs and 16 GiB in the FPGA partition. Job 49045 used
the all partition with 1 GiB and the same exclusive U250 allocation.
Fresh runs have different job IDs, logs and host timings.
