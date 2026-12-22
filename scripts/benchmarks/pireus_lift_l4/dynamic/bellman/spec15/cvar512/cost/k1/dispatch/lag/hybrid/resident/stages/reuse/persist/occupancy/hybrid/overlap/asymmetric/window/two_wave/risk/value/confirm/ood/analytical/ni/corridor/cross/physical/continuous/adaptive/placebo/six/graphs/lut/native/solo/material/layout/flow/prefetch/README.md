# Selective prefetch on frozen RP

Start in an empty scratch directory with NVIDIA pointing to the toolkit
containing bin/ptxas and bin/nvdisasm (CUDA 12.9.86). Set x to this
script directory, flow to the [50996 build](../README.md), resident
to the 49840 resident build, and receipt to a new directory next to
the committed prefetch receipt. Analysis alone needs only Python with
NumPy, this checkout and the last command run in the committed receipt.

```bash
bash "$x/build.sh" "$flow" "$resident"
bash "$x/loads.sh" >loads.txt
bash "$x/submit.sh"
# After Slurm completion
bash "$x/collect.sh"
cp job.*gz inputs.sha flow.sha assembly.txt ptx.sha loads.txt "$receipt/"
cd "$receipt"
OPENBLAS_NUM_THREADS=1 python3 -B "$x/report.py"
```

The Sounio host, CPU records, panel, maps and non-Flow16 workers must
match the original hashes. Build-time PTX substitution uses the RP
worker (Flow6 of job 50996) as the new Flow0. Assembly compares both
cubins byte for byte. The specialized kernel requires steps=16 and
config=5124. Three bits select the loading schedule.

* A (1) starts the next sample load before processing the current one.
  The first value is primed outside the loop. The last never reads ahead.
* W (2) loads an aligned pair of i16 samples as a single u32. The bank
  stride is 3272 bytes and samples begin at byte 140. Sign extension
  extracts the low half before the logical shift. AW primes the first
  pair, then loads the next pair only at odd indices through 13.
* F (4) primes the first historical sample at the start of each risk
  rotation and loads the next one only if h+1 is below the horizon.
  The circular index stays in 0..15 for horizons 8 and 16.

These are explicit register loads. No cache hint or policy change is
required. The disassembly filter is specific to the pinned binaries and
excludes header and flag loads. It is a static check, independent of
dynamic traffic or cache hit rates. The report keeps the original
bootstrap seed and adds a simultaneous wall-rate band based on the
95th percentile of the maximum absolute centered bootstrap deviation
across all eight arms.
