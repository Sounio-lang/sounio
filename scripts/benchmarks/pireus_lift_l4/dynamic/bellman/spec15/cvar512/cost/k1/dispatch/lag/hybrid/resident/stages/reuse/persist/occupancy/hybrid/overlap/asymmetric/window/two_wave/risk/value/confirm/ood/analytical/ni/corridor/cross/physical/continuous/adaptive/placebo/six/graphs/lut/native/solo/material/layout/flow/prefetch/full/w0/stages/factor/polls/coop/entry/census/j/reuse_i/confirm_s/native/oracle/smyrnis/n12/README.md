# Native fast controller

Madaros emits init2, step2 and undo2 directly from
self-hosted/gpu/pireus12_ptx.sio. The specialization computes the union
of the four EMA fields, the four sum axes and their XOR-9 partners, plus
four evidence fields when gated. A logical index maps to the number of
live bits below it. The ungated mask is 0xf0ff. The gated mask is 0xffff
and requires the existing full implementation. This is compile-time
liveness for this controller's field model, with no general IR analysis.

The ABI uses the factor32 SoA layout. Launch exactly one thread per
quartet and bank for init and step, one per bank for undo. Use a positive
bank count divisible by 128 and channels divisible by four. Stride is in
i32 words per quartet, normally 12. Use test sizes in config.py to stay
within the u32 indexing domain. Drives are i16 and arithmetic is i64.
Inputs must satisfy the signed dyad parity invariant and the replay bounds.
The caller must check the narrowing failure counter before accepting output.
Undo restores a logical channel by unpacking both quartets and re-encoding
after substitution. This preserves the paired channel in shared slots.

## Reproduce

Rebuild on a compiler build worker from the repository root, with an
absolute writable output path cc. Use a fresh private scratch directory
for the benchmark, d pointing to this directory and multi to the private
multiregion replay input.

```bash
ulimit -s unlimited
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
bin/souc-lean-single-x86_64 self-hosted/compiler/main.sio "$cc"
chmod +x "$cc"
cd "$scratch"
bash "$d/check.sh" "$cc"
python3 "$d/../scale/prepare.py" "$multi"
bash "$d/prepare.sh" "$cc"
nvcc -std=c++17 -arch=compute_89 -ptx controls.cu -o factor.ptx
bash "$d/assemble.sh"
```

Only the two controls and the shared checkpoint and timing lead use
NVCC. The Python driver loads separate modules. Index 0 selects CUDA
suffix 0, index 1 selects CUDA suffix 2 and index 2 selects Madaros
suffix 2. Use Python with assertions enabled. Keep pool and bundle private.
Unpack bundle.tgz in each l4/0 through l4/5 and gb10/0 through gb10/5
directory on the appropriate worker. Run sha256sum -c input.sha, then
python3 run.py INDEX and cmp observed.json expected.json. Collect the
two output files per job, l4/INDEX/pod and the Slurm array ID in job8.
From scratch run python3 "$d/audit.py" "$receipt" and python3 "$d/report.py".
The latter also runs inside the archived receipt with NumPy and SciPy.
