# PIREUS-12 fast state

For four channels, retain four EMA words and four signed sum/difference
dyads. Omit zero logical words e8 through e11 and shift e12 through e15
down four places. The gate needs the omitted words, so keep the full
representation for gated controllers.

The existing Madaros refinement checker fixes every logical slot and
gate literal in projection.sio. check.py tests 73 mutations, executes
the native manifest, checks the permutation and emits physical constants
for arm D. This checks a closed projection. Arbitrary CUDA indexing,
driver arguments and future edits to the consumer are outside the proof.
layout.cuh implements the four specializations. The controller, checkpoint
and selective undo kernels come from factor32. reference.py builds the
signed CPU image before packing and checks exact zero extension.

## Reproduction

Use a fresh private directory, Python with assertions enabled and d set
to this source directory. multi points to the private multiregion run.
Keep the generated pool and bundle private.

```bash
python3 "$d/../scale/prepare.py" "$multi"
bash "$d/build.sh"
nvcc -std=c++17 -arch=compute_89 -ptx factor.cu -o factor.ptx
python3 "$d/compare.py"
bash "$d/assemble.sh"
sha256sum --quiet -c input.sha
```

Extract the bundle into a separate directory for each GPU and job
index 0 through 5. Run `python3 run.py "$index"` and
`cmp observed.json expected.json` there. Gather each directory under
l4 or gb10 by index beside expected.json. Run `python3 "$d/report.py"`
with NumPy and SciPy there or inside the archived receipt.

config.py sizes the active data. timing.py uses CUDA events for
checkpoint plus eight steps, bare advance and selective undo separately.
The host runner uses Python and the CUDA driver. The measured PTX is
compiled by nvcc. No CPU preparation or graph construction is timed.
