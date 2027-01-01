# S4 multiregion accuracy and state replay

Use an empty private directory, absolute source directory d, DS000102_ROOT
and the earlier [five-arm staging directory](../five/README.md) five.
The host needs NumPy, g++, the same Madaros build as the
[gain experiment](../gain/README.md) and the CUDA toolkit for PTX generation.

```bash
set -euo pipefail
umask 077
bash "$d/build.sh" "$DS000102_ROOT" "$five"
nvcc --fmad=false -arch=compute_89 -ptx "$d/panel.cu" -o panel.ptx
sha256sum panel.ptx run.py data warm var >input.sha
tar czf bundle.tgz panel.ptx run.py data warm var input.sha
```

The initial run compiled PTX on L4 with CUDA 13.0.88. Unpack privately on
each GPU, check input.sha with sha256sum -c and run python3 run.py with
libcuda. Retrieve pred.gpu, trace.gpu and sizes.gpu to l4 and gb10.

```bash
for gpu in l4 gb10; do python3 "$d/verify.py" "$gpu"; done
for file in l4/*.gpu; do cmp "$file" "gb10/${file#*/}"; done
```

Madaros builds independent Sounio references for Run 1 warm states and
Run 2 Fixed16 and gated traces. The CUDA C++ replay specializes this
cohort's single occupied profile. It shares common AR and profile
calculations across arms. The GPU receives warm states and calibration
parameters, never reference predictions. The same source builds a CPU
replay with contraction disabled. Additional checks compare to Sounio
proposals, Python AR2 and a direct augmented least squares VAR fit.

The bank uses the signed dyads from stdlib/algebra/sedenion_adaptation.sio.
For component q and region r, axis = (r & 2) + q. Write a delta at i and
a signed delta at i XOR 9. Decode by adding the signed second coordinate
to the first and halving. Adjacent regions have opposite signs and share
both physical coordinates for fast and velocity. EMA occupies slots 0–3
and E stores gate evidence at 8–11. A restoration uses the inverse delta
for only the selected region. No SO(4) mixing or compiler certificate
is assumed. The 16-word snapshot in the audit checks exact restoration
before evidence and observation history advance.

One GPU thread handles each subject and perturbation condition. Memory
figures are sizeof standalone state layouts on the device. Exclude the
audit snapshot, input/output arrays, device workspace and temporaries.
Do not interpret these as measured VRAM consumption or throughput.
Keep input bundles, reference traces and individual results private.
