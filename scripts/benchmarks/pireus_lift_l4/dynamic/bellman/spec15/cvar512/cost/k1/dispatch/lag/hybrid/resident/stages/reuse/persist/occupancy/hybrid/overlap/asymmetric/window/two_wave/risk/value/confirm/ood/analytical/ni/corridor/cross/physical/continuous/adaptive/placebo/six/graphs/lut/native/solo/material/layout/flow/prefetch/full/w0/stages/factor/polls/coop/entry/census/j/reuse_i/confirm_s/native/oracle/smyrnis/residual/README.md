# Four-arm residual prediction

Use a private empty directory and absolute paths. The five-arm
[preparation](../five/README.md) provides fixed.ptx. The AR kernel
comes from the [six-arm experiment](../six/README.md). Set d to this
source directory, five to the earlier private preparation directory
and DS000102_ROOT to the local S4 derivative root.

```bash
set -euo pipefail
umask 077
python3 "$d/../roi.py" "$DS000102_ROOT" >provenance
cp "$five/fixed.ptx" .
bash "$d/build.sh"
sha256sum *.ptx run.py warm bold.raw >input.sha
tar czf bundle.tgz *.ptx run.py warm bold.raw input.sha
```

Unpack privately on each device. Run `sha256sum -c input.sha` and
`python3 run.py` with libcuda. Copy the nine *.gpu and *.state files
back under l4 and gb10. Keep individual series and traces private.

```bash
python3 "$d/verify.py" l4
python3 "$d/verify.py" gb10
for file in l4/*.gpu l4/*.state; do cmp "$file" "gb10/${file#*/}"; done
```

prepare.py forms independent CPU innovations. build.py injects the
selective rollback into the existing GP2 reference and kernel. ref.sio
warms both paths identically, then predicts on CPU. The warm file
contains only the Run 1 GP2 state and scalar initialization. launch.py
uses the existing Python driver helper to run the PTX kernels. pack.ptx
computes Run 2 innovations and EWMA on device. gate.ptx records the
pre-update, tentative and committed state. combine.ptx emits all four
forecasts. The GP2 trace stores issued corrections. Its internal loss
counter tracks the proposal and is never used for reported RMSE.

The verifier compares binary64 forecast words, GP2 traces and final
states, independently reconstructs the gate and tentative updates, and
checks restoration plus continuity into the next step on this panel.
The last committed state is checked at the start of padding. The
384-lane launch repeats cases. Score one copy and 146 TRs per subject.
The benchmark measures accuracy and state fidelity only.
