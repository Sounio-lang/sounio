# Matched EWMA output calibration

Use a private empty directory. Set d to this source directory,
five to the private [five-arm preparation](../five/README.md),
prior to the native/smyrnis/gain receipt directory and DS000102_ROOT
to the S4 derivative root. Follow the [gain build](../gain/README.md)
prerequisites. Keep the input bundle and individual predictions private.

```bash
set -euo pipefail
umask 077
python3 "$d/../roi.py" "$DS000102_ROOT" >provenance
cp "$five/fixed.ptx" .
bash "$d/../gain/build.sh"
bash "$d/extend.sh" "$prior"
sha256sum *.ptx run.py warm sums bold.raw train114 >input.sha
tar czf bundle.tgz *.ptx run.py warm sums bold.raw train114 input.sha
```

The extension verifies the previous manifest before adding the PTX
comparator to the Python CUDA Driver API launcher. Only the training
innovations at indices 32 through 145 enter its calibration loop.
The final output has five predictions and the frozen EWMA coefficient
per person and time step. The prior F now occupies column E.

Unpack the bundle privately on each device, check `sha256sum -c input.sha`
and run `python3 run.py`. Collect *.gpu and *.state into l4 and gb10.
Verify the old files against the pinned receipt, repeat the CPU and
rollback checks and compare every forecast and coefficient word.

```bash
for device in l4 gb10; do
    python3 "$d/verify.py" "$device" "$prior/$device.sha"
done
for file in l4/*.gpu l4/*.state; do cmp "$file" "gb10/${file#*/}"; done
```
