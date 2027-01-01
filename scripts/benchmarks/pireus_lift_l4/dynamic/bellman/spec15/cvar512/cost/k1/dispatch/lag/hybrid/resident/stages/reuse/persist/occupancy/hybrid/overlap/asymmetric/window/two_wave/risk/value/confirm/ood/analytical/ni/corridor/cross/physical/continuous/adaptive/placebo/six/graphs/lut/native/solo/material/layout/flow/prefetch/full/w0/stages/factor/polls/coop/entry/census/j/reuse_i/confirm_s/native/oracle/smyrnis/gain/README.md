# Replaying six output gains

Use a private empty directory. Set d to this source directory, five to
the private [five-arm preparation](../five/README.md) and DS000102_ROOT
to the local derivative root. The build reuses the
[residual pipeline](../residual/README.md) and its prerequisites.

```bash
set -euo pipefail
umask 077
python3 "$d/../roi.py" "$DS000102_ROOT" >provenance
cp "$five/fixed.ptx" .
bash "$d/build.sh"
sha256sum *.ptx run.py warm sums bold.raw >input.sha
tar czf bundle.tgz *.ptx run.py warm sums bold.raw input.sha
```

The additional Madaros build captures GP2 forecasts from Run 1 with
the entire Run 2 innovation suffix zeroed. It checks the warm state
against the ordinary build. Only two extra integer sums per participant
are sent to the GPU. The existing Python Driver API launcher runs the
original kernels before the new gain.ptx output kernel. It has no
write access through its code to the controller state. Its nine output
words per step are the six predictions followed by D, E and F gains.

On each GPU unpack the bundle privately, check `sha256sum -c input.sha`
and execute `python3 run.py`. Return *.gpu and *.state to l4 and gb10
directories, respectively. Then run

```bash
python3 "$d/verify.py" l4
python3 "$d/verify.py" gb10
for file in l4/*.gpu l4/*.state; do cmp "$file" "gb10/${file#*/}"; done
```

Verification first runs the original rollback and prediction audit.
It then compares the six final forecasts and three gain paths against
an independent exclusive prefix sum using CPU traces. With the original
private replay available, also compare its nine output files with their
current counterparts. Keep participant series, calibration sums and
binary traces private.
