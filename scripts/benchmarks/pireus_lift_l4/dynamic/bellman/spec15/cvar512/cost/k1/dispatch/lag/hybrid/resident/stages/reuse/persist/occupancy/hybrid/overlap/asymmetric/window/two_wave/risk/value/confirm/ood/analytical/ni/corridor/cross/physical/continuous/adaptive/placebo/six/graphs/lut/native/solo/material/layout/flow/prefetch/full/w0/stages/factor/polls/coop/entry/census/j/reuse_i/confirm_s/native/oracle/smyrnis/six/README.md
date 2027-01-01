# Causal ablation replay

Start from the [five-arm reproduction](../five/README.md) in a private
directory. Keep its CPU bank, eligibility vector and staged inputs.
Set five to that working directory and six to this source directory.
In a new empty private directory run

```bash
set -euo pipefail
umask 077
cp "$five"/{bold.raw,cases,k1.ptx} .
bash "$six/build.sh"
sha256sum *.ptx run.py cases slow bold.raw >input.sha
tar czf bundle.tgz *.ptx run.py cases slow bold.raw input.sha
```

On each GPU unpack the private bundle, check with `sha256sum -c input.sha`
and execute `python3 run.py`. Collect *.gpu and *.state into l4 and gb10.
Then run

```bash
python3 "$six/verify.py" l4 "$five"
python3 "$six/verify.py" gb10 "$five"
for file in l4/*.gpu l4/*.state; do cmp "$file" "gb10/${file#*/}"; done
```

The launcher reuses the five-arm driver and frozen baselines. The new
PTX kernel assigns each forecast its own thread and recomputes sufficient
statistics over the causal prefix. The CPU also checks each forecast by
a direct least-squares refit. Both GP2 arms use the same kernel. Config
5132 sets the existing off bit (8) relative to 5124. The modified Sounio
reference forces fast and velocity to zero from the first warmup sample.
The full arm retains the 357 historical audit fixtures. The ablation
cycles 26 inputs across lanes. Score only the first copy of each subject,
excluding padding and historical controls. Keep all individual data private.
