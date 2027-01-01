# Five-arm prediction audit

Use an empty private directory with absolute paths to this directory
(`five`), the original native GP2 control bundle (`arch89`), the x86
executables from the [parent build](../README.md) (`bin`) and the S4
derivative root (`DS000102_ROOT`). Use Python 3 with NumPy on the CPU.
The GPU launcher needs Python 3 and libcuda.

```bash
set -euo pipefail
umask 077
python3 "$five/../roi.py" "$DS000102_ROOT" >provenance
"$bin/bold" <bold.raw >fresh
cat "$arch89"/{inputs,expected} fresh |
  "$bin/bank" 3>bank 4>eligibility 5>size >oracle.log
python3 "$five/prepare.py" "$arch89/Fast250.ptx"
bash "$five/reference.sh"
cp "$five"/{base.ptx,run.py} .
sha256sum *.ptx run.py cases bold.raw >input.sha
tar czf bundle.tgz *.ptx run.py cases bold.raw input.sha
```

Unpack the private bundle in a clean directory on each GPU. Run
`sha256sum -c input.sha && python3 run.py && sha256sum *.gpu *.state`.
Bring the seven binary outputs back into l4 and gb10 directories.
Run `python3 "$five/verify.py" l4` and repeat for gb10. Compare corresponding
files with cmp. Discard private inputs and traces after verification.

The original Fast250.ptx SHA-256 is
`2c96e7b9afb0c76619befa5958f7263fe23eed431429bea900bcc6d8f5a38663`.
The audit uses six 64-lane tiles with one ignored duplicate. The threshold
is attached to input word 408, outside the 250 samples. Output trace word
279 records eligibility. The GPU receives the warm state, prefix metadata
and packed signal. Reference result and trace payloads are cleared. The
CPU computes the original bank with Madaros and separately runs the
calibrated and fixed references. The additional PTX entry computes the
two baselines on device. This is an untimed kernel audit with a Python
Driver API launcher. No CUDA Graph dispatch performance is inferred.
