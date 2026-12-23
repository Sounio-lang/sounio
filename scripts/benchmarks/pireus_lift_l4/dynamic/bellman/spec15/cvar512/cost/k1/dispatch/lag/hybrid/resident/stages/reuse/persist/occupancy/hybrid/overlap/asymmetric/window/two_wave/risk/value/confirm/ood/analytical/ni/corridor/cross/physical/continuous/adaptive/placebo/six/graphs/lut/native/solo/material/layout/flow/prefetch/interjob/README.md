# Repeating the RP confirmation

For analysis alone, run the last command below in the interjob receipt
directory. Use NumPy with Python assertions enabled.

For a new experiment use the [parent build](../README.md) already staged
on the GPU node. Set bridge to the ni/remote.sh script, remote to that
staged directory, parent to the local prefetch receipt and x to this
script directory. Start from empty scratch and keep the new output
directory alongside the original interjob receipt for relative paths.
Submission checks both parent manifests and all remote hashes. Each
allocation launches the original eight-arm executable. Arm zero alone
is used for the preselected RP endpoint.

```bash
bash "$x/submit.sh" "$bridge" "$remote" "$parent"
bash "$x/collect.sh" "$bridge" "$remote"
cp jobs accounting.txt *.gz "$out/"
cd "$out"
OPENBLAS_NUM_THREADS=1 python3 -B "$x/report.py"
```

The collector waits for every job to complete. A failed check invalidates
the run. The logs include the full schedule so arm ordering can be audited.
