# Mirrored W0 on L4

Start with the [paired experiment](../README.md) environment and the original
W0 inputs. Set x to this script directory, out to a new sibling of the
mirror receipt and bridge to the Slurm remote.sh helper. Use an empty scratch
directory. The original array holds the five W0 job directories in panel
order. The worker reads the existing input files through symlinks and checks
their hashes against the W0 receipt.

```bash
set -euo pipefail
mkdir build "$out"
(cd build && bash "$x/build.sh" "$w0_build")
cp build/mirror.sha "$out/"
for c in {0..4}; do
    bash "$x/submit.sh" "$bridge" "${original[c]}" "$c"
done
bash "$x/collect.sh" "$bridge" "$out"
cd "$out"
sha256sum -c logs.sha
python3 -B "$x/report.py"
```

For offline verification run just the last two commands from the archived
receipt. The native Sounio executable extends the paired host with
per-sequence recapture. The timing rows contain sequence ID, batch count,
replay, arm (0 native, 1 shadow), slot, layout (0 ABBA, 1 BAAB, 2 AAAA,
3 BBBB), device ns and wall ns. The report checks the exact replay order
and keeps these repeated measurements together in the bootstrap.

Use an allocation with at least 12 GiB host RAM. The original collector
ran concurrently with submission to save Slurm controller records as jobs
completed. Start it in another terminal if the controller cache is short.
