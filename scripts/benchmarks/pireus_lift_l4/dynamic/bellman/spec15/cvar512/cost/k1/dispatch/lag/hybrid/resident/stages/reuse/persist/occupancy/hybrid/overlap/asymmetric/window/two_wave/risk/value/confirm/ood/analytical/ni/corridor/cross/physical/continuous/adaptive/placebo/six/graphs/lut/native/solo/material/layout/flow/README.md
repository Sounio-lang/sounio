# GP2 Flow16 factorial on the indirect layout

Use an empty build directory. Set x to this script directory, layout to
the [50338 build](../README.md), resident to the original 49840 build,
and NVIDIA to the toolkit directory containing bin/ptxas (12.9.86).
Use the pinned Linux x86-64 Madaros in the checkout.

```bash
bash "$x/build.sh" "$layout" "$resident"
sha256sum *.ptx >ptx.sha
bash "$x/submit.sh"
# Once the Slurm job completes
bash "$x/collect.sh"
cp job.*gz inputs.sha flow.sha assembly.txt ptx.sha "$receipt/"
cd "$receipt"
OPENBLAS_NUM_THREADS=1 python3 -B "$x/report.py"
```

Use a fresh receipt directory alongside the original flow receipt so
the relative references to frozen CPU data and parent manifests resolve.
For analysis alone, run the last command in the committed flow receipt.
Keep Python assertions enabled. Python prepares PTX and analyses logs.
The native Sounio ELF runs all GPU tests.

The three mask bits in variants.py select the following transformations.

* L delays six immutable record loads until consumer blocks.
* R recomputes output, state and trace addresses, length and half-gate.
* P fixes steps at 16 and config at 5124, pruning the long-window
  checkpoints and the loop entry for sample 17. It retains the terminal
  fit and rollback logic. Five undefined long-window diagnostics at
  byte offsets 152, 168, 176, 184 and 192 are zero-filled in P. They
  are outside the prefix comparison contract.

Only bind the specialized workers to that prefix. The 250-step controls
share the original generic worker. Flow0 must assemble byte-identically
to the previous worker. The benchmark leaves the production path intact.
Optionally run `python3 "$x/plot.py"` with Matplotlib to render flow.png.
