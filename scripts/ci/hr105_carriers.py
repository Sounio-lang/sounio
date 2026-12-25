"""E418 must follow the carrier name and its lifetime across bootstrap generations."""
from pathlib import Path
import subprocess
import sys
import tempfile

source = Path("tests/compile-fail/adr049_e418_unadd_rounded_or_sealed.sio").read_text()
seal = "let _sealed = kulisch136_to_bits_rn(&acc)"
if source.count(seal) != 1:
    raise SystemExit("expected one seal in the E418 fixture")

with tempfile.TemporaryDirectory() as tmp:
    for case, replacement in [
        ("sealed", seal),
        ("other", "var other = kulisch136_zero()\n        let _sealed = kulisch136_to_bits_rn(&other)"),
        ("rebound", seal + "\n        acc = kulisch136_zero()"),
        ("unsealed", ""),
    ]:
        path = Path(tmp) / (case + ".sio")
        path.write_text(source.replace(seal, replacement))
        result = subprocess.run([sys.argv[1], "check", path], capture_output=True,
                                text=True, timeout=60)
        log = result.stdout + result.stderr
        if case == "sealed":
            ok = result.returncode == 1 and "error[E418]" in log
        else:
            ok = result.returncode == 0 and "check: OK" in log and "error[" not in log
        if not ok:
            raise SystemExit(f"{case}: unexpected verdict rc={result.returncode}\n{log[-1200:]}")
print("HR105_CARRIERS_PASS cases=4")
