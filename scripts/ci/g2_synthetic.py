"""Check the G2 pipeline on artificial arrays. No cohort data is read."""
from pathlib import Path
from statistics import variance
import math
import struct
import subprocess
import sys
import tempfile


def oracle(amplitudes):
    # All seven vectors of each synthetic subject have one identical
    # nonzero component. Every labeling therefore gives the same energy.
    energies = [a**6 for a in amplitudes]
    left, right = energies[:2], energies[2:]
    a, b = sum(left) / 2, sum(right) / 2
    d = (a - b) / math.sqrt((variance(left) + variance(right)) / 2)
    seed = 42
    count = 0
    for _ in range(1000):
        shuffled = energies.copy()
        for i in range(3, 0, -1):
            seed = seed * 16807 % 2147483647
            j = seed % (i + 1)
            shuffled[i], shuffled[j] = shuffled[j], shuffled[i]
        count += abs(sum(shuffled[:2]) - sum(shuffled[2:])) >= 2 * abs(a - b)
    return [f"  ASD: {a:.6f}", f"  TD:  {b:.6f}", f"  Cohen d = {d:.6f}",
            f"  p = {count / 1000:.6f}"]


def check(lean, madaros):
    source = Path("tests/run-pass/g2_abide_sounio.sio").resolve()
    values = [1, 2, 0, 1]
    expected = oracle(values)
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "artifacts/research/abide/frames.bin"
        data.parent.mkdir(parents=True)
        for engine, cmd in [("lean", [lean, source]), ("madaros", [madaros, source, "-o"])]:
            elf = Path(tmp) / engine
            subprocess.run([*cmd, elf], check=True, timeout=120, stdout=subprocess.DEVNULL)
            elf.chmod(0o700)
            data.unlink(missing_ok=True)
            missing = subprocess.run([elf], cwd=tmp, capture_output=True, timeout=10)
            if missing.returncode != 1 or b"frames.bin not found" not in missing.stdout:
                raise SystemExit(f"{engine} failed missing input control")
            data.write_bytes(struct.pack("<qq", 2, 2) + b"".join(
                (struct.pack("<d", a) + bytes(199 * 8)) * 7 for a in values))
            lines = subprocess.check_output([elf], cwd=tmp, text=True, timeout=120).splitlines()
            i = lines.index("Best Fano energy (max over 7!=5040 labelings):") + 1
            if lines[i:i + 4] != expected or "ASD n=2  TD n=2" not in lines:
                raise SystemExit(f"{engine} expected {expected}, got {lines}")
            print(engine, "G2 synthetic frames OK", expected)


if __name__ == "__main__":
    check(*sys.argv[1:])
