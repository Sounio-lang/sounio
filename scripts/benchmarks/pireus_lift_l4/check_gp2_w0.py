"""Check the GP2 W0 L4 reference offline without rewriting the receipt."""
import csv
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
RECEIPT = ROOT / "docs/gpu/receipts/2026-12-18-pireus-cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/flow/prefetch/full/w0"
HARNESS = ROOT / "scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/flow/prefetch/full/w0"
SOURCE = ROOT / "benchmarks/gpu/gp2_w0_l4.sio"


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check():
    require(digest(SOURCE) == "dc47f143dc3edfd67ffab0503d4044fd32f5e96b8a529349a4dd12e63d1bbe17", "W0 source differs from job 52937")
    require(digest(HARNESS / "report.py") == "b4f1928a42b331752adbe4f4954b3a0f0b479280d62dd2f084692e711b0bc271", "Analysis changed")
    require(digest(RECEIPT / "intervals.csv") == "0f3578ed68eed13cda57bf5cc82a1fb7ce7e3966cea122ded00ac987f1158608", "Frozen IC changed")
    require(digest(RECEIPT / "rates.csv") == "d9428f50044bd0e27fa43ff59ebb4c9ab6dad2aa1d1feb475330ae7ead3cd836", "Frozen rates changed")
    require(digest(RECEIPT / "logs.sha") == "ae91dbe9889def3767b2d09e131912dbf0be6c85e716de84d7ada45ffeb1ddc7", "Log manifest changed")
    with tempfile.TemporaryDirectory() as tmp:
        # Preserve the ancestor names used by the seed disjointness checks.
        copy = Path(tmp) / RECEIPT.relative_to(ROOT)
        shutil.copytree(RECEIPT, copy)
        for parent in RECEIPT.parents:
            if parent == ROOT:
                break
            seeds = parent / "seeds.csv"
            if seeds.exists():
                shutil.copy(seeds, Path(tmp) / seeds.relative_to(ROOT))
        shutil.copy(RECEIPT.parent / "frozen.sha", copy.parent)
        subprocess.run(["sha256sum", "--quiet", "-c", "logs.sha"], cwd=copy, check=True)
        for name in ("intervals.csv", "rates.csv"):
            (copy / name).unlink()
        subprocess.run([sys.executable, "-B", HARNESS / "report.py"], cwd=copy,
                       stdout=subprocess.DEVNULL, check=True)
        for name in ("intervals.csv", "rates.csv"):
            require(digest(copy / name) == digest(RECEIPT / name), f"Mismatch in {name}")
        with (copy / "intervals.csv").open() as f:
            row, = (r for r in csv.DictReader(f)
                    if r["resampling"] == "nested" and r["metric"] == "wall_Mps")
        require(float(row["lo"]) > 83, "W0 lower bound failed")
        print("GP2 W0 PASS", row["estimate"], "M/s  95% CI", row["lo"], row["hi"])


if __name__ == "__main__":
    check()
