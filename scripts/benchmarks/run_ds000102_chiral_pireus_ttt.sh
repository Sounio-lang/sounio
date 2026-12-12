#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DS_ROOT="${DS000102_ROOT:-/var/lib/cephfs-slurm/training/datasets-public/ds000102}"
if [ ! -d "$DS_ROOT/roi_timeseries_s4" ] && [ -d "/orangefs/training/datasets-public/ds000102/roi_timeseries_s4" ]; then
  DS_ROOT="/orangefs/training/datasets-public/ds000102"
fi

PTX_DIR="${PIREUS_FMRI_PTX_DIR:-/home/devsounio/projects/sounio/evals/2026-12-10-pireus-fmri-ds000102}"
OUT_DIR="${PIREUS_FMRI_OUT_DIR:-/home/devsounio/projects/sounio/evals/2026-12-10-pireus-fmri-ds000102}"
MADAROS="${SOUNIO_MADAROS_BIN:-/orangefs/training/claude/pireus-r4/round4-madaros.elf}"
mkdir -p "$OUT_DIR"

echo "=== [1/4] Verify OpenNeuro ds000102 PROVENANCE_SHA256 & 52 TSV Checksums ==="
python3 - "$DS_ROOT" <<'PY'
import hashlib, json, sys
from pathlib import Path

ds = Path(sys.argv[1])
prov = json.loads((ds / "PROVENANCE_SHA256.json").read_text())
summary = json.loads((ds / "roi_timeseries_s4" / "roi_extraction_summary.json").read_text())

assert prov["n_subjects"] == 26
assert summary["n_runs"] == 52

for name in ("dataset_description.json", "participants.tsv"):
    rec = next(f for f in prov["files"] if f["path"] == name)
    got = hashlib.sha256((ds / name).read_bytes()).hexdigest()
    assert got == rec["sha256"], f"SHA-256 mismatch on {name}: {got} != {rec['sha256']}"

ok = 0
for run in summary["runs"]:
    p = ds / "roi_timeseries_s4" / run["tsv"]
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    assert got == run["sha256"], f"SHA-256 mismatch on {run['tsv']}"
    ok += 1

print(f"PROVENANCE_VERIFIED: 2/2 metadata + {ok}/52 ROI/nuisance TSVs SHA-256 exact")
PY

echo "=== [2/4] Check Live NVIDIA L4 VRAM Guard (>= 512 MiB free required) ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  FREE_MIB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  echo "GPU_INFO=$(nvidia-smi --query-gpu=name,driver_version,memory.used,memory.free,memory.total --format=csv,noheader | head -n1)"
  if [ "${FREE_MIB:-0}" -lt 512 ]; then
    echo "ERROR: NVIDIA L4 free VRAM ${FREE_MIB} MiB < 512 MiB safety floor" >&2
    exit 1
  fi
fi

echo "=== [3/4] Compile ds000102_chiral_pireus_ttt_bold_eval.sio (Madaros E338..E349) ==="
export SOUNIO_STDLIB_PATH="$ROOT/stdlib"
ELF_BIN="/tmp/ds000102_chiral_pireus_ttt_bold_eval_$$.elf"
"$MADAROS" compile "$ROOT/benchmarks/fmri/ds000102_chiral_pireus_ttt_bold_eval.sio" -o "$ELF_BIN"
chmod +x "$ELF_BIN"

echo "=== [4/4] Execute N=26 Real Human BOLD Continual Benchmark + L4 Parity ==="
"$ELF_BIN" "$DS_ROOT" "$PTX_DIR" | tee "$OUT_DIR/ds000102_chiral_pireus_ttt_live.log"
rm -f "$ELF_BIN"
