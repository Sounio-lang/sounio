#!/usr/bin/env bash
# I0 item 8: TRIBE-v2 audio-only inference smoke on a typed x86 GPU.
# Preparation parent: 9089102ae; source commit af58661; no Llama/V-JEPA2 load.
# The job uses the pre-staged public weights and a synthetic 30 s WAV only.
# Submit with: cat this-file /etc/ssl/certs/ca-certificates.crt | sbatch -

#SBATCH --job-name=tribe-i0-smoke
#SBATCH --partition=gpu-orangefs
#SBATCH --qos=gpuorangefs
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/orangefs/training/claude/tribe-music/receipts/tribe-smoke/slurm-%x-%j.out
#SBATCH --error=/orangefs/training/claude/tribe-music/receipts/tribe-smoke/slurm-%x-%j.err

set -euo pipefail

BASE=/orangefs/training/claude/tribe-music
MODEL_ROOT="$BASE/models"
TRIBE_WEIGHTS="$MODEL_ROOT/tribev2"
W2V_WEIGHTS="$MODEL_ROOT/w2v-bert-2.0"
W2V_MODEL_ID=facebook/w2v-bert-2.0
RESULT_ROOT="$BASE/receipts/tribe-smoke"
RESULT_DIR="$RESULT_ROOT/job-${SLURM_JOB_ID}"
SCRATCH="/tmp/tribe-i0-${SLURM_JOB_ID}"
SRC="$SCRATCH/tribev2"
VENV="$SCRATCH/venv"
HF_HOME="$SCRATCH/hf-home"
PIP_CACHE_DIR="$SCRATCH/pip-cache"
EXPECTED_COMMIT=af58661
GET_PIP_SHA='356e0d0de21cdc348c3394084d90939b85e4246c4d14c76aee6ca4f46646ea98'

mkdir -p "$RESULT_DIR" "$SCRATCH" "$HF_HOME" "$PIP_CACHE_DIR"
export HOME="$SCRATCH/home"
export XDG_CACHE_HOME="$SCRATCH/xdg-cache"
export PIP_CACHE_DIR
mkdir -p "$HOME" "$XDG_CACHE_HOME"
git clone --filter=blob:none --no-checkout https://github.com/facebookresearch/tribev2.git "$SRC" \
  > "$RESULT_DIR/git-clone.log" 2>&1
git -C "$SRC" checkout --detach "$EXPECTED_COMMIT" >> "$RESULT_DIR/git-clone.log" 2>&1
test "$(git -C "$SRC" rev-parse --short=7 HEAD)" = "$EXPECTED_COMMIT"

python3 -m venv --without-pip "$VENV"
GET_PIP="$SCRATCH/get-pip.py"
python3 - "$GET_PIP" <<'PY'
import pathlib
import sys
import urllib.request

target = pathlib.Path(sys.argv[1])
urllib.request.urlretrieve("https://bootstrap.pypa.io/get-pip.py", target)
PY
printf '%s  %s\n' "$GET_PIP_SHA" "$GET_PIP" | sha256sum -c
"$VENV/bin/python" "$GET_PIP" --no-cache-dir \
  > "$RESULT_DIR/pip-bootstrap.log" 2>&1
"$VENV/bin/python" -m pip install \
  'torch==2.6.0' 'torchvision==0.21.0' 'numpy==2.2.6' 'exca==0.5.20' \
  'neuralset==0.0.2' 'neuraltrain==0.0.2' 'x_transformers==1.27.20' \
  pandas pydantic requests tqdm einops pyyaml huggingface_hub soundfile \
  julius Levenshtein moviepy transformers gtts langdetect spacy \
  > "$RESULT_DIR/pip-install.log" 2>&1
"$VENV/bin/python" -m pip install --no-deps -e "$SRC" \
  >> "$RESULT_DIR/pip-install.log" 2>&1

export HF_HOME
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

WEIGHTS_COMMIT=f894e783020944dcd96e5568550afe2aa9743f9f
test "$(git -C "$TRIBE_WEIGHTS" rev-parse HEAD)" = "$WEIGHTS_COMMIT"
git -C "$TRIBE_WEIGHTS" show "$WEIGHTS_COMMIT:config.yaml" > "$SCRATCH/pinned-config.yaml"
diff -u "$SCRATCH/pinned-config.yaml" "$TRIBE_WEIGHTS/config.yaml" > "$RESULT_DIR/config-diff.txt" || true
sha256sum "$TRIBE_WEIGHTS/best.ckpt" "$TRIBE_WEIGHTS/config.yaml" \
  "$W2V_WEIGHTS/model.safetensors" "$W2V_WEIGHTS/conformer_shaw.pt" > "$RESULT_DIR/weights.sha256"
W2V_REVISION=$(git -C "$W2V_WEIGHTS" rev-parse HEAD)
W2V_CACHE="$HF_HOME/hub/models--facebook--w2v-bert-2.0"
W2V_SNAPSHOT="$W2V_CACHE/snapshots/$W2V_REVISION"
mkdir -p "$W2V_CACHE/refs" "$W2V_SNAPSHOT"
printf '%s\n' "$W2V_REVISION" > "$W2V_CACHE/refs/main"
for model_file in config.json preprocessor_config.json model.safetensors conformer_shaw.pt; do
  ln -s "$W2V_WEIGHTS/$model_file" "$W2V_SNAPSHOT/$model_file"
done
printf '%s\n' "$W2V_MODEL_ID" > "$RESULT_DIR/w2v-model-id.txt"
printf '%s\n' "$W2V_REVISION" > "$RESULT_DIR/w2v-model-revision.txt"

SYNTH_WAV="$SCRATCH/synthetic-30s.wav"
"$VENV/bin/python" - "$SYNTH_WAV" <<'PY'
import math
import pathlib
import struct
import sys
import wave

path = pathlib.Path(sys.argv[1])
rate = 16_000
frames = rate * 30
with wave.open(str(path), "wb") as wav:
    wav.setnchannels(1)
    wav.setsampwidth(2)
    wav.setframerate(rate)
    for i in range(frames):
        t = i / rate
        value = 0.25 * math.sin(2 * math.pi * (220 + 2 * t) * t)
        value += 0.10 * math.sin(2 * math.pi * 440 * t)
        value = max(-0.95, min(0.95, value))
        wav.writeframes(struct.pack("<h", round(value * 32767)))
PY

export TRIBE_SMOKE_WAV="$SYNTH_WAV"
export TRIBE_SMOKE_RESULT="$RESULT_DIR/python-receipt.txt"
export TRIBE_SMOKE_CHECKPOINT="$TRIBE_WEIGHTS"
export TRIBE_SMOKE_W2V="$W2V_WEIGHTS"
"$VENV/bin/python" - <<'PY'
import json
import os
import pathlib
import time

import numpy as np
import pandas as pd
import torch

from tribev2.demo_utils import TribeModel, get_audio_and_text_events

wav = pathlib.Path(os.environ["TRIBE_SMOKE_WAV"])
out = pathlib.Path(os.environ["TRIBE_SMOKE_RESULT"])
checkpoint = pathlib.Path(os.environ["TRIBE_SMOKE_CHECKPOINT"])
w2v = pathlib.Path(os.environ["TRIBE_SMOKE_W2V"])

event_df = pd.DataFrame([{
    "type": "Audio",
    "filepath": str(wav),
    "start": 0,
    "timeline": "default",
    "subject": "default",
}])
events = get_audio_and_text_events(event_df, audio_only=True)
model = TribeModel.from_pretrained(
    checkpoint,
    cache_folder=pathlib.Path(os.environ["HF_HOME"]) / "feature-cache",
    device="cuda",
    config_update={"data.audio_feature.model_name": "facebook/w2v-bert-2.0"},
)
if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()
started = time.time()
preds, segments = model.predict(events=events, verbose=False)
elapsed = time.time() - started
finite = bool(np.isfinite(preds).all())
peak_allocated = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0

cache_files = sorted(str(p.relative_to(pathlib.Path(os.environ["HF_HOME"])))
                     for p in pathlib.Path(os.environ["HF_HOME"]).rglob("*") if p.is_file())
forbidden = [p for p in cache_files if any(
    token in p.lower() for token in ("llama", "vjepa", "jepa2")
)]

record = {
    "status": "ESTABLISHED" if finite and preds.ndim == 2 and preds.shape[1] == 20484 and not forbidden else "FAILED",
    "events_rows": int(len(events)),
    "events_types": sorted(str(x) for x in events.type.unique()),
    "preds_shape": list(preds.shape),
    "preds_dtype": str(preds.dtype),
    "preds_finite": finite,
    "segments": int(len(segments)),
    "elapsed_seconds": elapsed,
    "torch_cuda_peak_allocated_bytes": peak_allocated,
    "torch_cuda_peak_allocated_mib": peak_allocated / (1024 * 1024),
    "llama_vjepa_cache_files": forbidden,
    "hf_cache_file_count": len(cache_files),
    "audio_only": True,
    "w2v_model_id": "facebook/w2v-bert-2.0",
    "w2v_model_path_not_used": str(w2v),
    "get_events_dataframe_called": False,
}
out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
if record["status"] != "ESTABLISHED":
    raise SystemExit(2)
PY

{
  echo 'status=ESTABLISHED'
  echo "job_id=${SLURM_JOB_ID}"
  echo "node=${SLURMD_NODENAME:-unknown}"
  echo "partition=${SLURM_JOB_PARTITION}"
  echo "qos=${SLURM_JOB_QOS:-unknown}"
  echo "gres=${CUDA_VISIBLE_DEVICES:-not_reported}"
  echo 'prediction.I0-P4=preds shape approximately (30,20484), finite, peak GPU memory <8 GiB, no Llama-3.2 or V-JEPA2 load'
  echo "source_commit=$(git -C "$SRC" rev-parse HEAD)"
  echo "weights_revision=facebook/tribev2@$WEIGHTS_COMMIT"
  echo 'audio_weights_revision=facebook/w2v-bert-2.0@da985ba0987f70aaeb84a80f2851cfac8c697a7b'
  cat "$TRIBE_SMOKE_RESULT"
  echo "finished=$(date --iso-8601=seconds)"
} | tee "$RESULT_DIR/receipt.txt"

sha256sum "$RESULT_DIR"/* > "$RESULT_DIR/SHA256SUMS"
printf 'ESTABLISHED tribe_smoke=%s sha256=%s\n' \
  "$RESULT_DIR/receipt.txt" "$(sha256sum "$RESULT_DIR/receipt.txt" | cut -d' ' -f1)"
exit 0

# --- I0_CA_BUNDLE_FOLLOWS ---
