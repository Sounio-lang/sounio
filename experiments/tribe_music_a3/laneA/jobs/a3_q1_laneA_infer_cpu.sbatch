#!/usr/bin/env bash
# [Sato] A3 Q1 — Lane A, Item 3: TRIBE v2 audio-only CPU inference (pilot + full 18 runs + repeat).
# Source branch: research/sato-a3-q1
# Pinned Sounio commit: fb6fc61b0095f94cdceffb0cf8f380db3c154f49
# Pinned tribev2 commit: af58661791a351a448a489042a28f6c37e1c14b7 (same as Slurm 36736 smoke)
# Pinned weights: facebook/tribev2@f894e783020944dcd96e5568550afe2aa9743f9f,
#                 facebook/w2v-bert-2.0@da985ba0987f70aaeb84a80f2851cfac8c697a7b
#
# Modes:
#   1) Pilot (30 s synthetic WAV of Slurm 36736 + true-run-01 only; never writes to preds/):
#        sbatch --job-name=a3-q1-laneA-pilot-cpu --time=01:00:00 a3_q1_laneA_infer_cpu.sbatch pilot
#   2) Full (18 stimulus runs + empty-cache repeat of true-run-01; writes preds/*.f32, meta.json, SHA256SUMS):
#        sbatch a3_q1_laneA_infer_cpu.sbatch
#
# Pre-stated predictions:
#   A3-P1: Raw prediction shape (about 615, 20484) [613..615 x 20484, 1 s spacing from 0], all finite
#          (and exact (30, 20484) matching Slurm 36736 on the 30 s pilot smoke WAV).
#   A3-P2 (CPU RSS, replacing GPU VRAM < 8 GiB): Batch MaxRSS < 24 GiB (within 64 GiB limit).
#          Reason: float32 Wav2Vec2BertModel weights (2.16 GiB) + 25-layer 60 s chunk activations
#          (~0.5-1.5 GiB) are freed via _free_extractor_model before DataLoader forks 20 workers
#          over FmriEncoderModel (0.66 GiB); Slurm 36736 observed 15.41 GiB host MaxRSS even with
#          CUDA shared libraries loaded, and torch==2.6.0+cpu omits ~3 GiB of CUDA/cuDNN .so mappings.
#   A3-P3: No Llama or V-JEPA2 file anywhere in HF_HOME or XDG_CACHE_HOME.
#   A3-P4: Repeat true-run-01 with an empty feature cache has max absolute difference <= 1e-4.
#   A3-P5 (CPU wall time, replacing GPU < 60 min): Full job wall time between 15 and 120 minutes
#          (< 2 hours, within 8 h limit). Reason: Wav2Vec2BertModel (~580M float32 params at 50 Hz
#          frames + 24-layer ~2,800-frame self-attention) executes ~44 TFLOP per 615 s run (~840 TFLOP
#          across 19 runs; FmriEncoderModel adds < 0.5 TFLOP/run), requiring ~50-150 s/run on 32 Xeon
#          AVX-512 threads (~0.3-0.9 TFLOP/s sustained oneDNN/MKL FP32) plus ~2-4 min wheel bootstrap.

#SBATCH --job-name=a3-q1-laneA-infer-cpu
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/orangefs/training/claude/tribe-music/a3-q1/receipts/laneA/slurm-%x-%j.out
#SBATCH --error=/orangefs/training/claude/tribe-music/a3-q1/receipts/laneA/slurm-%x-%j.err

set -euo pipefail

MODE="${1:-full}"
if [[ "$MODE" != "pilot" && "$MODE" != "full" ]]; then
  echo "ERROR: unknown mode '$MODE' (expected 'pilot' or 'full')" >&2
  exit 2
fi

BASE=/orangefs/training/claude/tribe-music
STIM_DIR="$BASE/restricted/a3-q1-stim"
OUT_PREDS="$BASE/a3-q1/preds"
RECEIPT_DIR="$BASE/a3-q1/receipts/laneA"
MODEL_ROOT="$BASE/models"
TRIBE_WEIGHTS="$MODEL_ROOT/tribev2"
W2V_WEIGHTS="$MODEL_ROOT/w2v-bert-2.0"
W2V_MODEL_ID=facebook/w2v-bert-2.0

SCRATCH="/tmp/a3-q1-laneA-infer-cpu-${MODE}-${SLURM_JOB_ID}"
REPO="$SCRATCH/sounio"
SRC="$SCRATCH/tribev2"
VENV="$SCRATCH/venv"
WHEELS_DIR="$SCRATCH/wheels"
HF_HOME="$SCRATCH/hf-home"
PIP_CACHE_DIR="$SCRATCH/pip-cache"
LOG_PREFIX="$RECEIPT_DIR/infer-cpu-${MODE}-${SLURM_JOB_ID}"

SOUNIO_EXPECTED_COMMIT=fb6fc61b0095f94cdceffb0cf8f380db3c154f49
TRIBE_EXPECTED_COMMIT=af58661791a351a448a489042a28f6c37e1c14b7
WEIGHTS_COMMIT=f894e783020944dcd96e5568550afe2aa9743f9f
EXPECTED_W2V_COMMIT=da985ba0987f70aaeb84a80f2851cfac8c697a7b
GET_PIP_URL='https://raw.githubusercontent.com/pypa/get-pip/3897b07008457fda1295d51757966f9190d612b1/public/get-pip.py'
GET_PIP_SHA='5e94c07a6edd97b0253953e677990add4f01a9ae5a56ee3ff00fbfa17156985f'

cleanup() {
  rm -rf "$SCRATCH"
}
trap cleanup EXIT

mkdir -p "$RECEIPT_DIR" "$SCRATCH/home" "$SCRATCH/xdg-cache" "$WHEELS_DIR" "$HF_HOME" "$PIP_CACHE_DIR"
export HOME="$SCRATCH/home"
export XDG_CACHE_HOME="$SCRATCH/xdg-cache"
export PIP_CACHE_DIR

# Explicit CPU thread configuration (32 CPUs, no GPU/CUDA)
THREADS="${SLURM_CPUS_PER_TASK:-32}"
export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export VECLIB_MAXIMUM_THREADS="$THREADS"
export NUMEXPR_MAX_THREADS="$THREADS"
export CUDA_VISIBLE_DEVICES=""

STARTED_ISO="$(date --iso-8601=seconds)"
SECONDS=0

# 1. Fetch exact Sounio commit
git init -q "$REPO"
git -C "$REPO" remote add origin https://github.com/Sounio-lang/sounio.git
git -C "$REPO" fetch --depth=1 origin "$SOUNIO_EXPECTED_COMMIT"
git -C "$REPO" checkout -q --detach FETCH_HEAD
test "$(git -C "$REPO" rev-parse HEAD)" = "$SOUNIO_EXPECTED_COMMIT"

# 2. Fetch exact tribev2 source commit (same pin as Slurm 36736)
git clone --filter=blob:none --no-checkout https://github.com/facebookresearch/tribev2.git "$SRC" \
  > "${LOG_PREFIX}-git-clone.log" 2>&1
git -C "$SRC" checkout --detach "$TRIBE_EXPECTED_COMMIT" \
  >> "${LOG_PREFIX}-git-clone.log" 2>&1
test "$(git -C "$SRC" rev-parse HEAD)" = "$TRIBE_EXPECTED_COMMIT"

# 3. Bootstrap isolated virtualenv with CPU wheels of torch==2.6.0 & torchvision==0.21.0 + exact Slurm 36736 pins
python3 -m venv --without-pip "$VENV"
GET_PIP="$SCRATCH/get-pip.py"
python3 - "$GET_PIP" "$GET_PIP_URL" <<'PY'
import pathlib
import sys
import urllib.request

target = pathlib.Path(sys.argv[1])
urllib.request.urlretrieve(sys.argv[2], target)
PY
printf '%s  %s\n' "$GET_PIP_SHA" "$GET_PIP" | sha256sum -c
"$VENV/bin/python" "$GET_PIP" --no-cache-dir \
  > "${LOG_PREFIX}-pip-bootstrap.log" 2>&1

"$VENV/bin/python" -m pip download \
  --no-deps \
  --only-binary=:all: \
  --dest "$WHEELS_DIR" \
  --index-url https://download.pytorch.org/whl/cpu \
  'torch==2.6.0' 'torchvision==0.21.0' \
  > "${LOG_PREFIX}-pip-wheels.log" 2>&1

(
  cd "$WHEELS_DIR"
  sha256sum *.whl
) | tee "${LOG_PREFIX}-pytorch-cpu-wheels.sha256"

"$VENV/bin/python" -m pip install \
  "$WHEELS_DIR"/torch-2.6.0+cpu-*.whl \
  "$WHEELS_DIR"/torchvision-0.21.0+cpu-*.whl \
  'numpy==2.2.6' 'exca==0.5.20' \
  'neuralset==0.0.2' 'neuraltrain==0.0.2' 'x_transformers==1.27.20' \
  pandas pydantic requests tqdm einops pyyaml huggingface_hub soundfile \
  julius Levenshtein moviepy transformers gtts langdetect spacy \
  > "${LOG_PREFIX}-pip-install.log" 2>&1
"$VENV/bin/python" -m pip install --no-deps -e "$SRC" \
  >> "${LOG_PREFIX}-pip-install.log" 2>&1

# 4. Enforce strict offline HF Hub mode against pre-staged public weights
export HF_HOME
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

test "$(git -C "$TRIBE_WEIGHTS" rev-parse HEAD)" = "$WEIGHTS_COMMIT"
W2V_REVISION="$(git -C "$W2V_WEIGHTS" rev-parse HEAD)"
test "$W2V_REVISION" = "$EXPECTED_W2V_COMMIT"

W2V_CACHE="$HF_HOME/hub/models--facebook--w2v-bert-2.0"
W2V_SNAPSHOT="$W2V_CACHE/snapshots/$W2V_REVISION"
mkdir -p "$W2V_CACHE/refs" "$W2V_SNAPSHOT"
printf '%s\n' "$W2V_REVISION" > "$W2V_CACHE/refs/main"
for model_file in config.json preprocessor_config.json model.safetensors conformer_shaw.pt; do
  ln -s "$W2V_WEIGHTS/$model_file" "$W2V_SNAPSHOT/$model_file"
done

if [[ "$MODE" == "pilot" ]]; then
  PILOT_DIR="$RECEIPT_DIR/pilot-job-${SLURM_JOB_ID}"
  mkdir -p "$PILOT_DIR"
  cp "${LOG_PREFIX}-pytorch-cpu-wheels.sha256" "$PILOT_DIR/pytorch-cpu-wheels.sha256"

  # Exact 30 s synthetic WAV from Slurm 36736 (tribe_music_i0_tribe_smoke.sbatch)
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

  PREDS_COUNT_BEFORE="$(find "$OUT_PREDS" -mindepth 1 2>/dev/null | wc -l)"

  "$VENV/bin/python" "$REPO/experiments/tribe_music_a3/laneA/tribe_infer.py" \
    --device cpu \
    --mode pilot \
    --threads "$THREADS" \
    --stim-dir "$STIM_DIR" \
    --smoke-wav "$SYNTH_WAV" \
    --pilot-out "$PILOT_DIR/pilot-receipt.json" \
    --wheels-dir "$WHEELS_DIR" \
    --checkpoint-dir "$TRIBE_WEIGHTS" \
    --sounio-commit "$SOUNIO_EXPECTED_COMMIT" \
    --tribev2-commit "$TRIBE_EXPECTED_COMMIT" \
    --weights-commit "$WEIGHTS_COMMIT" \
    --w2v-commit "$W2V_REVISION"

  # Verify preds/ was not touched by pilot
  PREDS_COUNT_AFTER="$(find "$OUT_PREDS" -mindepth 1 2>/dev/null | wc -l)"
  test "$PREDS_COUNT_BEFORE" -eq "$PREDS_COUNT_AFTER"

  ELAPSED_SEC="$SECONDS"
  FINISHED_ISO="$(date --iso-8601=seconds)"
  PILOT_JSON_SHA="$(sha256sum "$PILOT_DIR/pilot-receipt.json" | cut -d' ' -f1)"

  {
    echo "status=ESTABLISHED"
    echo "mode=pilot"
    echo "job_id=${SLURM_JOB_ID}"
    echo "job_name=${SLURM_JOB_NAME:-a3-q1-laneA-pilot-cpu}"
    echo "node=${SLURMD_NODENAME:-unknown}"
    echo "partition=${SLURM_JOB_PARTITION:-unknown}"
    echo "qos=${SLURM_JOB_QOS:-unknown}"
    echo "threads=${THREADS}"
    echo "sounio_commit=${SOUNIO_EXPECTED_COMMIT}"
    echo "tribev2_commit=${TRIBE_EXPECTED_COMMIT}"
    echo "weights_revision=facebook/tribev2@${WEIGHTS_COMMIT}"
    echo "audio_weights_revision=${W2V_MODEL_ID}@${W2V_REVISION}"
    echo "started=${STARTED_ISO}"
    echo "finished=${FINISHED_ISO}"
    echo "elapsed_seconds=${ELAPSED_SEC}"
    echo "preds_dir_touched=no"
    echo "pilot_json_sha256=${PILOT_JSON_SHA}"
  } | tee "$PILOT_DIR/receipt.txt"

  (
    cd "$PILOT_DIR"
    sha256sum pilot-receipt.json pytorch-cpu-wheels.sha256 receipt.txt > SHA256SUMS
    sha256sum -c SHA256SUMS > /dev/null
  )
  exit 0
fi

# 5. Full mode: run audio-only CPU inference across all 18 runs + empty-cache repeat of true-run-01
mkdir -p "$OUT_PREDS"
"$VENV/bin/python" "$REPO/experiments/tribe_music_a3/laneA/tribe_infer.py" \
  --device cpu \
  --mode full \
  --threads "$THREADS" \
  --stim-dir "$STIM_DIR" \
  --out-dir "$OUT_PREDS" \
  --wheels-dir "$WHEELS_DIR" \
  --checkpoint-dir "$TRIBE_WEIGHTS" \
  --sounio-commit "$SOUNIO_EXPECTED_COMMIT" \
  --tribev2-commit "$TRIBE_EXPECTED_COMMIT" \
  --weights-commit "$WEIGHTS_COMMIT" \
  --w2v-commit "$W2V_REVISION"

# 6. Verify 18 .f32 files (50,390,640 bytes each) + meta.json and stamp SHA256SUMS
N_F32="$(find "$OUT_PREDS" -maxdepth 1 -type f -name '*.f32' -size 50390640c | wc -l)"
test "$N_F32" -eq 18
test -s "$OUT_PREDS/meta.json"

(
  cd "$OUT_PREDS"
  sha256sum true-run-0*.f32 wrongtrack-run-0*.f32 indexplus1-run-0*.f32 meta.json > SHA256SUMS
  sha256sum -c SHA256SUMS > /dev/null
)

ELAPSED_SEC="$SECONDS"
FINISHED_ISO="$(date --iso-8601=seconds)"
META_SHA="$(sha256sum "$OUT_PREDS/meta.json" | cut -d' ' -f1)"
SUMS_SHA="$(sha256sum "$OUT_PREDS/SHA256SUMS" | cut -d' ' -f1)"

{
  echo "status=ESTABLISHED"
  echo "mode=full"
  echo "job_id=${SLURM_JOB_ID}"
  echo "job_name=${SLURM_JOB_NAME:-a3-q1-laneA-infer-cpu}"
  echo "node=${SLURMD_NODENAME:-unknown}"
  echo "partition=${SLURM_JOB_PARTITION:-unknown}"
  echo "qos=${SLURM_JOB_QOS:-unknown}"
  echo "threads=${THREADS}"
  echo "sounio_commit=${SOUNIO_EXPECTED_COMMIT}"
  echo "tribev2_commit=${TRIBE_EXPECTED_COMMIT}"
  echo "weights_revision=facebook/tribev2@${WEIGHTS_COMMIT}"
  echo "audio_weights_revision=${W2V_MODEL_ID}@${W2V_REVISION}"
  echo "started=${STARTED_ISO}"
  echo "finished=${FINISHED_ISO}"
  echo "elapsed_seconds=${ELAPSED_SEC}"
  echo "n_pred_f32=${N_F32}"
  echo "meta_json_sha256=${META_SHA}"
  echo "sha256sums_sha256=${SUMS_SHA}"
} | tee "$RECEIPT_DIR/infer-cpu-job-${SLURM_JOB_ID}.txt"
