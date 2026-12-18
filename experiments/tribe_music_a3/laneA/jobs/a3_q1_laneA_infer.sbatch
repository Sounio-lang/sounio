#!/usr/bin/env bash
# [Sato] A3 Q1 — Lane A, Item 3: TRIBE v2 audio-only GPU inference (18 runs + empty-cache repeat).
# Source branch: research/sato-a3-q1
# Pinned Sounio commit: fb6fc61b0095f94cdceffb0cf8f380db3c154f49
# Pinned tribev2 commit: af58661791a351a448a489042a28f6c37e1c14b7 (from Slurm 36736 smoke)
# Pinned weights: facebook/tribev2@f894e783020944dcd96e5568550afe2aa9743f9f,
#                 facebook/w2v-bert-2.0@da985ba0987f70aaeb84a80f2851cfac8c697a7b
#
# GPU lease prerequisite:
#   Read /home/devsounio/projects/sounio/GPU_LEASES.json and live `gpu-lease status` before
#   submitting. Submit only when gpu:l4 (r770-proxmox) or gpu:a5000 (r740-proxmox; pass
#   `--gres=gpu:a5000:1`) is in approved idle batch state with serving replicas == 0.
#
# Pre-stated predictions:
#   A3-P1: Raw prediction shape (about 615, 20484) [613..615 x 20484, 1 s spacing from 0], all finite.
#   A3-P2: Peak GPU memory allocated < 8 GiB.
#   A3-P3: No Llama or V-JEPA2 file anywhere in HF_HOME or XDG_CACHE_HOME.
#   A3-P4: Repeat true-run-01 with an empty feature cache has max absolute difference <= 1e-4.
#   A3-P5: Total wall time < 60 minutes.

#SBATCH --job-name=a3-q1-laneA-infer
#SBATCH --partition=gpu-orangefs
#SBATCH --qos=gpuorangefs
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:55:00
#SBATCH --output=/orangefs/training/claude/tribe-music/a3-q1/receipts/laneA/slurm-%x-%j.out
#SBATCH --error=/orangefs/training/claude/tribe-music/a3-q1/receipts/laneA/slurm-%x-%j.err

set -euo pipefail

BASE=/orangefs/training/claude/tribe-music
STIM_DIR="$BASE/restricted/a3-q1-stim"
OUT_PREDS="$BASE/a3-q1/preds"
RECEIPT_DIR="$BASE/a3-q1/receipts/laneA"
MODEL_ROOT="$BASE/models"
TRIBE_WEIGHTS="$MODEL_ROOT/tribev2"
W2V_WEIGHTS="$MODEL_ROOT/w2v-bert-2.0"
W2V_MODEL_ID=facebook/w2v-bert-2.0

SCRATCH="/tmp/a3-q1-laneA-infer-${SLURM_JOB_ID}"
REPO="$SCRATCH/sounio"
SRC="$SCRATCH/tribev2"
VENV="$SCRATCH/venv"
HF_HOME="$SCRATCH/hf-home"
PIP_CACHE_DIR="$SCRATCH/pip-cache"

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

mkdir -p "$RECEIPT_DIR" "$OUT_PREDS" "$SCRATCH/home" "$SCRATCH/xdg-cache" "$HF_HOME" "$PIP_CACHE_DIR"
export HOME="$SCRATCH/home"
export XDG_CACHE_HOME="$SCRATCH/xdg-cache"
export PIP_CACHE_DIR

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
  > "$RECEIPT_DIR/infer-git-clone-${SLURM_JOB_ID}.log" 2>&1
git -C "$SRC" checkout --detach "$TRIBE_EXPECTED_COMMIT" \
  >> "$RECEIPT_DIR/infer-git-clone-${SLURM_JOB_ID}.log" 2>&1
test "$(git -C "$SRC" rev-parse HEAD)" = "$TRIBE_EXPECTED_COMMIT"

# 3. Bootstrap isolated virtualenv with exact package pins from Slurm 36736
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
  > "$RECEIPT_DIR/infer-pip-bootstrap-${SLURM_JOB_ID}.log" 2>&1
"$VENV/bin/python" -m pip install \
  'torch==2.6.0' 'torchvision==0.21.0' 'numpy==2.2.6' 'exca==0.5.20' \
  'neuralset==0.0.2' 'neuraltrain==0.0.2' 'x_transformers==1.27.20' \
  pandas pydantic requests tqdm einops pyyaml huggingface_hub soundfile \
  julius Levenshtein moviepy transformers gtts langdetect spacy \
  > "$RECEIPT_DIR/infer-pip-install-${SLURM_JOB_ID}.log" 2>&1
"$VENV/bin/python" -m pip install --no-deps -e "$SRC" \
  >> "$RECEIPT_DIR/infer-pip-install-${SLURM_JOB_ID}.log" 2>&1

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

# 5. Run audio-only inference across all 18 stimulus runs + empty-cache repeat of true-run-01
"$VENV/bin/python" "$REPO/experiments/tribe_music_a3/laneA/tribe_infer.py" \
  --stim-dir "$STIM_DIR" \
  --out-dir "$OUT_PREDS" \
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
  echo "job_id=${SLURM_JOB_ID}"
  echo "job_name=${SLURM_JOB_NAME:-a3-q1-laneA-infer}"
  echo "node=${SLURMD_NODENAME:-unknown}"
  echo "partition=${SLURM_JOB_PARTITION:-unknown}"
  echo "qos=${SLURM_JOB_QOS:-unknown}"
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
} | tee "$RECEIPT_DIR/infer-job-${SLURM_JOB_ID}.txt"
