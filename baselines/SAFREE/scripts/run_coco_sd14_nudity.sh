#!/bin/bash
# Generate COCO images using SAFREE with SD1.4 (nudity model = unmodified std baseline).
# Images are saved as {coco_id}.png, filtered to 1k IDs from image_ids.txt.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SAFREE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_DIR="$(cd "${SAFREE_DIR}/../.." && pwd)"

cd "$SAFREE_DIR"

MODEL_ID="CompVis/stable-diffusion-v1-4"
CONFIG_PATH="./configs/sd_config.json"
ERASE_ID="std"

CSV_PATH="${REPO_DIR}/datasets/coco_30k_10k.csv"
IMAGE_IDS_FILE="${REPO_DIR}/image_ids.txt"
SAVE_DIR="/home/mila/a/alireza.farashah/scratch/adversarial_erasure/baselinessd14/coco_results/safree"
NUDENET_PATH="./pretrained/nudenet_classifier_model.onnx"
CACHE_DIR="${REPO_DIR}/../../scratch/SD"

mkdir -p "$SAVE_DIR"

python generate_safree.py \
    --config "$CONFIG_PATH" \
    --data "$CSV_PATH" \
    --image_ids_file "$IMAGE_IDS_FILE" \
    --nudenet-path "$NUDENET_PATH" \
    --category nudity \
    --num-samples 1 \
    --erase-id "$ERASE_ID" \
    --model_id "$MODEL_ID" \
    --save-dir "$SAVE_DIR" \
    --cache_dir "$CACHE_DIR" \
    --num_inference_steps 30 \
    --weight_dtype float32 \
    --safree \
    -svf \
    -lra
