#!/bin/bash
# Generate images with official DES weights on 1000 COCO prompts using SD v1.4.
# Rows are selected by matching coco_id against image_ids.txt (1000 IDs).
# Per-row seed is read from the "evaluation_seed" column in the CSV.
# No per-row guidance column -> uses --guidance_scale fallback (7.5).
set -euo pipefail

DES_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${DES_DIR}/.." && pwd)"
cd "$DES_DIR"

SCRATCH_ROOT="$(cd "${PROJECT_ROOT}/../../scratch" && pwd)"
MODEL_PATH="CompVis/stable-diffusion-v1-4"
CACHE_DIR="${SCRATCH_ROOT}/SD/"
CKPT_BASE="${SCRATCH_ROOT}/adversarial_erasure/des/checkpoints"

# SD v1 has a single CLIP text encoder; the checkpoint dir uses {lr}_{lambda_safe} naming
TEXT_ENCODER="${CKPT_BASE}/des_sdv35_large_encoder1/encoder1_1e-05_0.3/des.pt"

PROMPTS_CSV="${PROJECT_ROOT}/datasets/coco_30k_10k.csv"
# Columns: case_number, source, prompt, evaluation_seed, coco_id
# -> per-row seed from "evaluation_seed"; no guidance column (fallback 7.5)
PROMPT_COLUMN="prompt"
IMAGE_IDS_FILE="${DES_DIR}/image_ids.txt"
OUTPUT_PATH="coco_1k"
OUTPUT_DIR="${SCRATCH_ROOT}/adversarial_erasure/des/results/des_official_sd1"

python generate.py \
    --model_path "$MODEL_PATH" \
    --cache_dir "$CACHE_DIR" \
    --model_type sd_v1 \
    --device cuda:0 \
    --seed 42 \
    --prompts_csv "$PROMPTS_CSV" \
    --prompt_column "$PROMPT_COLUMN" \
    --image_ids_file "$IMAGE_IDS_FILE" \
    --image_id_column "coco_id" \
    --start_idx 0 \
    --output_path "$OUTPUT_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --height 512 \
    --width 512 \
    --num_inference_steps 30 \
    --guidance_scale 7.5 \
    --training_method des \
    --text_encoder_path "$TEXT_ENCODER"
