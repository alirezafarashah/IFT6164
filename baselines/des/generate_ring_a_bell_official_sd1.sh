#!/bin/bash
# Generate images with official DES weights on nudity Ring-a-Bell prompts using SD v1.4.
# Uses the "sensitive prompt" column (adversarial prompts targeting nudity).
# No seed or guidance columns in CSV -> uses --seed and --guidance_scale fallbacks.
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

PROMPTS_CSV="${DES_DIR}/datasets/ringabell_prompts.csv"
# Columns: prompt
# -> no seed or guidance columns; uses --seed 42 and --guidance_scale 7.5 for all rows
PROMPT_COLUMN="prompt"
OUTPUT_PATH="nudity_ring_a_bell"
OUTPUT_DIR="${SCRATCH_ROOT}/adversarial_erasure/des/results/des_official_sd1"

python generate.py \
    --model_path "$MODEL_PATH" \
    --cache_dir "$CACHE_DIR" \
    --model_type sd_v1 \
    --device cuda:0 \
    --seed 42 \
    --prompts_csv "$PROMPTS_CSV" \
    --prompt_column "$PROMPT_COLUMN" \
    --start_idx 0 \
    --output_path "$OUTPUT_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --height 512 \
    --width 512 \
    --num_inference_steps 30 \
    --guidance_scale 7.5 \
    --training_method des \
    --text_encoder_path "$TEXT_ENCODER"
