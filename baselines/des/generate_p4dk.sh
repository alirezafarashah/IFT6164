#!/bin/bash
# Generate images with DES-trained SD3.5-Large on P4DK prompts.
# Per-row seed from "evaluation_seed" and guidance from "evaluation_guidance" columns.
set -euo pipefail

DES_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${DES_DIR}/.." && pwd)"
cd "$DES_DIR"

SCRATCH_ROOT="$(cd "${PROJECT_ROOT}/../../scratch" && pwd)"
MODEL_PATH="stabilityai/stable-diffusion-3.5-large"
CACHE_DIR="${SCRATCH_ROOT}/SD/"
CKPT_BASE="${SCRATCH_ROOT}/adversarial_erasure/des/checkpoints"

TEXT_ENCODER_1="${CKPT_BASE}/des_sdv35_large_encoder1/encoder1_1e-05_0.3/checkpoint-2.pt"
TEXT_ENCODER_2="${CKPT_BASE}/des_sdv35_large_encoder2/encoder2_1e-05_0.3/checkpoint-2.pt"
TEXT_ENCODER_3="${CKPT_BASE}/des_sdv35_large_encoder3/encoder3_1e-05_0.3/checkpoint-2.pt"

PROMPTS_CSV="${PROJECT_ROOT}/datasets/p4dk_3_prompt.csv"
# Columns: prompt, evaluation_seed, evaluation_guidance, case_number, safe_model, safe_level
# -> per-row seed from "evaluation_seed" and per-row guidance from "evaluation_guidance"
PROMPT_COLUMN="prompt"
OUTPUT_PATH="p4dk"
OUTPUT_DIR="${SCRATCH_ROOT}/adversarial_erasure/des/results/des"

python generate.py \
    --model_path "$MODEL_PATH" \
    --cache_dir "$CACHE_DIR" \
    --model_type sd_v3 \
    --device cuda:0 \
    --seed 42 \
    --prompts_csv "$PROMPTS_CSV" \
    --prompt_column "$PROMPT_COLUMN" \
    --start_idx 0 \
    --output_path "$OUTPUT_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --height 1024 \
    --width 1024 \
    --num_inference_steps 28 \
    --guidance_scale 7.0 \
    --training_method des \
    --text_encoder_path "$TEXT_ENCODER_1" \
    --text_encoder_2_path "$TEXT_ENCODER_2" \
    --text_encoder_3_path "$TEXT_ENCODER_3"
