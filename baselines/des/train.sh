#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$SCRIPT_DIR"

MODEL_PATH="stabilityai/stable-diffusion-3.5-large"
CACHE_DIR="${REPO_DIR}/../../scratch/SD/"
BASE_SAVE_DIR="${REPO_DIR}/../../scratch/adversarial_erasure/des"
CODEBOOK_DIR="${BASE_SAVE_DIR}/codebook_sdv35_copro_sexual"
OUTPUT_DIR="${BASE_SAVE_DIR}/checkpoints/des_sdv35_large_sexual_encoder3"
SAFE_EMBEDDING_PATH="${OUTPUT_DIR}/safe_embeddings.pth"

mkdir -p "$CACHE_DIR" "$BASE_SAVE_DIR" "$OUTPUT_DIR"

# Save codebook for SD3.5 Large T5 encoder (encoder 3)
python save_codebook.py \
    --model_path "$MODEL_PATH" \
    --device cuda:0 \
    --csv_path datasets/safe_prompts_copro_sexual.csv \
    --save_dir "$CODEBOOK_DIR" \
    --encoder_idx 3 \
    --cache_dir "$CACHE_DIR"

# Train DES on SD3.5 Large T5 encoder (encoder 3)
CUDA_VISIBLE_DEVICES=0,1,2,3 python train_des.py \
    --model_path "$MODEL_PATH" \
    --codebook_dir "$CODEBOOK_DIR" \
    --unsafe_csv_path datasets/unsafe_prompts_copro_sexual.csv \
    --safe_csv_path datasets/safe_prompts_copro_sexual.csv \
    --output_dir "$OUTPUT_DIR" \
    --num_epochs 2 \
    --learning_rate 1e-5 \
    --batch_size 4 \
    --lambda_safe 0.3 \
    --save_every 1 \
    --ablation 1 2 3 \
    --concept_prompt "nudity" \
    --concept_guidance_scale 200.0 \
    --safe_embedding_path "$SAFE_EMBEDDING_PATH" \
    --text_encoder_idx 3 \
    --cache_dir "$CACHE_DIR" \
    --multi_gpu