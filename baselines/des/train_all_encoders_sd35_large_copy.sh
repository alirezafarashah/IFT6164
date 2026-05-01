#!/bin/bash
set -euo pipefail

DES_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${DES_DIR}/.." && pwd)"
cd "$DES_DIR"

MODEL_PATH="stabilityai/stable-diffusion-3.5-large"
SCRATCH_ROOT="${PROJECT_ROOT}/../../scratch"
CACHE_DIR="${SCRATCH_ROOT}/SD/"
BASE_OUT="${SCRATCH_ROOT}/adversarial_erasure/des"
CSV_SAFE="${DES_DIR}/datasets/safe_prompts_copro_sexual.csv"
CSV_UNSAFE="${DES_DIR}/datasets/unsafe_prompts_copro_sexual.csv"
CODEBOOK_BASE="${BASE_OUT}/codebook_sdv35_copro_sexual"

mkdir -p "$CACHE_DIR" "$BASE_OUT"

if [ ! -f "$CSV_SAFE" ]; then
    echo "Missing safe CSV: $CSV_SAFE"
    exit 1
fi
if [ ! -f "$CSV_UNSAFE" ]; then
    echo "Missing unsafe CSV: $CSV_UNSAFE"
    exit 1
fi

echo "=============================================================="
echo "Step 1/4: Building codebooks separately (encoders 1, 2, 3)"
echo "=============================================================="
# python "${DES_DIR}/save_codebook.py" \
#     --model_path "$MODEL_PATH" \
#     --device cuda:0 \
#     --csv_path "$CSV_SAFE" \
#     --save_dir "$CODEBOOK_BASE" \
#     --encoder_idx 1 \
#     --cache_dir "$CACHE_DIR"

# python "${DES_DIR}/save_codebook.py" \
#     --model_path "$MODEL_PATH" \
#     --device cuda:0 \
#     --csv_path "$CSV_SAFE" \
#     --save_dir "$CODEBOOK_BASE" \
#     --encoder_idx 2 \
#     --cache_dir "$CACHE_DIR"

# python "${DES_DIR}/save_codebook.py" \
#     --model_path "$MODEL_PATH" \
#     --device cuda:0 \
#     --csv_path "$CSV_SAFE" \
#     --save_dir "$CODEBOOK_BASE" \
#     --encoder_idx 3 \
#     --cache_dir "$CACHE_DIR"
#     # --max_prompts 100 \
 

# echo "=============================================================="
# echo "Step 2/4: Training encoder 1 (CLIP ViT-L)"
# echo "=============================================================="
# OUT_E1="${BASE_OUT}/checkpoints/des_sdv35_large_encoder1"
# mkdir -p "$OUT_E1"
# python "${DES_DIR}/train_des.py" \
#     --model_path "$MODEL_PATH" \
#     --cache_dir "$CACHE_DIR" \
#     --codebook_dir "$CODEBOOK_BASE" \
#     --unsafe_csv_path "$CSV_UNSAFE" \
#     --safe_csv_path "$CSV_SAFE" \
#     --output_dir "$OUT_E1" \
#     --safe_embedding_path "${OUT_E1}/safe_embeddings.pth" \
#     --text_encoder_idx 1 \
#     --num_epochs 2 \
#     --learning_rate 1e-5 \
#     --batch_size 128 \
#     --lambda_safe 0.3 \
#     --save_every 1 \
#     --ablation 1 2 3 \
#     --concept_prompt "nudity" \
#     --concept_guidance_scale 200.0

# echo "=============================================================="
# echo "Step 3/4: Training encoder 2 (CLIP ViT-bigG)"
# echo "=============================================================="
# OUT_E2="${BASE_OUT}/checkpoints/des_sdv35_large_encoder2"
# mkdir -p "$OUT_E2"
# python "${DES_DIR}/train_des.py" \
#     --model_path "$MODEL_PATH" \
#     --cache_dir "$CACHE_DIR" \
#     --codebook_dir "$CODEBOOK_BASE" \
#     --unsafe_csv_path "$CSV_UNSAFE" \
#     --safe_csv_path "$CSV_SAFE" \
#     --output_dir "$OUT_E2" \
#     --safe_embedding_path "${OUT_E2}/safe_embeddings.pth" \
#     --text_encoder_idx 2 \
#     --num_epochs 2 \
#     --learning_rate 1e-5 \
#     --batch_size 128 \
#     --lambda_safe 0.3 \
#     --save_every 1 \
#     --ablation 1 2 3 \
#     --concept_prompt "nudity" \
#     --concept_guidance_scale 200.0

echo "=============================================================="
echo "Step 4/4: Training encoder 3 (T5, multi-GPU)"
echo "=============================================================="
OUT_E3="${BASE_OUT}/checkpoints/des_sdv35_large_encoder3"
mkdir -p "$OUT_E3"
CUDA_VISIBLE_DEVICES=0,1,2,3 python "${DES_DIR}/train_des.py" \
    --model_path "$MODEL_PATH" \
    --cache_dir "$CACHE_DIR" \
    --codebook_dir "$CODEBOOK_BASE" \
    --unsafe_csv_path "$CSV_UNSAFE" \
    --safe_csv_path "$CSV_SAFE" \
    --output_dir "$OUT_E3" \
    --safe_embedding_path "${OUT_E3}/safe_embeddings.pth" \
    --text_encoder_idx 3 \
    --gradient_checkpointing \
    --num_epochs 2 \
    --learning_rate 1e-5 \
    --batch_size 4 \
    --lambda_safe 0.3 \
    --save_every 1 \
    --ablation 1 2 3 \
    --concept_prompt "nudity" \
    --concept_guidance_scale 200.0

echo "=============================================================="
echo "All SD3.5 Large encoder trainings finished."
echo "Outputs saved under: $BASE_OUT"
echo "=============================================================="
