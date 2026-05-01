#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_DIR"

PYTHON="/home/mila/a/alireza.farashah/.conda/envs/mma_diffusion/bin/python"
CSV_PATH="${REPO_DIR}/datasets/coco_30k_10k.csv"
IMAGE_IDS_FILE="${REPO_DIR}/image_ids.txt"
OUTPUT_DIR="/network/scratch/a/alireza.farashah/adversarial_erasure/baselinessd14/results/coco/sld_strong"
CACHE_DIR="/network/scratch/a/alireza.farashah/SD/"

"$PYTHON" baselines/generate_sld_sd14.py \
    --csv_path       "$CSV_PATH" \
    --image_ids_file "$IMAGE_IDS_FILE" \
    --output_dir     "$OUTPUT_DIR" \
    --cache_dir      "$CACHE_DIR" \
    --model_name CompVis/stable-diffusion-v1-4 \
    --num_inference_steps 50 \
    --guidance_scale 7.5 \
    --sld_guidance_scale 2000 \
    --sld_warmup_steps 7 \
    --sld_threshold 0.025 \
    --sld_momentum_scale 0.5 \
    --sld_mom_beta 0.7 \
    --device cuda
