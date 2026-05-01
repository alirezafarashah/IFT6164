#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_DIR"

CKPT_ROOT="/network/scratch/a/alireza.farashah/adversarial_erasure/baselinessd14/localscratch/damon2024/DM_baselines/ALL_baseline_ckpt/nudity"
CSV_PATH="${REPO_DIR}/datasets/coco_30k_10k.csv"
IMAGE_IDS_FILE="${REPO_DIR}/image_ids.txt"
OUTPUT_DIR="/network/scratch/a/alireza.farashah/adversarial_erasure/baselinessd14/results/coco"
CACHE_DIR="/network/scratch/a/alireza.farashah/SD/"

python baselines/generate_baselines_sd14.py \
    --baselines adv_unlearn \
    --ckpt_root      "$CKPT_ROOT" \
    --csv_path       "$CSV_PATH" \
    --image_ids_file "$IMAGE_IDS_FILE" \
    --output_dir     "$OUTPUT_DIR" \
    --cache_dir      "$CACHE_DIR" \
    --model_name CompVis/stable-diffusion-v1-4 \
    --num_inference_steps 50 \
    --guidance_scale 7.5 \
    --device cuda
