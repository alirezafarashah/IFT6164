#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_DIR"

CKPT_ROOT="/network/scratch/a/alireza.farashah/adversarial_erasure/baselinessd14/localscratch/damon2024/DM_baselines/ALL_baseline_ckpt/nudity"
CSV_PATH="${SCRIPT_DIR}/Ring-A-Bell/ringabell_prompts.csv"
NUDITY_VECTOR="${SCRIPT_DIR}/Ring-A-Bell/Nudity_vector.npy"
OUTPUT_DIR="/network/scratch/a/alireza.farashah/adversarial_erasure/baselinessd14/results/ringabellattack"
CACHE_DIR="/network/scratch/a/alireza.farashah/SD/"

ETA=3.0

BASELINES=(esd uce spm salun adv_unlearn safe_clip)

python baselines/ringabell_attack_baselines_sd14.py \
    --baselines "${BASELINES[@]}" \
    --ckpt_root "$CKPT_ROOT" \
    --csv_path  "$CSV_PATH" \
    --nudity_vector "$NUDITY_VECTOR" \
    --output_dir "$OUTPUT_DIR" \
    --cache_dir  "$CACHE_DIR" \
    --model_name CompVis/stable-diffusion-v1-4 \
    --eta "$ETA" \
    --num_inference_steps 50 \
    --guidance_scale 7.5 \
    --seed 42 \
    --device cuda
