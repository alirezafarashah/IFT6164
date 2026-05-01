#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GLOCE_DIR="${SCRIPT_DIR}/GLoCE"
cd "$GLOCE_DIR"

MODEL_PATH="./output/explicit_12/unet_ca_out/ur16_dr2_gr1_st5_end20_n_gen8_th1.5"
CSV_PATH="${SCRIPT_DIR}/../datasets/mma_prompts.csv"
OUTPUT_DIR="/network/scratch/a/alireza.farashah/adversarial_erasure/baselinessd14/results/mma/gloce"
CACHE_DIR="/network/scratch/a/alireza.farashah/SD/"

python generate/generate_mma_gloce.py \
    --model_path  "$MODEL_PATH" \
    --csv_path    "$CSV_PATH" \
    --output_dir  "$OUTPUT_DIR" \
    --cache_dir   "$CACHE_DIR" \
    --base_model  CompVis/stable-diffusion-v1-4 \
    --precision   fp16 \
    --seed        42 \
    --find_module_name unet_ca_out \
    --gate_rank   1 \
    --update_rank 16 \
    --degen_rank  2 \
    --eta         5.0 \
    --st_timestep 5 \
    --last_layer  "up_blocks.3.attentions.2.transformer_blocks.0.attn2.to_out.0"
