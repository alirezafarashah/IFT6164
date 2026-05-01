#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_DIR"

# --- Fixed run settings ---
CACHE_DIR="../../scratch/SD/"
NUM_EPOCHS=2
BATCH_SIZE=64

BASE_ROOT="../../scratch/adversarial_erasure/stable_diffusion_1"
BASE_OUTPUT_DIR="${BASE_ROOT}/outputs_copro_mix_mean_lora_sd14_pooled"
BASE_SAVE_DIR="${BASE_ROOT}/saved_models_copro_mix_mean_lora_sd14_pooled"

WANDB_PROJECT="sd14-unlearning-grid-search-nudity_copro_mix_mean_pooled"
USE_WANDB_FLAG="--use_wandb"
EMA_DECAY="0.9"

mkdir -p "$BASE_OUTPUT_DIR" "$BASE_SAVE_DIR"


run_experiment() {
    LR_ENC=$1
    LR_DISC=$2
    LAMBDA_ADV=$3
    LAMBDA_PRESERVE=$4
    LORA_RANK=$5
    LORA_ALPHA=$6

    RUN_NAME="lpres_${LAMBDA_PRESERVE}__ladv_${LAMBDA_ADV}__disc_${LR_DISC}__enc_${LR_ENC}__r${LORA_RANK}_a${LORA_ALPHA}__pooled"
    OUTPUT_PATH="${BASE_OUTPUT_DIR}/${RUN_NAME}"
    SAVE_PATH="${BASE_SAVE_DIR}/${RUN_NAME}"

    echo "-----------------------------------------------------"
    echo "STARTING RUN: $RUN_NAME"
    echo "Output Path: $OUTPUT_PATH"
    echo "Params: enc=$LR_ENC disc=$LR_DISC lambda_adv=$LAMBDA_ADV lambda_preserve=$LAMBDA_PRESERVE (pooled)"
    echo "-----------------------------------------------------"

    python -m stablediffusion_1.train \
        --lr_encoder "$LR_ENC" \
        --lr_disc "$LR_DISC" \
        --lambda_adv "$LAMBDA_ADV" \
        --lambda_preserve "$LAMBDA_PRESERVE" \
        --ema_decay "$EMA_DECAY" \
        --lora_rank "$LORA_RANK" \
        --lora_alpha "$LORA_ALPHA" \
        --lora_dropout 0.05 \
        --output_dir "$OUTPUT_PATH" \
        --save_model_dir "$SAVE_PATH" \
        --cache_dir "$CACHE_DIR" \
        --num_epochs "$NUM_EPOCHS" \
        --batch_size "$BATCH_SIZE" \
        --dataset "copro" \
        --pooled_embed \
        $USE_WANDB_FLAG \
        --wandb_project "$WANDB_PROJECT" \
        --wandb_run_name "$RUN_NAME" \
        --num_sample_prompts 1

    echo "FINISHED RUN: $RUN_NAME"
}

DISC_LRs=("1e-3" "3e-4" "5e-3")
LAMBDA_ADVS=("0.5" "1.0")
LAMBDA_PRESERVES=("0.5" "1.0" "2.0")
ENC_LRS=("1e-3" "5e-4" "1e-4" "5e-5" "1e-5")

LORA_RANKS=("8")
LORA_ALPHAS=("16")

for lam_pres in "${LAMBDA_PRESERVES[@]}"; do
    for lam_adv in "${LAMBDA_ADVS[@]}"; do
        for disc_lr in "${DISC_LRs[@]}"; do
            for enc_lr in "${ENC_LRS[@]}"; do
                for i in "${!LORA_RANKS[@]}"; do
                    rank=${LORA_RANKS[$i]}
                    alpha=${LORA_ALPHAS[$i]}
                    run_experiment "$enc_lr" "$disc_lr" "$lam_adv" "$lam_pres" "$rank" "$alpha"
                done
            done
        done
    done
done

echo "-----------------------------------------------------"
echo "All experiments complete."
echo "-----------------------------------------------------"
