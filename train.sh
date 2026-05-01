#!/bin/bash


CACHE_DIR="../../scratch/SD/"
NUM_EPOCHS=2
BATCH_SIZE=16
LAMBDA_PRESERVE="1.0" # Fixed preservation weight as requested
BASE_OUTPUT_DIR="../../scratch/adversarial_erasure/outputs_per_token_copro_mix_mean_lora"
BASE_SAVE_DIR="../../scratch/adversarial_erasure/saved_models_per_token_copro_mix_mean_lora"
WANDB_PROJECT="sd35-unlearning-grid-search-nudity_copro_mix_mean"
USE_WANDB_FLAG="--use_wandb"
EMA_DECAY="0.9"

run_experiment() {
    # $1: lr_encoder1, $2: lr_encoder2, $3: lr_encoder3, $4: lr_disc, $5: lambda_adv
    LR_ENC1=$1
    LR_ENC2=$2
    LR_ENC3=$3
    LR_DISC=$4
    LAMBDA_ADV=$5
    LORA_RANK=$6
    LORA_ALPHA=$7
     
    # Create a unique name for this run based on all parameters
    RUN_NAME="adv_${LAMBDA_ADV}__enc1_${LR_ENC1}__enc2_${LR_ENC2}__enc3_${LR_ENC3}__disc_${LR_DISC}__rank_${LORA_RANK}__alpha_${LORA_ALPHA}"
    OUTPUT_PATH="${BASE_OUTPUT_DIR}/${RUN_NAME}"
    SAVE_PATH="${BASE_SAVE_DIR}/${RUN_NAME}"
               
    echo "-----------------------------------------------------"
    echo "STARTING RUN: $RUN_NAME"
    echo "Output Path: $OUTPUT_PATH"
    echo "Params: LR1=$LR_ENC1, LR2=$LR_ENC2, LR3=$LR_ENC3, LR_Disc=$LR_DISC, Adv_Weight=$LAMBDA_ADV"
    echo "-----------------------------------------------------"
    
    # Run the python script
    python main.py \
        --lr_encoder1 $LR_ENC1 \
        --lr_encoder2 $LR_ENC2 \
        --lr_encoder3 $LR_ENC3 \
        --lr_disc $LR_DISC \
        --lambda_adv $LAMBDA_ADV \
        --lambda_preserve $LAMBDA_PRESERVE \
        --ema_decay $EMA_DECAY \
        --lora_rank $LORA_RANK \
        --lora_alpha $LORA_ALPHA \
        --lora_dropout 0.05 \
        --output_dir "$OUTPUT_PATH" \
        --save_model_dir "$SAVE_PATH" \
        --cache_dir "$CACHE_DIR" \
        --num_epochs $NUM_EPOCHS \
        --batch_size $BATCH_SIZE \
        --dataset "copro" \
        $USE_WANDB_FLAG \
        --wandb_project $WANDB_PROJECT \
        --wandb_run_name $RUN_NAME \
        --num_sample_prompts 1 \
        --pooled_embed \
    
    echo "FINISHED RUN: $RUN_NAME"
}


DISC_LRs=("1e-3")
LAMBDA="1.0"

# Variable parameters
# Enc 1 & 2: 1e-4, 5e-4, 1e-3, 5e-3
ENC_LRS=("1e-3" "5e-4" "1e-4")
ENC3_LRS=("1e-3" "5e-4" "1e-4")

# LORA_RANKS=("8" "16")
# LORA_ALPHAS=("16" "32")
LORA_RANKS=("8")
LORA_ALPHAS=("16")

# for lr1 in "${ENC_LRS[@]}"; do
for disc_lr in "${DISC_LRs[@]}"; do
    for lr2 in "${ENC_LRS[@]}"; do
        for lr3 in "${ENC3_LRS[@]}"; do
            for i in "${!LORA_RANKS[@]}"; do
                rank=${LORA_RANKS[$i]}
                alpha=${LORA_ALPHAS[$i]}
                run_experiment "$lr2" "$lr2" "$lr3" "$disc_lr" "$LAMBDA" "$rank" "$alpha"
            done
        done
    done
done


echo "-----------------------------------------------------"
echo "All experiments complete."
echo "-----------------------------------------------------"