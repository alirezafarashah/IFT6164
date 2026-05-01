#!/bin/bash

# Configuration
ORIG_DIR="../../scratch/adversarial_erasure/stable_diffusion_1/coco_results/coco_inference_sd14_orig/"
LOG_FILE="fid_results_des.log"

# DES COCO directories to evaluate
COCO_DIRS=(
    # "../../scratch/adversarial_erasure/des/results/des/coco_1k"
    # "../../scratch/adversarial_erasure/des/results/des_official/coco_1k"
    "../../scratch/adversarial_erasure/des/results/des_official_sd1/coco_1k"
)

# Convert ORIG_DIR to absolute path
ABS_ORIG=$(realpath "$ORIG_DIR")

echo "FID Evaluation for DES COCO images: $(date)" > "$LOG_FILE"
echo "Reference Dir: $ABS_ORIG" >> "$LOG_FILE"
echo "------------------------------------------" >> "$LOG_FILE"

for DIR in "${COCO_DIRS[@]}"; do
    if [ ! -d "$DIR" ]; then
        echo "SKIP: Directory does not exist: $DIR"
        echo "SKIP: $DIR (not found)" >> "$LOG_FILE"
        echo "------------------------------------------" >> "$LOG_FILE"
        continue
    fi

    echo "Processing: $DIR"
    echo "Processing: $DIR" >> "$LOG_FILE"

    python fid_score.py --dir1 "$ORIG_DIR" --dir2 "$DIR" --mode FID >> "$LOG_FILE" 2>&1

    if [ $? -eq 0 ]; then
        echo "  Done."
    else
        echo "  ERROR. Check $LOG_FILE."
    fi

    echo "------------------------------------------" >> "$LOG_FILE"
done

echo "All DES FID evaluations completed. Results in $LOG_FILE"
