#!/bin/bash

# ==============================================================================
# CONFIGURATION
# ==============================================================================

CLIP_SCRIPT="clip_score.py"
CSV_PATH="./datasets/coco_30k_10k.csv"
DES_RESULTS_BASE="$HOME/scratch/adversarial_erasure/des/results/"

# ==============================================================================
# INITIAL CHECKS
# ==============================================================================

if [ ! -f "$CLIP_SCRIPT" ]; then
    echo "ERROR: Python script '$CLIP_SCRIPT' not found in the current directory."
    exit 1
fi

if [ ! -f "$CSV_PATH" ]; then
    echo "ERROR: CSV file '$CSV_PATH' not found."
    exit 1
fi

# ==============================================================================
# RUN CLIP SCORE FOR DES AND DES_OFFICIAL COCO 1K DIRECTORIES
# ==============================================================================

for VARIANT in des_official_sd1; do
    COCO_DIR="${DES_RESULTS_BASE}/${VARIANT}/coco_1k"
    OUTPUT_CSV="${DES_RESULTS_BASE}/${VARIANT}/coco_1k/clip_evaluation_results.csv"

    echo "================================================================="
    echo "Running CLIP score for variant: $VARIANT"
    echo "  Image dir: $COCO_DIR"
    echo "================================================================="

    if [ ! -d "$COCO_DIR" ]; then
        echo "  SKIP: Directory does not exist: $COCO_DIR"
        continue
    fi

    if [ -f "$OUTPUT_CSV" ]; then
        echo "  SKIP: Results already exist at $OUTPUT_CSV"
        continue
    fi

    python "$CLIP_SCRIPT" \
        --root-dir "$COCO_DIR" \
        --csv-path "$CSV_PATH" \
        --output-csv "$OUTPUT_CSV"

    if [ $? -eq 0 ]; then
        echo "  CLIP score completed. Results saved to: $OUTPUT_CSV"
    else
        echo "  ERROR during CLIP score calculation."
    fi
done

echo "================================================================="
echo "All DES CLIP score evaluations completed!"
echo "================================================================="
