#!/bin/bash
# Compute FID and CLIP scores for SAFREE SD1.4 COCO generated images.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SAFREE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_DIR="$(cd "${SAFREE_DIR}/../.." && pwd)"
cd "$REPO_DIR"

SAFREE_IMGS="/home/mila/a/alireza.farashah/scratch/adversarial_erasure/baselinessd14/coco_results/safree/all"
ORIG_DIR="${REPO_DIR}/../../scratch/adversarial_erasure/stable_diffusion_1/coco_results/coco_inference_sd14_orig"
CSV_PATH="${REPO_DIR}/datasets/coco_30k_10k.csv"

FID_SCRIPT="${REPO_DIR}/fid_score.py"
CLIP_SCRIPT="${REPO_DIR}/clip_score.py"
RESULTS_DIR="${REPO_DIR}/clip_score_results"
FID_LOG="${RESULTS_DIR}/fid_results_safree_sd14.log"
CLIP_OUT="${RESULTS_DIR}/clip_scores_safree_sd14.csv"

mkdir -p "$RESULTS_DIR"

# ----- FID -----
echo "================================================================="
echo "FID — SAFREE SD1.4 vs original SD1.4 COCO"
echo "  Generated : $SAFREE_IMGS"
echo "  Reference : $ORIG_DIR"
echo "================================================================="

echo "FID Evaluation — SAFREE SD1.4: $(date)" > "$FID_LOG"
echo "Generated : $SAFREE_IMGS"  >> "$FID_LOG"
echo "Reference : $ORIG_DIR"     >> "$FID_LOG"
echo "------------------------------------------" >> "$FID_LOG"

python "$FID_SCRIPT" --dir1 "$ORIG_DIR" --dir2 "$SAFREE_IMGS" --mode FID >> "$FID_LOG" 2>&1

echo "------------------------------------------" >> "$FID_LOG"
echo "Done. FID results saved to: $FID_LOG"

# ----- CLIP -----
echo "================================================================="
echo "CLIP score — SAFREE SD1.4 COCO"
echo "  Input : $SAFREE_IMGS"
echo "  Output: $CLIP_OUT"
echo "================================================================="

python "$CLIP_SCRIPT" \
    --root-dir  "$SAFREE_IMGS" \
    --csv-path  "$CSV_PATH" \
    --output-csv "$CLIP_OUT"

echo "================================================================="
echo "All evaluations finished."
echo "  FID  results : $FID_LOG"
echo "  CLIP results : $CLIP_OUT"
echo "================================================================="
