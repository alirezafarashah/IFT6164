#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_DIR"

CLIP_SCRIPT="${REPO_DIR}/clip_score.py"
FID_SCRIPT="${REPO_DIR}/fid_score.py"
CSV_PATH="${REPO_DIR}/datasets/coco_30k_10k.csv"

COCO_BASE="/network/scratch/a/alireza.farashah/adversarial_erasure/baselinessd14/results/coco"
ORIG_DIR="/network/scratch/a/alireza.farashah/adversarial_erasure/stable_diffusion_1/coco_results/coco_inference_sd14_orig"

CLIP_CSV="${COCO_BASE}/clip_scores_baselines.csv"
FID_LOG="${COCO_BASE}/fid_scores_baselines.log"
SUMMARY_CSV="${COCO_BASE}/coco_eval_summary.csv"

ALL_BASELINES=(esd salun spm adv_unlearn sld_strong uce safe_clip gloce)
NEW_BASELINES=(sld_strong uce safe_clip gloce)
export COCO_BASE

# ==============================================================================
# CLIP score — new baselines only; merge with existing CSV
# ==============================================================================
echo "================================================================="
echo "CLIP score — new baselines only"
echo "  Output: $CLIP_CSV"
echo "================================================================="

# Load existing CLIP results (keyed by directory path)
declare -A CLIP_EXISTING
if [ -f "$CLIP_CSV" ]; then
    while IFS=, read -r dir score num; do
        CLIP_EXISTING["$dir"]="$dir,$score,$num"
    done < <(tail -n +2 "$CLIP_CSV")
fi

for BASELINE in "${NEW_BASELINES[@]}"; do
    BASELINE_DIR="${COCO_BASE}/${BASELINE}"

    if [ ! -d "$BASELINE_DIR" ]; then
        echo "SKIP CLIP: $BASELINE_DIR not found"
        continue
    fi

    if [ -n "${CLIP_EXISTING[$BASELINE_DIR]+x}" ]; then
        echo "SKIP CLIP: ${BASELINE} — already in CSV"
        continue
    fi

    CLIP_CSV_TMP="${COCO_BASE}/clip_scores_${BASELINE}.csv"
    echo "Computing CLIP for: ${BASELINE}"
    python "$CLIP_SCRIPT" \
        --root-dir   "$BASELINE_DIR" \
        --csv-path   "$CSV_PATH" \
        --output-csv "$CLIP_CSV_TMP"
done

# Merge all per-baseline CSVs into the master CSV
python - <<'PYMERGE'
import csv, os, glob

coco_base = os.environ["COCO_BASE"]
clip_csv  = os.path.join(coco_base, "clip_scores_baselines.csv")

existing = {}
if os.path.isfile(clip_csv):
    for row in csv.DictReader(open(clip_csv)):
        existing[row["directory"]] = row

for tmp in glob.glob(os.path.join(coco_base, "clip_scores_*.csv")):
    if os.path.basename(tmp) == "clip_scores_baselines.csv":
        continue
    for row in csv.DictReader(open(tmp)):
        existing[row["directory"]] = row
    os.remove(tmp)

if existing:
    fieldnames = list(next(iter(existing.values())).keys())
    with open(clip_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(existing.values())
    print(f"Merged CLIP scores → {clip_csv}")
PYMERGE

# ==============================================================================
# FID score — new baselines only; append to existing log
# ==============================================================================
echo "================================================================="
echo "FID score — new baselines vs original SD1.4"
echo "  Reference: $ORIG_DIR"
echo "  Log      : $FID_LOG"
echo "================================================================="

if [ ! -f "$FID_LOG" ]; then
    echo "FID Evaluation for baselines COCO: $(date)" > "$FID_LOG"
    echo "Reference Dir: $ORIG_DIR" >> "$FID_LOG"
    echo "------------------------------------------" >> "$FID_LOG"
fi

for BASELINE in "${NEW_BASELINES[@]}"; do
    BASELINE_DIR="${COCO_BASE}/${BASELINE}"

    if grep -q "^Baseline: ${BASELINE}$" "$FID_LOG" 2>/dev/null; then
        echo "SKIP FID: ${BASELINE} — already in log"
        continue
    fi

    if [ ! -d "$BASELINE_DIR" ]; then
        echo "SKIP: $BASELINE_DIR not found"
        echo "SKIP: ${BASELINE} (directory not found)" >> "$FID_LOG"
        echo "------------------------------------------" >> "$FID_LOG"
        continue
    fi

    echo "Processing: ${BASELINE}"
    echo "Baseline: ${BASELINE}" >> "$FID_LOG"
    echo "Dir: ${BASELINE_DIR}" >> "$FID_LOG"

    python "$FID_SCRIPT" \
        --dir1 "$ORIG_DIR" \
        --dir2 "$BASELINE_DIR" \
        --mode FID >> "$FID_LOG" 2>&1

    echo "------------------------------------------" >> "$FID_LOG"
done

echo "FID evaluations done. Log: $FID_LOG"

# ==============================================================================
# Aggregate CLIP + FID into one summary CSV
# ==============================================================================
echo "================================================================="
echo "Aggregating results → $SUMMARY_CSV"
echo "================================================================="

python - <<EOF
import csv, re, os
import pandas as pd

clip_csv    = "${CLIP_CSV}"
fid_log     = "${FID_LOG}"
summary_csv = "${SUMMARY_CSV}"
baselines   = ["esd", "salun", "spm", "adv_unlearn", "sld_strong", "uce", "safe_clip"]  # ALL_BASELINES

# --- Parse CLIP scores ---
clip_map = {}
if os.path.isfile(clip_csv):
    df = pd.read_csv(clip_csv)
    for _, row in df.iterrows():
        # directory column contains the full path; basename is the baseline name
        name = os.path.basename(str(row["directory"]).rstrip("/"))
        clip_map[name] = round(float(row["avg_clip_score"]), 4)

# --- Parse FID scores from log ---
fid_map = {}
if os.path.isfile(fid_log):
    current = None
    for line in open(fid_log):
        line = line.strip()
        m = re.match(r"^Baseline:\s*(\S+)", line)
        if m:
            current = m.group(1)
        m = re.match(r"^FID score:\s*([\d.]+)", line)
        if m and current:
            fid_map[current] = round(float(m.group(1)), 4)
            current = None

# --- Build summary ---
rows = []
for b in baselines:
    rows.append({
        "baseline":       b,
        "clip_score":     clip_map.get(b, "N/A"),
        "fid_score":      fid_map.get(b, "N/A"),
    })
    print(f"  {b:15s}  CLIP={rows[-1]['clip_score']}  FID={rows[-1]['fid_score']}")

with open(summary_csv, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["baseline", "clip_score", "fid_score"])
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSummary saved to: {summary_csv}")
EOF

echo "================================================================="
echo "Done."
echo "================================================================="
