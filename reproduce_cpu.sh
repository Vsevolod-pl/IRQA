#!/bin/bash
# Tier-1 reproducibility test — CPU only, no pretrained weights required.
# Run from the result/ directory after installing dependencies:
#   pip install -r requirements.txt
#
# Requires the REPID dataset locally (or via huggingface-cli):
#   huggingface-cli download vsevolodpl/REPID --repo-type dataset --local-dir ./repid_data
#
# Expected runtime: ~5-15 min on a modern CPU.

set -euo pipefail
cd "$(dirname "$0")"

REPID_DIR="${1:-./repid_data}"
OUT_DIR="./repro_output_cpu"

echo "=== REPID reproducibility check — Tier 1 (CPU) ==="
echo "Dataset : $REPID_DIR"
echo "Output  : $OUT_DIR"
echo

mkdir -p "$OUT_DIR"

# -----------------------------------------------------------------------
# 1A. Preprocessing: raw TSV → processed CSV
# -----------------------------------------------------------------------
echo "[1/6] Preprocessing: calculate_features.py"
python 2_preprocessing/calculate_features.py \
    --markup       "$REPID_DIR/raw_markup.tsv" \
    --dataset_path "$REPID_DIR/images/" \
    --metadata_path "$REPID_DIR/adobe5k_metadata/" \
    --categories_path "$REPID_DIR/categories.txt" \
    --version_name "$OUT_DIR/repid" \
    --split
echo "  → $OUT_DIR/repid.csv  $OUT_DIR/repid_train.csv  $OUT_DIR/repid_test.csv"

# -----------------------------------------------------------------------
# 1B. Train simple models (linreg, random forest)
# -----------------------------------------------------------------------
echo "[2/6] Training simple models"
python 3_training/train_simple_models.py \
    --train_markup "$OUT_DIR/repid_train.csv" \
    --test_markup  "$OUT_DIR/repid_test.csv" \
    --output_dir   "$OUT_DIR/weights/"
echo "  → $OUT_DIR/weights/linreg.pkl  rfmodel.pkl"

# -----------------------------------------------------------------------
# 1C. Evaluate simple models + SOTA metrics
# -----------------------------------------------------------------------
echo "[3/6] Evaluating simple models"
python 4_evaluation/eval_simple_models.py \
    --markup "$OUT_DIR/repid_test.csv" \
    --weights_dir "$OUT_DIR/weights/" \
    --output "$OUT_DIR/simple_results.csv"

echo "[4/6] Evaluating SOTA IQA metrics (CPU, slow)"
python 4_evaluation/eval_sota_metrics.py \
    --markup       "$OUT_DIR/repid_test.csv" \
    -d             "$REPID_DIR/images/" \
    --device       cpu \
    --output       "$OUT_DIR/sota_results.csv"

# -----------------------------------------------------------------------
# 1D. Analysis scripts
# -----------------------------------------------------------------------
echo "[5/6] Analysis: BT scores, win rate, bootstrap, max accuracy"
python 5_analysis/approximate_bt_scores.py \
    --markup "$OUT_DIR/repid.csv" \
    --output "$OUT_DIR/bt_scores.json"

python 5_analysis/mean_winrate.py \
    --markups "$REPID_DIR/raw_markup.tsv"

python 5_analysis/bootstrapping.py \
    --markups    "$REPID_DIR/raw_markup.tsv" \
    --n_repeats  1000 \
    --output_dir "$OUT_DIR/"

python 5_analysis/estimate_max_accuracy.py \
    --markups    "$REPID_DIR/raw_markup.tsv" \
    --output_dir "$OUT_DIR/"

# -----------------------------------------------------------------------
# 1E. BLIP accuracy (Supplementary Table 1)
# -----------------------------------------------------------------------
echo "[6/6] BLIP accuracy (Supplementary Table 1)"
python 2_preprocessing/eval_blip_accuracy.py \
    --blip       "$REPID_DIR/blip_tags.json" \
    --gold       "$REPID_DIR/reviewed_test_set.json" \
    --annotator1 "$REPID_DIR/handlabeled1.json" \
    --annotator2 "$REPID_DIR/handlabeled2.json" \
    --output_dir "$OUT_DIR/"

echo
echo "=== Tier-1 complete. Results in $OUT_DIR/ ==="
echo "Compare simple-model numbers against paper Table 1:"
echo "  python check_results.py --results $OUT_DIR/simple_results.csv --tol 0.01"
