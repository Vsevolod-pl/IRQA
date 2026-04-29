#!/bin/bash
# Tier-2 reproducibility test — GPU required, uses pretrained weights from HuggingFace.
# Run from the result/ directory after installing dependencies:
#   pip install -r requirements.txt
#
# Requires the REPID dataset and pretrained weights:
#   huggingface-cli download vsevolodpl/REPID --repo-type dataset --local-dir ./repid_data
#   huggingface-cli download vsevolodpl/REPID --repo-type model  --local-dir ./mymodels/weights/
#
# Expected runtime: ~10-30 min on a single GPU.

set -euo pipefail
cd "$(dirname "$0")"

REPID_DIR="${1:-./repid_data}"
DEVICE="${2:-cuda:0}"
OUT_DIR="./repro_output_gpu"

echo "=== REPID reproducibility check — Tier 2 (GPU) ==="
echo "Dataset : $REPID_DIR"
echo "Device  : $DEVICE"
echo "Output  : $OUT_DIR"
echo

mkdir -p "$OUT_DIR"

# -----------------------------------------------------------------------
# Download weights from HuggingFace (skip if already present)
# -----------------------------------------------------------------------
if [ ! -d "./mymodels/weights" ] || [ -z "$(ls -A ./mymodels/weights 2>/dev/null)" ]; then
    echo "[0/3] Downloading pretrained weights from HuggingFace..."
    huggingface-cli download vsevolodpl/REPID --repo-type model --local-dir ./mymodels/weights/
else
    echo "[0/3] Weights already present in ./mymodels/weights/, skipping download"
fi

# -----------------------------------------------------------------------
# Update weights.json to point to downloaded weights
# -----------------------------------------------------------------------
python - <<'EOF'
import json, pathlib

weights_dir = pathlib.Path("./mymodels/weights")
config_path = pathlib.Path("./mymodels/weights.json")
with open(config_path) as f:
    cfg = json.load(f)

arch_to_pth = {}
for pth in weights_dir.glob("*.pth"):
    arch_to_pth[pth.stem] = str(pth)
for pth in weights_dir.glob("*.pkl"):
    arch_to_pth[pth.stem] = str(pth)

updated = 0
for name, entry in cfg.items():
    if name.startswith("_") or entry.get("path") is not None:
        continue
    arch = entry.get("arch", "")
    if arch in arch_to_pth:
        entry["path"] = arch_to_pth[arch]
        updated += 1

with open(config_path, "w") as f:
    json.dump(cfg, f, indent=2, ensure_ascii=False)
print(f"  Updated {updated} null paths in weights.json")
EOF

# -----------------------------------------------------------------------
# Run all models: neural + simple + SOTA IQA
# -----------------------------------------------------------------------
echo "[1/3] Running all models"
python 4_evaluation/run_all.py \
    --markup       "$REPID_DIR/repid_test.csv" \
    -d             "$REPID_DIR/images/" \
    --device       "$DEVICE" \
    -P \
    --output       "$OUT_DIR/results_table.csv" \
    --save_preds   "$OUT_DIR/predictions.csv"

# -----------------------------------------------------------------------
# Compare against paper Table 1
# -----------------------------------------------------------------------
echo "[2/3] Comparing against paper Table 1"
python check_results.py \
    --results  "$OUT_DIR/results_table.csv" \
    --expected expected_results.json \
    --tol      0.01

# -----------------------------------------------------------------------
# Rejection curve (Fig. 7)
# -----------------------------------------------------------------------
echo "[3/3] Plotting rejection curve (Fig. 7)"
python 5_analysis/rejection_curve.py \
    --preds  "$OUT_DIR/predictions.csv" \
    --output "$OUT_DIR/rejection_curve.pdf"

echo
echo "=== Tier-2 complete. ==="
echo "Results table : $OUT_DIR/results_table.csv"
echo "Rejection curve: $OUT_DIR/rejection_curve.pdf"
echo "All numbers vs paper: see check_results.py output above"
