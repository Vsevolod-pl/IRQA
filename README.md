# REPID: Rendering Evaluation of Photographic Image Dataset — Code Repository

[![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face-Dataset-%23FFD21E?logo=huggingface)](https://huggingface.co/datasets/vsevolodpl/REPID)
[![arXiv](https://img.shields.io/badge/arXiv-2512.05209-b31b1b.svg)](https://arxiv.org/abs/2512.05209)

## Overview

This repository contains the full pipeline for the **REPID** benchmark (Image Rendering Quality
Assessment / IRQA) — from generating crowdsourcing annotation tasks, through model training,
to evaluation and analysis.

The dataset consists of pairwise human preference annotations on the MIT-Adobe FiveK dataset:
each of ~5 000 scenes was rendered in **6 styles** (Expert A–E + Adobe auto "original")
and human annotators indicated which of each pair they preferred.

---

## Quick start: evaluate models on the sample dataset

```bash
pip install -r requirements.txt

# (Optional) re-generate the processed CSV from raw markup:
python 2_preprocessing/calculate_features.py \
  --markup       sample_dataset/raw_markup.tsv \
  --dataset_path sample_dataset/images/ \
  --version_name sample

# Run all models and print the results table:
python 4_evaluation/run_all.py \
  --markup       sample.csv \
  --dataset_path sample_dataset/images/ \
  --device       cpu        # or cuda:0
```

---

## Repository structure

```
.
├── utils.py                          # Shared utilities (metrics, BT scores, vote loading)
├── mydatasets.py                     # PyTorch dataset classes
├── mymodels/                         # Neural model architectures + trained weights
│   └── weights/                      # .pth / .pkl weight files (download from HuggingFace)
│
├── 1_data_preparation/               # Stage 1 — raw data setup
│   ├── create_annotation_tasks.py    # Generate pairwise TSV task files
│   ├── select_best_sliders.py        # Pick best-rated slider value per image
│   ├── downscale_images.py           # Resize images for storage/display
│   └── create_public_subset.py       # Extract a balanced N-scene public subset
│
├── 2_preprocessing/                  # Stage 2 — feature extraction
│   ├── calculate_features.py         # Raw TSV markup → processed CSV with image features
│   └── blip_tagging.py               # VQA scene content tagging using BLIP
│
├── 3_training/                       # Stage 3 — model training
│   ├── train_nn.py                   # Train Siamese/Stacked neural models
│   ├── train_simple_models.py        # Train LinReg / RandomForest on image+XMP features
│   ├── train_clip_linreg.py          # Train CLIP ViT-B/32 + LinearRegression
│   ├── find_best_epoch.py            # Find the best checkpoint by validation metric
│   ├── NN_helper_functions.py        # Tester class (evaluation loop)
│   └── NN_train_funcs.py             # train_loop, train_step, save_checkpoint
│
├── 4_evaluation/                     # Stage 4 — benchmarking
│   ├── run_all.py                    # Run all models; print results table
│   ├── eval_nn_models.py             # Neural model evaluation
│   ├── eval_simple_models.py         # LinReg / RandomForest evaluation
│   └── eval_sota_metrics.py          # SOTA IQA metrics (PIQE, BRISQUE, LIQE, LARIQA, …)
│
├── 5_analysis/                       # Stage 5 — dataset and annotation analysis
│   ├── mean_winrate.py               # Mean win rate per rendering style
│   ├── vote_distribution.py          # Vote and MOS distribution plots
│   ├── bootstrapping.py              # Inter-annotator agreement via bootstrapping
│   ├── estimate_max_accuracy.py      # Human-level accuracy ceiling estimate
│   ├── approximate_bt_scores.py      # Bradley-Terry absolute quality scores
│   ├── rejection_curve.py            # Accuracy vs. PMOS certainty rejection curve (Fig. 7)
│   ├── em_vote_estim.py              # EM algorithm for annotator reliability estimation
│   ├── feature_correlations.py       # Feature correlation heatmap + per-feature accuracy
│   ├── plot_rank_histograms.py       # 2D rank histograms for slider experiments
│   └── slider_study/
│       ├── sliders_frequency.py      # How often each Lightroom slider is changed
│       ├── feature_importance.py     # Per-category radar charts of slider importance
│       ├── edits_vs_winrate.py       # Correlation: number of edits vs win rate
│       └── distribution_by_tags.py   # Per-category slider distribution vs. global baseline
│
└── 6_benchmark/                      # Stage 6 — cross-dataset benchmark
    ├── predict_scores.py             # Run IQA metrics on standard distortion datasets
    ├── render_table.py               # Aggregate per-dataset JSONs → correlation table
    └── utils.py                      # Shared helpers (CSV/folder loading, correlations)
```

---

## Stage 1 — Data preparation

### `create_annotation_tasks.py`

Generates a Toloka-compatible TSV with all C(n_styles, 2) pairwise comparisons per scene,
plus attention-check rows (identical image pairs marked `GOLDEN:result=BOTH`).

```
--images_dir   DIR    Folder with one subfolder per rendering style
--base_url     URL    Public URL prefix for the storage bucket
--output       FILE   Output TSV path
--original_url URL    (optional) separate URL prefix for the "original" style
```

```bash
python 1_data_preparation/create_annotation_tasks.py \
  --images_dir /path/to/batch/ \
  --base_url   https://your-storage.com/batch \
  --output     tasks/batch_1_tasks.tsv
```

---

### `select_best_sliders.py`

After collecting annotations for single-parameter slider experiments (contrast, exposure, etc.),
finds the best-rated parameter value per image and copies those images to an output folder.

```
--markup     FILE   Toloka result TSV from a slider experiment
--images_dir DIR    Folder with one subfolder per slider value
--output_dir DIR    Where to copy the best-rated images
--max_size   INT    (optional) copy only the top-N images
```

```bash
python 1_data_preparation/select_best_sliders.py \
  --markup     results/contrast_exp_results.tsv \
  --images_dir experiments/contrast_9/ \
  --output_dir best_contrast_images/
```

---

### `downscale_images.py`

Resizes all images in a folder by a given factor using OpenCV. Useful for
preparing smaller copies for web storage or display.

```
--input_dir    DIR    Source folder with images
--output_dir   DIR    Destination folder
--factor       INT    Downscale factor (default: 10)
--ext          STR    Image extension to process (default: jpeg)
```

```bash
python 1_data_preparation/downscale_images.py \
  --input_dir  dataset/images/tiff16_a/ \
  --output_dir dataset/images_small/tiff16_a/ \
  --factor     4
```

---

### `create_public_subset.py`

Extracts a balanced N-scene subset from the full dataset: selects scenes with
enough annotations, copies images and raw TSV rows with relative paths.

```
--markups      FILE…  Toloka result TSV files (glob-friendly)
--images_dir   DIR    Root image directory (style subfolders expected)
--metadata_dir DIR    (optional) Adobe5k XMP metadata directory
--output_dir   DIR    Output directory for the subset
--n_scenes     INT    Number of scenes to include (default: 100)
--min_votes    INT    Minimum annotation count per scene (default: 375)
--seed         INT    Random seed for reproducibility (default: 42)
```

```bash
python 1_data_preparation/create_public_subset.py \
  --markups      data/Result_batch_*.tsv \
  --images_dir   /full/dataset/images/ \
  --metadata_dir /full/dataset/adobe5k_metadata/ \
  --output_dir   sample_dataset/ \
  --n_scenes     100 \
  --min_votes    375
```

---

## Stage 2 — Preprocessing

### `calculate_features.py`

Converts raw Toloka annotation TSV into a model-ready CSV. Computes per-image
visual features (hue, saturation, lightness, chroma, std) and extracts numeric
Lightroom XMP parameters from JSON sidecar files. Optionally adds BLIP content
categories from a text file.

```
--markup          FILE   Toloka result TSV
--dataset_path    DIR    Root image directory
--version_name    STR    Output file prefix (produces {name}.csv)
--metadata_path   DIR    (optional) XMP JSON sidecar directory
--categories_path FILE   (optional) categories.txt from BLIP tagging
--split                  Also save train/test splits
--verbose         INT    Verbosity level (default: 0)
```

```bash
python 2_preprocessing/calculate_features.py \
  --markup       sample_dataset/raw_markup.tsv \
  --dataset_path sample_dataset/images/ \
  --version_name sample \
  --split
```

Outputs `sample.csv` (and `train_sample.csv` / `test_sample.csv` with `--split`).

---

### `eval_blip_accuracy.py`

Evaluates BLIP VQA tagging accuracy against a manually reviewed gold-standard
test set (Supplementary Table 1). Reports per-category Accuracy, Precision,
Recall, and F1. If two independent human annotators are supplied, also prints
inter-annotator agreement as a human-level performance ceiling.
Saves `blip_accuracy.csv` and `blip_accuracy_table.pdf`.

```
--blip        FILE   BLIP tags JSON (output of blip_tagging.py)
--gold        FILE   Manually reviewed ground-truth JSON (test set)
--annotator1  FILE   (optional) First human annotator JSON
--annotator2  FILE   (optional) Second human annotator JSON
--output_dir  DIR    Output directory (default: .)
--dpi         INT    Figure DPI (default: 150)
```

```bash
python 2_preprocessing/eval_blip_accuracy.py \
  --blip       blip_tags.json \
  --gold       reviewed_test_set.json \
  --annotator1 handlabeled1.json \
  --annotator2 handlabeled2.json \
  --output_dir figures/
```

---

### `blip_tagging.py`

Runs a BLIP VQA model to assign binary content categories (People, Landscape,
Night, Animals, Architecture, …) to each scene. Run on any one rendering style —
content is the same across all renderings of the same scene.

```
--images_dir   DIR    Folder of images to tag
--output       FILE   Output JSON: {filename: {category: "yes"/"no"}}
--device       STR    torch device (default: cpu)
--ext          STR    Image extension (default: jpeg)
```

```bash
python 2_preprocessing/blip_tagging.py \
  --images_dir sample_dataset/images/original/ \
  --output     scene_tags.json \
  --device     cuda:0
```

---

## Stage 3 — Training

### `train_nn.py`

Trains Siamese and Stacked neural network variants on pairwise preference data.
Supports Optuna hyperparameter search and optional MLflow logging.

```
--train_markup   FILE   Processed train CSV
--test_markup    FILE   Processed test CSV
--dataset_path   DIR    Root image directory
--model          STR    Model name (default: trains all; see table below)
--num_epochs     INT    Training epochs (default: 50)
--batch_size     INT    Batch size (default: 32)
--lr             FLOAT  Learning rate (default: 1e-4)
--weights_dir    DIR    Directory to save checkpoints (default: weights/)
--device         STR    torch device (default: cpu)
--optuna_trials  INT    (optional) number of Optuna trials
--mlflow_uri     URI    (optional) MLflow tracking server URI
-P                      Preload all images to RAM before training
```

```bash
python 3_training/train_nn.py \
  --train_markup train_sample.csv \
  --test_markup  test_sample.csv \
  --dataset_path sample_dataset/images/ \
  --num_epochs   50 \
  --device       cuda:0 \
  --weights_dir  weights/

# with Optuna hyperparameter search:
python 3_training/train_nn.py ... --optuna_trials 20

# with MLflow tracking:
python 3_training/train_nn.py ... --mlflow_uri http://localhost:5000
```

Available model names:

| `--model` name | Architecture |
|---|---|
| `siamese_resnet50` | Siamese ResNet-50 |
| `siamese_resnet152` | Siamese ResNet-152 |
| `old_siamese_mobile_net` | Siamese MobileNetV2 |
| `siamese_mobilenet_v3_large` | Siamese MobileNetV3-L |
| `stacked_resnet50` | Stacked ResNet-50 |
| `stacked_resnet152` | Stacked ResNet-152 |
| `old_stacked_mobile_net` | Stacked MobileNetV2 |
| `stacked_mobilenet_v3_large` | Stacked MobileNetV3-L |
| `features_siamese_resnet152` | Features + Siamese ResNet-152 |
| `features_stacked_mobilenet_v3_large` | Features + Stacked MobileNetV3-L |

---

### `train_simple_models.py`

Trains `LinearRegression` and `RandomForestRegressor` on hand-crafted image
statistics and Lightroom XMP features. Saves `.pkl` model files and a
`simple_model_features.json` list (required by `eval_simple_models.py`).

```
--train_markup   FILE   Processed train CSV
--test_markup    FILE   Processed test CSV
--output_dir     DIR    Where to save .pkl files (default: mymodels/weights/)
--n_trees        INT    Trees in RandomForest (default: 20)
--keep_original         Include pairs with "original" style (excluded by default)
```

```bash
python 3_training/train_simple_models.py \
  --train_markup train_sample.csv \
  --test_markup  test_sample.csv \
  --output_dir   mymodels/weights/
```

---

### `train_clip_linreg.py`

Extracts CLIP ViT-B/32 embeddings on-the-fly for all images in the train/test
splits, then trains a `LinearRegression` on the difference of left/right embeddings.
Saves a `.pkl` file for use by `eval_nn_models.py`.

```
--train_markup   FILE   Processed train CSV
--test_markup    FILE   Processed test CSV
--dataset_path   DIR    Root image directory
--output         FILE   Output .pkl path (default: mymodels/weights/clip_linreg.pkl)
--batch_size     INT    CLIP encoding batch size (default: 64)
--device         STR    torch device (default: cpu)
```

```bash
python 3_training/train_clip_linreg.py \
  --train_markup train_sample.csv \
  --test_markup  test_sample.csv \
  --dataset_path sample_dataset/images/ \
  --output       mymodels/weights/clip_linreg.pkl \
  --device       cuda:0
```

---

### `find_best_epoch.py`

Scans a directory of `.pth` checkpoint files and reports the epoch with the
best validation metric.

```
--weights_dir   DIR   Directory with .pth checkpoint files
--metric        STR   Metric key to maximise (default: Spearmanr)
--print_all           Print all epochs, not just the best
```

```bash
python 3_training/find_best_epoch.py \
  --weights_dir weights/run_stacked_resnet152/ \
  --metric      Spearmanr \
  --print_all
```

---

## Stage 4 — Evaluation

### `run_all.py`

Runs all available models (neural, simple, SOTA IQA) and prints a combined
results table. Requires model weights in `mymodels/weights/`.

```
--markup        FILE   Processed CSV
--dataset_path  DIR    Root image directory
--device        STR    torch device (default: cpu)
-P                     Preload all images to RAM before evaluation
-o, --output    FILE   (optional) save metrics table to CSV
--save_preds    FILE   (optional) save per-pair predictions CSV (for rejection_curve.py)
```

```bash
python 4_evaluation/run_all.py \
  --markup       sample.csv \
  --dataset_path sample_dataset/images/ \
  --device       cuda:0 \
  -P \
  --output       results_table.csv \
  --save_preds   predictions.csv
```

---

### `eval_nn_models.py`

Evaluates all neural models whose `.pth` weights are in `mymodels/weights/`,
plus the CLIP + LinearRegression model (`clip_linreg.pkl`).

```
--markup        FILE   Processed CSV
-d, --dataset_path DIR Root image directory
--device        STR    torch device (default: cpu)
-P                     Preload images to RAM
```

```bash
python 4_evaluation/eval_nn_models.py \
  --markup sample.csv \
  -d       sample_dataset/images/ \
  --device cuda:0
```

---

### `eval_simple_models.py`

Evaluates `linreg.pkl` and `rfmodel.pkl`. The feature list is read from
`simple_model_features.json` in the same directory (saved by `train_simple_models.py`);
if not found, all numeric columns in the CSV are used.

```
--markup   FILE   Processed CSV
```

```bash
python 4_evaluation/eval_simple_models.py --markup sample.csv
```

---

### `eval_sota_metrics.py`

Evaluates reference-free IQA metrics: PIQE, BRISQUE, TV, CLIP_IQA, LIQE, ARNIQA, and
optionally LARIQA (requires the external package — see below).
Each metric scores images individually; the pairwise preference is predicted from
the sign of `metric(left) − metric(right)`.

```
--markup          FILE   Processed CSV
-d, --dataset_path DIR   Root image directory
--device          STR    torch device (default: cpu)
-P                       Preload images to RAM
--lariqa_weights  FILE   (optional) path to LARIQA .pt weights file
```

```bash
python 4_evaluation/eval_sota_metrics.py \
  --markup sample.csv \
  -d       sample_dataset/images/

# With LARIQA (install first: pip install git+https://github.com/nasimjamshidi/LAR-IQA.git):
python 4_evaluation/eval_sota_metrics.py \
  --markup          sample.csv \
  -d                sample_dataset/images/ \
  --lariqa_weights  /path/to/lariqa_weights.pt
```

---

### Evaluation metrics

| Metric | Description |
|---|---|
| **Accuracy** | Fraction of pairs where the model agrees with the human majority vote |
| **Spearman** | Spearman ρ between predicted and ground-truth MOS per scene (after BT fitting) |
| **Kendall** | Kendall τ, same |
| **Top-1 accuracy** | Fraction of scenes where the model correctly identifies the most-preferred style |

---

## Stage 5 — Analysis

### `mean_winrate.py`

Computes the mean win rate per rendering style from raw Toloka TSV files.
Win rate is in [−1, +1]; positive means more often preferred.

```
--markups   FILE…   Toloka result TSV files
```

```bash
python 5_analysis/mean_winrate.py --markups data/Result_batch_*.tsv
```

---

### `vote_distribution.py`

Plots the distribution of per-pair vote differences and MOS values.
Saves `vote_diff_distribution.pdf` and `mos_distribution.pdf`.

```
--markups     FILE…   Toloka result TSV files
--output_dir  DIR     Output directory (default: .)
--dpi         INT     Figure DPI (default: 150)
```

```bash
python 5_analysis/vote_distribution.py \
  --markups    data/Result_batch_*.tsv \
  --output_dir figures/
```

---

### `bootstrapping.py`

Estimates inter-annotator agreement by bootstrapping: repeatedly samples one
vote per annotator per pair and computes BT-Spearman correlation with the
full-data MOS. The resulting distribution is the human-level ceiling.
Saves `bootstrapped_agreement.pdf`.

```
--markups     FILE…   Toloka result TSV files
--n_repeats   INT     Bootstrap iterations (default: 1000)
--output_dir  DIR     Output directory (default: .)
--seed        INT     Random seed (default: 42)
```

```bash
python 5_analysis/bootstrapping.py \
  --markups    data/Result_batch_*.tsv \
  --n_repeats  1000 \
  --output_dir figures/
```

---

### `estimate_max_accuracy.py`

Estimates the maximum achievable pairwise accuracy by bootstrapping individual
votes against the majority-vote ground truth. Saves `max_accuracy.pdf`.

```
--markups      FILE…   Toloka result TSV files
--n_bootstrap  INT     Bootstrap iterations (default: 1000)
--sample_size  INT     Votes per pair per sample (default: 25)
--output_dir   DIR     Output directory (default: .)
--seed         INT     Random seed (default: 42)
```

```bash
python 5_analysis/estimate_max_accuracy.py \
  --markups     data/Result_batch_*.tsv \
  --n_bootstrap 1000
```

---

### `approximate_bt_scores.py`

Recovers per-scene absolute style rankings from pairwise MOS by fitting a
Bradley-Terry model via least-squares. Scores are min-normalised to 0 within
each scene. Saves a JSON with structure `{scene: {style: bt_score}}`.

```
--markup   FILE   Processed CSV (output of calculate_features.py)
--output   FILE   Output JSON path
```

```bash
python 5_analysis/approximate_bt_scores.py \
  --markup sample.csv \
  --output bt_scores.json
```

---

### `em_vote_estim.py`

Library module — import and use the `EMer` class directly. Estimates
per-annotator reliability (α) and per-task difficulty (β) via an EM algorithm.
No command-line interface.

```python
from em_vote_estim import EMer

emer = EMer(votes_dict)   # {task_id: {worker_id: vote}}
emer.run(n_iters=50)
print(emer.worker_reliability)
print(emer.task_difficulty)
```

---

### `feature_correlations.py`

Computes and visualises correlations between image/XMP features in the processed
CSV. Saves a heatmap PDF and (optionally) evaluates each feature individually
against MOS via logistic regression.

```
--markup        FILE   Processed CSV
--train_markup  FILE   (optional) train split for per-feature accuracy
--test_markup   FILE   (optional) test split for per-feature accuracy
--output_dir    DIR    Output directory (default: .)
--top_pairs     INT    Number of top correlated pairs to print (default: 20)
--dpi           INT    Figure DPI (default: 150)
```

```bash
python 5_analysis/feature_correlations.py \
  --markup       sample.csv \
  --train_markup train_sample.csv \
  --test_markup  test_sample.csv \
  --output_dir   figures/
```

---

### `plot_rank_histograms.py`

Visualises how often each slider value reaches each rank position in
single-parameter slider experiments. Produces a 2D histogram PDF per experiment.

```
--markups     FILE…   Toloka result TSV files (one per experiment)
--labels      STR…    Human-readable label per TSV (same order)
--output_dir  DIR     Output directory (default: .)
--dpi         INT     Figure DPI (default: 300)
```

```bash
python 5_analysis/plot_rank_histograms.py \
  --markups Contrast_Exp/Contrast_full.tsv \
            Exposure_Exp/Exposure_full.tsv \
  --labels  Contrast Exposure \
  --output_dir histograms/
```

---

### `slider_study/sliders_frequency.py`

Counts how often each Lightroom XMP slider is changed from its default value
across all expert-rendered styles. Saves a horizontal bar chart PDF.
Optionally produces a scatter plot of mean edit count vs win rate per expert
if `--winrates` is provided.

```
--metadata_dir   DIR    Root directory of adobe5k_metadata/ JSON files
--output_dir     DIR    Output directory (default: .)
--top_n          INT    Number of sliders in the chart (default: 19)
--winrates       FILE   (optional) JSON {style_name: win_rate} for scatter plot
--dpi            INT    Figure DPI (default: 300)
```

```bash
python 5_analysis/slider_study/sliders_frequency.py \
  --metadata_dir adobe5k_metadata/ \
  --output_dir   figures/
```

---

### `slider_study/feature_importance.py`

For each (Lightroom slider, content category) pair, trains a logistic regression
on the train split and evaluates on the test split. Results are visualised as
radar charts (one panel per content category). Requires BLIP tags JSON from
`blip_tagging.py`.

```
--train_markup   FILE   Processed train CSV
--test_markup    FILE   Processed test CSV
--tags           FILE   BLIP tags JSON (output of blip_tagging.py)
--output_dir     DIR    Output directory (default: .)
--n_restarts     INT    Evaluation restarts per pair (default: 16)
--dpi            INT    Figure DPI (default: 200)
```

```bash
python 5_analysis/slider_study/feature_importance.py \
  --train_markup train_sample.csv \
  --test_markup  test_sample.csv \
  --tags         scene_tags.json \
  --output_dir   figures/
```

---

### `slider_study/edits_vs_winrate.py`

Correlates the number of Lightroom slider edits (relative to the most common
default) with the win rate of each expert-rendered style per scene.
Saves two scatter plot PDFs: per-image and per-style (with error bars).

```
--markups        FILE…   Toloka result TSV files
--metadata_dir   DIR     Root directory of adobe5k_metadata/ JSON files
--output_dir     DIR     Output directory (default: .)
--dpi            INT     Figure DPI (default: 300)
```

```bash
python 5_analysis/slider_study/edits_vs_winrate.py \
  --markups      data/Result_batch_*.tsv \
  --metadata_dir adobe5k_metadata/ \
  --output_dir   figures/
```

---

### `slider_study/distribution_by_tags.py`

For each content category (from BLIP tags), computes the distribution of Lightroom
slider values across all scenes in that category and compares it to the global
distribution using cosine similarity. Saves a heatmap of per-category similarities
and (optionally) per-slider histograms for categories that differ from the baseline.

```
--metadata_dir   DIR    Root directory of adobe5k_metadata/ JSON files
--tags           FILE   BLIP tags JSON (output of blip_tagging.py)
--output_dir     DIR    Output directory (default: .)
--top_n          INT    Top-N sliders to visualise (default: 20)
--sim_threshold  FLOAT  Similarity below this value triggers per-slider histograms (default: 0.9)
--dpi            INT    Figure DPI (default: 200)
```

```bash
python 5_analysis/slider_study/distribution_by_tags.py \
  --metadata_dir adobe5k_metadata/ \
  --tags         scene_tags.json \
  --output_dir   figures/
```

---

### `rejection_curve.py`

Plots model accuracy as a function of the fraction of rejected uncertain pairs
(Fig. 7 in the paper). Pairs are ranked by PMOS certainty `|PMOS − 0.5|`; at each
threshold the least-certain pairs are discarded and accuracy is computed on the rest.
The dual x-axis shows both the rejection fraction (%) and the corresponding
PMOS certainty threshold.

Requires a predictions CSV produced by `run_all.py --save_preds`.

```
--preds          FILE   Predictions CSV from run_all.py --save_preds
--models         STR…   (optional) model column names to plot (default: all)
--max_rejection  FLOAT  Maximum rejection fraction on x-axis (default: 0.6)
--n_points       INT    Number of x-axis points (default: 100)
--output         FILE   Output path (default: rejection_curve.pdf)
--dpi            INT    Figure DPI (default: 200)
```

```bash
# Step 1: generate per-pair predictions
python 4_evaluation/run_all.py \
  --markup       sample.csv \
  --dataset_path sample_dataset/images/ \
  --device       cpu \
  --save_preds   predictions.csv

# Step 2: plot rejection curve
python 5_analysis/rejection_curve.py \
  --preds  predictions.csv \
  --output rejection_curve.pdf
```

---

## Stage 6 — Cross-dataset benchmark

### `predict_scores.py`

Runs reference-free IQA metrics (PIQE, BRISQUE, TV, CLIP_IQA, LIQE, ARNIQA, LARIQA)
on an external IQA dataset and saves per-image scores and Spearman/Pearson/Kendall
correlations to a JSON file. Supports datasets distributed as a CSV with a
`dis_img_path` column (and optional `score` ground-truth) or as a plain image folder.

Outputs one `<dataset_name>.json` per run; re-running appends results for new metrics
without overwriting already-computed ones.

```
--path2data       FILE/DIR  Dataset CSV or image folder
--methods         STR…      Metrics to run (default: all)
                             Choices: PIQE BRISQUE TV CLIP_IQA LIQE ARNIQA LARIQA
--device          STR        torch device (default: cpu)
--lariqa_weights  FILE       (optional) LARIQA .pt weights file
--output_dir      DIR        Output directory (default: .)
```

```bash
python 6_benchmark/predict_scores.py \
  --path2data  /data/LIVE/LIVE.csv \
  --methods    BRISQUE LIQE ARNIQA \
  --device     cuda:0 \
  --output_dir benchmark_results/
```

---

### `render_table.py`

Reads all per-dataset JSON files produced by `predict_scores.py` and aggregates
them into a single CSV correlation table (metrics × datasets), matching Table 4 of
the paper.

```
--json_dir   DIR    Directory with .json files from predict_scores.py
--output     FILE   Output CSV path (default: benchmark_table.csv)
--metric     STR    Correlation to report: mean | pearson | spearman | kendall
                    (default: mean — average of |Pearson|, |Spearman|, |Kendall|)
```

```bash
python 6_benchmark/render_table.py \
  --json_dir benchmark_results/ \
  --output   benchmark_table.csv \
  --metric   mean
```

---

## Dataset format

The central data object produced by `calculate_features.py` is a CSV with one row
per **pairwise comparison**:

| Column | Description |
|---|---|
| `name` | Scene filename (e.g. `a0001-jmac_DSC1459.jpeg`) |
| `left`, `right` | Rendering style names (`tiff16_a`…`tiff16_e`, `original`) |
| `mos` | Mean Opinion Score in [0, 1]; `> 0.5` means left was preferred |
| `hue_left/right`, `std_left/right`, … | Per-image visual features (HSL, chroma) |
| `Exposure_left/right`, `Contrast_left/right`, … | Lightroom XMP parameters |
| `category_People`, `category_Night`, … | Binary content category flags from BLIP |

The raw annotation TSV format (Toloka-compatible) has columns:
`INPUT:image_left`, `INPUT:image_right`, `OUTPUT:result` (LEFT/RIGHT/BOTH),
`GOLDEN:result` (BOTH for attention checks, empty otherwise).

---

## Reproducibility

The repository includes three tiers of reproducibility checks.

### Tier 1 — CPU, no pretrained weights

Downloads the dataset and verifies all preprocessing, simple-model training, SOTA metrics,
analysis scripts, and BLIP accuracy (Supplementary Table 1). Runs on any CPU machine.

```bash
# Download the dataset first:
huggingface-cli download vsevolodpl/REPID --repo-type dataset --local-dir ./repid_data

# Then run:
bash reproduce_cpu.sh ./repid_data
```

### Tier 2 — GPU, pretrained weights → Table 1

Downloads pretrained weights from HuggingFace and verifies all 25 rows of Table 1 (±0.01).
Requires a CUDA GPU.

```bash
# Download dataset + weights:
huggingface-cli download vsevolodpl/REPID --repo-type dataset --local-dir ./repid_data
huggingface-cli download vsevolodpl/REPID --repo-type model   --local-dir ./mymodels/weights/

# Then run:
bash reproduce_gpu.sh ./repid_data cuda:0
```

### Checking a results CSV against the paper

`check_results.py` compares any CSV produced by `run_all.py --output` against the
numbers in `expected_results.json` (extracted from paper Tables 1–4) and prints
a pass/fail table:

```bash
python check_results.py --results results_table.csv --tol 0.01
```

---

## Citation

```bibtex
@article{repid2025,
  title   = {Beyond Distortions: A Benchmark for Subjective Evaluation of Image Rendering Quality},
  author  = {Plohotnuk, Vsevolod and others},
  journal = {arXiv preprint arXiv:2512.05209},
  year    = {2025}
}
```

## Contact

**Vsevolod Plohotnuk** — plokhotnyuk.v@miriai.org
