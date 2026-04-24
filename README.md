# DEAR: Dataset for Evaluating the Aesthetics of Rendering - Code Repository

[![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face-Dataset-%23FFD21E?logo=huggingface)](https://huggingface.co/datasets/vsevolodpl/DEAR)
[![arXiv](https://img.shields.io/badge/arXiv-2512.05209-b31b1b.svg)](https://arxiv.org/abs/2512.05209)

## Overview
This repository contains the evaluation code for the **DEAR (Dataset for Evaluating the Aesthetics of Rendering)** benchmark. The code enables:
1. Conversion of raw dataset markup into standardized evaluation format
2. Comprehensive benchmarking of aesthetic rendering evaluation models
3. Reproduction of results from our paper with a 100-image sample dataset

## Repository Structure
```
├── README.md
├── Calculate_features.py         # Converts raw markup to evaluation-ready CSV
├── run_all.py                    # Main evaluation script for all models
├── sample.csv                    # Pre-processed sample dataset (output from Calculate_features.py)
├── requirements.txt              # Python dependencies
├── eval_nn_models.py             # Evaluation script for neural models
├── eval_simple_models.py         # Evaluation script for linear regression and random forest
├── eval_sota_metrics.py          # Evaluation script for SotA models from other papers
├── mydatasets.py
├── NN_helper_functions.py
├── utils.py
├── LARIQA/
├── mymodels/
│   └── weights/
└── sample_dataset/              # Sample dataset folder
    ├── categories.txt
    ├── raw_markup.tsv           # Raw markup sample
    ├── adobe5k_metadata/
    │   ├── tiff16_a/
    │   ├── tiff16_b/
    │   ├── tiff16_c/
    │   ├── tiff16_d/
    │   └── tiff16_e/
    └── images/
        ├── original/
        ├── tiff16_a/
        ├── tiff16_b/
        ├── tiff16_c/
        ├── tiff16_d/
        └── tiff16_e/
```
## Dataset Overview

This sample contains **100 scenes** (600 total images) with **pairwise human preference annotations** collected through large-scale crowdsourcing. Each scene is rendered in **6 distinct styles**:

- **Style A-E**: Five different photographer-specific renderings (Expert A through Expert E from the original MIT-Adobe FiveK dataset)
- **Neutral**: Adobe Photoshop auto mode rendering (serves as a baseline/reference style)

Each pair of renderings for the same scene was evaluated by multiple human annotators who indicated which version they preferred or if they considered them equally appealing. This rich preference data enables training models to predict aesthetic preferences across different rendering styles.

|style a|style b|style c|style d|style e|neutral|
|-------|-------|-------|-------|-------|-------|
|<img src="./sample_dataset/images/tiff16_a/a2031-WP_CRW_5715.jpeg">|<img src="./sample_dataset/images/tiff16_b/a2031-WP_CRW_5715.jpeg">|<img src="./sample_dataset/images/tiff16_c/a2031-WP_CRW_5715.jpeg">|<img src="./sample_dataset/images/tiff16_d/a2031-WP_CRW_5715.jpeg">|<img src="./sample_dataset/images/tiff16_e/a2031-WP_CRW_5715.jpeg">|<img src="./sample_dataset/images/original/a2031-WP_CRW_5715.jpeg">|
|<img src="./sample_dataset/images/tiff16_a/a3214-KE_-8375.jpeg">|<img src="./sample_dataset/images/tiff16_b/a3214-KE_-8375.jpeg">|<img src="./sample_dataset/images/tiff16_c/a3214-KE_-8375.jpeg">|<img src="./sample_dataset/images/tiff16_d/a3214-KE_-8375.jpeg">|<img src="./sample_dataset/images/tiff16_e/a3214-KE_-8375.jpeg">|<img src="./sample_dataset/images/original/a3214-KE_-8375.jpeg">|
|<img src="./sample_dataset/images/tiff16_a/a0196-2004-01-25 13-34-10 CRW_3079.jpeg">|<img src="./sample_dataset/images/tiff16_b/a0196-2004-01-25 13-34-10 CRW_3079.jpeg">|<img src="./sample_dataset/images/tiff16_c/a0196-2004-01-25 13-34-10 CRW_3079.jpeg">|<img src="./sample_dataset/images/tiff16_d/a0196-2004-01-25 13-34-10 CRW_3079.jpeg">|<img src="./sample_dataset/images/tiff16_e/a0196-2004-01-25 13-34-10 CRW_3079.jpeg">|<img src="./sample_dataset/images/original/a0196-2004-01-25 13-34-10 CRW_3079.jpeg">|
|<img src="./sample_dataset/images/tiff16_a/a0036-jn_2007_05_05__183.jpeg">|<img src="./sample_dataset/images/tiff16_b/a0036-jn_2007_05_05__183.jpeg">|<img src="./sample_dataset/images/tiff16_c/a0036-jn_2007_05_05__183.jpeg">|<img src="./sample_dataset/images/tiff16_d/a0036-jn_2007_05_05__183.jpeg">|<img src="./sample_dataset/images/tiff16_e/a0036-jn_2007_05_05__183.jpeg">|<img src="./sample_dataset/images/original/a0036-jn_2007_05_05__183.jpeg">|
|<img src="./sample_dataset/images/tiff16_a/a3308-Ja_Pe-23.jpeg">|<img src="./sample_dataset/images/tiff16_b/a3308-Ja_Pe-23.jpeg">|<img src="./sample_dataset/images/tiff16_c/a3308-Ja_Pe-23.jpeg">|<img src="./sample_dataset/images/tiff16_d/a3308-Ja_Pe-23.jpeg">|<img src="./sample_dataset/images/tiff16_e/a3308-Ja_Pe-23.jpeg">|<img src="./sample_dataset/images/original/a3308-Ja_Pe-23.jpeg">|
|<img src="./sample_dataset/images/tiff16_a/a0742-IMG_2429.jpeg">|<img src="./sample_dataset/images/tiff16_b/a0742-IMG_2429.jpeg">|<img src="./sample_dataset/images/tiff16_c/a0742-IMG_2429.jpeg">|<img src="./sample_dataset/images/tiff16_d/a0742-IMG_2429.jpeg">|<img src="./sample_dataset/images/tiff16_e/a0742-IMG_2429.jpeg">|<img src="./sample_dataset/images/original/a0742-IMG_2429.jpeg">|

### Key Features

- **Human-centered evaluation**: Captures nuanced aesthetic preferences rather than technical distortions
- **Multiple rendering styles**: Six distinct interpretations per scene allow for fine-grained preference analysis
- **Expert vs. automated rendering**: Comparison between professional photographer styles and Adobe's auto mode
- **Diverse content**: Scenes span portraits, landscapes, food, animals, night photography, and general vernacular subjects

### Metadata

Each image includes comprehensive metadata extracted from the original TIFF XMP data, including:

- **Technical parameters**: Exposure settings, white balance, contrast, saturation, and tone curve adjustments
- **Rendering information**: Software version, processing history, and renderer identifiers
- **Content categories**: Auto-generated scene classifications (people, animals, food, night scenes, etc.)
- **Image properties**: Dimensions, color profiles, and format specifications
- **Source information**: Original filename, capture device, and photographer attribution

## Evaluation of models

### Prerequisites
Install dependecies:
```bash
pip install -r requirements.txt
```

### Step 1 (optional): Prepare Dataset Markup
Run from the root of the repository.
Convert raw human preference annotations into evaluation-ready format:
```bash
python Calculate_features.py \
  --markup=./sample_dataset/raw_markup.tsv \
  --dataset_path=./sample_dataset/images/ \
  --version_name=sample
```
**Arguments:**
- `--markup`: Path to raw TSV markup file containing human preferences
- `--dataset_path`: Directory containing rendering pair images
- `--version_name`: Prefix for output CSV filename (e.g., "sample" → `sample.csv`)

**Output:** `sample.csv` containing processed dataset ready for evaluation.

### Step 2: Run Model Evaluation
Run from the root of the repository.
Benchmark all models against human preferences:
```bash
python run_all.py \
  --markup=./sample.csv \
  --dataset_path=./sample_dataset/images/
```
**Arguments:**
- `--markup`: Path to processed CSV file from Step 1
- `--dataset_path`: Directory containing folders with renders of images
- `-P`, `--preload`: preload images to the RAM for faster evaluation
- `--device`: Device to use (e.g., cuda:0, cpu)

## Evaluation Results
Running `run_all.py` produces the following metrics table comparing model performance:

| Model                            | Accuracy | Spearman | Kendall | Top 1 Accuracy |
|----------------------------------|----------|----------|---------|---------------|
| Siamese Resnet50                 | 0.800678 | 0.723429 | 0.621333| 0.48          |
| Siamese Resnet152                | 0.814237 | 0.748000 | 0.637333| 0.61          |
| Siamese MobileNetV2              | 0.879322 | 0.869714 | 0.802667| 0.68          |
| Siamese MobileNetV3(L)           | 0.819661 | 0.761714 | 0.652000| 0.50          |
| Stacked Resnet50                 | 0.826441 | 0.761143 | 0.653333| 0.54          |
| Stacked Resnet152                | 0.821017 | 0.749714 | 0.646667| 0.50          |
| Stacked MobileNetV2              | 0.816949 | 0.755429 | 0.648000| 0.57          |
| Stacked MobileNetV3(L)           | 0.810847 | 0.756571 | 0.649333| 0.56          |
| Features Stacked MobileNetV3(L)  | 0.829153 | 0.773143 | 0.656000| 0.52          |
| Features Stacked Resnet152       | 0.806780 | 0.743429 | 0.641333| 0.53          |
| Features Siamese MobileNetV3(L)  | 0.825763 | 0.777143 | 0.674667| 0.52          |
| Features Siamese Resnet152       | 0.807458 | 0.742857 | 0.632000| 0.53          |
| Linear Regression                | 0.771000 | 0.634000 | 0.550000| 0.49          |
| Random Forest                    | 0.883000 | 0.861000 | 0.794000| 0.74          |
| PIQE                             | 0.513220 | 0.011429 | 0.025333| 0.18          |
| LIQE                             | 0.690169 | 0.458286 | 0.366667| 0.33          |
| CLIP_IQA                         | 0.716610 | 0.508571 | 0.414667| 0.37          |
| BRISQUE                          | 0.650847 | 0.340571 | 0.280000| 0.39          |
| TV                               | 0.736271 | 0.585714 | 0.480000| 0.33          |
| ARNIQA                           | 0.650847 | 0.417714 | 0.329333| 0.30          |
| LARIQA                           | 0.595932 | 0.249714 | 0.202667| 0.27          |

## Contact
For questions or collaboration requests:
- **Vsevolod Plohotnuk** (Corresponding Author)  
  Email: plokhotnyuk.v@miriai.org  
  Affiliations:  
  - Color Reproduction and Synthesis Institute, Moscow 119991, Russia  
  - Computational color photography Laboratory, Moscow 123112, Russia  
  - Moscow Independent Research Institute of Artificial Intelligence, Moscow 125635, Russia

> **Note for SCIS Submission:** This code package accompanies our manuscript submission to Science China Information Sciences (SCIS). The repository contains all necessary components to reproduce the results presented in the paper using the provided 100-image sample dataset.