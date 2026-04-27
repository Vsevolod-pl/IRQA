#!/usr/bin/env python
"""
Per-category feature importance: how well does each Lightroom slider (as a
single feature) predict pairwise MOS within each scene content category?

For each (slider, category) pair, a logistic regression is trained on the
train split and evaluated on the test split. Results are visualised as
radar charts (one per content category).

Requires:
  - train/test CSV files with per-pair MOS and slider values
  - A BLIP VQA tags JSON file mapping scene names to category labels
    (as produced by blip_tagging.py)
  - radar_chart.py (bundled in this directory)
"""

import sys
import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm.auto import tqdm
from matplotlib import pyplot as plt
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils import load_json, preprocess_frame
from radar_chart import radar_factory


TARGET_SLIDERS = [
    'Tint', 'Temperature', 'Vibrance', 'Saturation', 'Contrast',
    'ParametricHighlights', 'ParametricLights', 'ParametricDarks',
    'ParametricShadows', 'Shadows', 'HighlightRecovery', 'Exposure',
]

SLIDER_LABELS = [
    'Tint', 'Temperature', 'Vibrance', 'Saturation', 'Contrast',
    'Parametric\nHighlights', 'Parametric\nLights', 'Parametric\nDarks',
    'Parametric\nShadows', 'Shadows', 'Highlight\nRecovery', 'Exposure',
]


def eval_feature(X_tr, y_tr, X_te, y_te):
    mask_tr = ~np.isnan(X_tr)
    mask_te = ~np.isnan(X_te)
    if mask_tr.sum() < 5 or mask_te.sum() < 5:
        return 0.5
    clf = LogisticRegression(solver='liblinear', penalty='l2', C=0.2)
    clf.fit(X_tr[mask_tr].reshape(-1, 1), y_tr[mask_tr])
    preds = clf.predict(X_te[mask_te].reshape(-1, 1))
    return float((preds == y_te[mask_te]).mean())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train_markup', type=Path, required=True)
    parser.add_argument('--test_markup', type=Path, required=True)
    parser.add_argument('--tags', type=Path, required=True,
                        help='BLIP tags JSON file (output of blip_tagging.py)')
    parser.add_argument('--output_dir', type=Path, default=Path('.'))
    parser.add_argument('--n_restarts', type=int, default=16,
                        help='Evaluation restarts per (slider, category) pair (default: 16)')
    parser.add_argument('--dpi', type=int, default=200)
    args = parser.parse_args()

    categories_dict = load_json(args.tags)
    all_categories = list(categories_dict[next(iter(categories_dict))])

    slider_cols_l = [s + '_left' for s in TARGET_SLIDERS]
    slider_cols_r = [s + '_right' for s in TARGET_SLIDERS]
    keep_cols = slider_cols_l + slider_cols_r + ['mos', 'name', 'left', 'right']
    ban_cols_tr = [c for c in pd.read_csv(args.train_markup).columns if c not in keep_cols]

    tr = preprocess_frame(
        pd.read_csv(args.train_markup), ban_cols_tr, diff=True, drop_original=False, dropna=False
    ).reset_index(drop=True)
    te = preprocess_frame(
        pd.read_csv(args.test_markup), ban_cols_tr, diff=True, drop_original=False, dropna=False
    ).reset_index(drop=True)

    y_tr = (tr.mos > 0.5).to_numpy()
    y_te = (te.mos > 0.5).to_numpy()

    # Build per-category boolean masks
    tr_cats = {cat: np.array([categories_dict.get(n, {}).get(cat, 'no') == 'yes'
                               for n in tr.name]) for cat in all_categories}
    te_cats = {cat: np.array([categories_dict.get(n, {}).get(cat, 'no') == 'yes'
                               for n in te.name]) for cat in all_categories}

    results = {(s, c): [] for s in TARGET_SLIDERS for c in all_categories}

    for cat in tqdm(all_categories, desc='Categories'):
        for slider in TARGET_SLIDERS:
            if slider not in tr.columns:
                continue
            X_tr_cat = tr[slider].to_numpy()[tr_cats[cat]]
            y_tr_cat = y_tr[tr_cats[cat]]
            X_te_cat = te[slider].to_numpy()[te_cats[cat]]
            y_te_cat = y_te[te_cats[cat]]
            for _ in range(args.n_restarts):
                idx = np.random.choice(len(X_te_cat), size=len(X_te_cat), replace=True)
                acc = eval_feature(X_tr_cat, y_tr_cat, X_te_cat[idx], y_te_cat[idx])
                results[slider, cat].append(acc)
            # Full eval (no resampling)
            results[slider, cat].append(eval_feature(X_tr_cat, y_tr_cat, X_te_cat, y_te_cat))

    # --- Radar charts ---
    N = len(TARGET_SLIDERS)
    theta = radar_factory(N, frame='polygon')
    theta2 = np.append(theta, theta[0])
    sliders2 = TARGET_SLIDERS + [TARGET_SLIDERS[0]]

    acc_vals = [results[s, c] for s in TARGET_SLIDERS for c in all_categories]
    acc_max = max(max(v) for v in acc_vals)
    acc_min = min(min(v) for v in acc_vals)

    n_cats = len(all_categories)
    ncols = 3
    nrows = (n_cats + ncols - 1) // ncols

    args.output_dir.mkdir(parents=True, exist_ok=True)

    fig, axs = plt.subplots(figsize=(ncols * 6, nrows * 5), nrows=nrows, ncols=ncols,
                            subplot_kw=dict(projection='radar'), dpi=args.dpi)
    fig.subplots_adjust(wspace=0.4, hspace=0.3)
    for ax, cat in zip(axs.flat, all_categories):
        mean_accs = [np.mean(results[s, cat]) - acc_min for s in TARGET_SLIDERS]
        q25 = [np.quantile(results[s, cat], 0.25) - acc_min for s in sliders2]
        q75 = [np.quantile(results[s, cat], 0.75) - acc_min for s in sliders2]
        ax.set_title(cat, y=1.1)
        ax.plot(theta, mean_accs)
        ax.fill_between(theta2, q25, q75, alpha=0.3)
        ax.set_varlabels(SLIDER_LABELS)
        ax.set_rlim(0, acc_max - acc_min)
        ax.set_yticklabels([])

    for ax in axs.flat[n_cats:]:
        ax.set_visible(False)

    out = args.output_dir / 'feature_importance_by_category.pdf'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved → {out}')
