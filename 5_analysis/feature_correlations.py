#!/usr/bin/env python
"""
Analyze correlations between image/XMP features in the processed CSV.

Outputs:
  - A PDF heatmap of the feature correlation matrix
  - Ranked list of the most correlated feature pairs
  - Per-feature prediction accuracy on MOS (via logistic regression)
"""

import sys
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import eval_metrics, preprocess_frame


NON_FEATURE_COLS = {'name', 'left', 'right', 'mos', 'mse'}


def feature_vs_mos(feat_train, mos_train, feat_test, mos_test):
    """Fit a logistic regression on a single feature and return accuracy metrics."""
    clf = LogisticRegression(solver='liblinear', penalty='l2', C=0.2)
    mask_tr = ~np.isnan(feat_train)
    mask_te = ~np.isnan(feat_test)
    if mask_tr.sum() < 10 or mask_te.sum() < 10:
        return None
    clf.fit(feat_train[mask_tr].reshape(-1, 1), (mos_train[mask_tr] > 0.5))
    # Flip sign if Spearman is negative
    if np.corrcoef(feat_train[mask_tr], mos_train[mask_tr])[0, 1] < 0:
        clf2 = LogisticRegression(solver='liblinear', penalty='l2', C=0.2)
        clf2.fit((-feat_train[mask_tr]).reshape(-1, 1), (mos_train[mask_tr] > 0.5))
        preds2 = clf2.predict((-feat_test[mask_te]).reshape(-1, 1)).astype(float)
        preds = clf2.predict((-feat_test[mask_te]).reshape(-1, 1)).astype(float)
        return float(((preds > 0.5) == (mos_test[mask_te] > 0.5)).mean())
    preds = clf.predict(feat_test[mask_te].reshape(-1, 1)).astype(float)
    return float(((preds > 0.5) == (mos_test[mask_te] > 0.5)).mean())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--markup', type=Path, required=True,
                        help='Processed CSV (output of calculate_features.py)')
    parser.add_argument('--train_markup', type=Path, default=None,
                        help='Train split CSV (for per-feature accuracy; uses --markup if omitted)')
    parser.add_argument('--test_markup', type=Path, default=None,
                        help='Test split CSV (for per-feature accuracy; uses --markup if omitted)')
    parser.add_argument('--output_dir', type=Path, default=Path('.'),
                        help='Directory for output PDFs (default: .)')
    parser.add_argument('--top_pairs', type=int, default=20,
                        help='Number of top correlated pairs to print (default: 20)')
    parser.add_argument('--dpi', type=int, default=150)
    args = parser.parse_args()

    data = pd.read_csv(args.markup)
    bad_params = [c for c in data.columns if data[c].nunique() <= 2]
    data = preprocess_frame(data, bad_params, diff=True, drop_original=True, dropna=False)

    feat_names = sorted(c for c in data.columns if c not in NON_FEATURE_COLS
                        and data[c].nunique() > 2)

    print(f'Features: {len(feat_names)}')

    # --- Correlation matrix ---
    feat_matrix = np.nan_to_num(data[feat_names].to_numpy().astype(float))
    corr = np.corrcoef(feat_matrix.T)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 8), dpi=args.dpi)
    divider = make_axes_locatable(ax)
    im = ax.imshow(np.abs(corr), vmin=0, vmax=1, cmap='hot_r')
    cax = divider.append_axes('right', size='5%', pad=0.05)
    fig.colorbar(im, cax=cax)
    ax.set_title('|Feature correlation matrix|')
    fig.tight_layout()
    out = args.output_dir / 'feature_correlation_matrix.pdf'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved → {out}')

    # --- Top correlated pairs ---
    rows, cols = np.triu_indices_from(corr, k=1)
    pairs = sorted(
        [(feat_names[i], feat_names[j], abs(corr[i, j])) for i, j in zip(rows, cols)],
        key=lambda x: x[2], reverse=True
    )
    print(f'\nTop {args.top_pairs} most correlated feature pairs:')
    for f1, f2, c in pairs[:args.top_pairs]:
        print(f'  {f1:<35} × {f2:<35}  |r| = {c:.4f}')

    # --- Per-feature accuracy ---
    if args.train_markup or args.test_markup:
        src_train = args.train_markup or args.markup
        src_test = args.test_markup or args.markup
        tr = pd.read_csv(src_train)
        te = pd.read_csv(src_test)
        tr = preprocess_frame(tr, bad_params, diff=True, drop_original=True, dropna=False)
        te = preprocess_frame(te, bad_params, diff=True, drop_original=True, dropna=False)

        results = {}
        for feat in feat_names:
            if feat not in tr.columns or feat not in te.columns:
                continue
            acc = feature_vs_mos(
                tr[feat].to_numpy(), tr.mos.to_numpy(),
                te[feat].to_numpy(), te.mos.to_numpy()
            )
            if acc is not None:
                results[feat] = acc

        print(f'\nPer-feature accuracy (top 20):')
        for feat, acc in sorted(results.items(), key=lambda x: -x[1])[:20]:
            print(f'  {feat:<35}  acc = {acc:.4f}')
