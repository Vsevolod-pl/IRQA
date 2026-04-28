#!/usr/bin/env python
"""
Rejection curve: accuracy as a function of the fraction of rejected uncertain pairs.

Pairs are sorted by ground-truth PMOS certainty |PMOS − 0.5| (ascending).
At each rejection threshold the least-certain pairs are discarded and accuracy
is computed on the remaining pairs.

Input:
  A predictions CSV produced by run_all.py --save_preds, with columns:
    name, left, right, mos   — standard markup columns
    <model_1>, <model_2>, …  — one column per model with predicted PMOS values

Usage:
  # First generate predictions:
  python 4_evaluation/run_all.py --markup test.csv -d images/ \\
      --device cpu --save_preds predictions.csv

  # Then plot:
  python 5_analysis/rejection_curve.py --preds predictions.csv \\
      --output rejection_curve.pdf
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from matplotlib import pyplot as plt


def rejection_curve(mos: np.ndarray, pred: np.ndarray,
                    n_points: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Return (rejection_fractions, accuracies) for one model.

    Pairs are rejected in order of increasing |mos − 0.5| (least certain first).
    """
    certainty = np.abs(mos - 0.5)
    order = np.argsort(certainty)          # most uncertain first
    mos_sorted  = mos[order]
    pred_sorted = pred[order]

    thresholds = np.linspace(0, 1, n_points, endpoint=False)
    fracs, accs = [], []
    for frac in thresholds:
        n_keep = max(1, int(round(len(mos) * (1 - frac))))
        mos_keep  = mos_sorted[-n_keep:]
        pred_keep = pred_sorted[-n_keep:]
        acc = np.mean((pred_keep > 0.5) == (mos_keep > 0.5))
        fracs.append(frac)
        accs.append(acc)
    return np.array(fracs), np.array(accs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--preds', type=Path, required=True,
                        help='Predictions CSV from run_all.py --save_preds')
    parser.add_argument('--models', nargs='+', default=None,
                        help='Model column names to plot (default: all model columns)')
    parser.add_argument('--max_rejection', type=float, default=0.6,
                        help='Maximum rejection fraction on x-axis (default: 0.6)')
    parser.add_argument('--n_points', type=int, default=100,
                        help='Number of x-axis points (default: 100)')
    parser.add_argument('--output', type=Path, default=Path('rejection_curve.pdf'))
    parser.add_argument('--dpi', type=int, default=200)
    args = parser.parse_args()

    df = pd.read_csv(args.preds)
    mos = df['mos'].to_numpy()

    fixed_cols = {'name', 'left', 'right', 'mos'}
    model_cols = [c for c in df.columns if c not in fixed_cols]
    if args.models:
        missing = set(args.models) - set(model_cols)
        if missing:
            raise SystemExit(f'Columns not found in predictions CSV: {missing}')
        model_cols = args.models

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=args.dpi)

    for col in model_cols:
        pred = df[col].to_numpy()
        fracs, accs = rejection_curve(mos, pred, n_points=args.n_points)
        mask = fracs <= args.max_rejection
        label = col.replace('_', ' ')
        ax.plot(fracs[mask] * 100, accs[mask] * 100, label=label, linewidth=1.4)

    # Annotate certainty distribution on secondary x-axis ticks
    certainty = np.abs(mos - 0.5)
    order = np.argsort(certainty)
    n = len(mos)
    tick_fracs = np.arange(0, args.max_rejection + 0.01, 0.1)
    sec_labels = []
    for f in tick_fracs:
        n_keep = max(1, int(round(n * (1 - f))))
        thresh = certainty[order[-n_keep]]
        sec_labels.append(f'{thresh:.2f}')

    ax.set_xlabel('Rejected fraction, %')
    ax.set_ylabel('Accuracy, %')
    ax.set_xlim(0, args.max_rejection * 100)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)

    # Secondary x-axis showing PMOS certainty threshold
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks([f * 100 for f in tick_fracs])
    ax2.set_xticklabels(sec_labels, fontsize=7)
    ax2.set_xlabel('|PMOS − 0.5| threshold')

    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved → {args.output}')
