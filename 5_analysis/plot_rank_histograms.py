#!/usr/bin/env python
"""
Visualize rank distributions from single-parameter slider experiments.

For each experiment TSV (e.g. contrast, exposure, saturation, temperature),
produces a 2D histogram: rows = style values, columns = rank positions.
Each cell shows how often a given style value ended up at each rank position.

Expected TSV columns: INPUT:image_left, INPUT:image_right,
                      OUTPUT:result, GOLDEN:result
Style value is extracted from the second-to-last path component of the image URL.

Usage example (one experiment):
  python plot_rank_histograms.py --markups Contrast_Exp/Contrast_full.tsv \
                                 --output_dir histograms/

Usage example (multiple experiments):
  python plot_rank_histograms.py \
    --markups Contrast_Exp/Contrast_full.tsv \
             Exposure_Exp/Exposure_full.tsv \
    --labels Contrast Exposure \
    --output_dir histograms/
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable


def count_votes(data, win=1, draw=0, defeat=0):
    """Tally wins/losses per (image, style) from a Toloka-format TSV."""
    valid_results = {'LEFT', 'BOTH', 'RIGHT'}
    counts = defaultdict(lambda: defaultdict(int))

    for _, row in data.iterrows():
        if row.get('OUTPUT:result') not in valid_results:
            continue
        if row.get('GOLDEN:result') == 'BOTH':
            continue
        left_url = str(row['INPUT:image_left'])
        right_url = str(row['INPUT:image_right'])
        parts_l = left_url.rstrip('/').split('/')
        parts_r = right_url.rstrip('/').split('/')
        if len(parts_l) < 2 or len(parts_r) < 2:
            continue
        style_left, img_left = parts_l[-2], parts_l[-1]
        style_right, img_right = parts_r[-2], parts_r[-1]
        if img_left != img_right:
            continue
        result = row['OUTPUT:result']
        if result == 'LEFT':
            counts[img_left][style_left] += win
            counts[img_left][style_right] += defeat
        elif result == 'RIGHT':
            counts[img_left][style_left] += defeat
            counts[img_left][style_right] += win
        elif result == 'BOTH':
            counts[img_left][style_left] += draw
            counts[img_left][style_right] += draw

    return {img: dict(styles) for img, styles in counts.items()}


def build_rank_histogram(counts):
    """
    For each style value, count how often it ends up at each rank position.
    Returns (style_order dict, n_styles).
    """
    if not counts:
        return {}, 0
    n_styles = len(next(iter(counts.values())))
    style_order = defaultdict(lambda: [0] * n_styles)

    for img, styles in counts.items():
        ranked = sorted(styles, key=lambda s: -styles[s])
        for rank, style in enumerate(ranked):
            style_order[style][rank] += 1

    return dict(style_order), n_styles


def compare_style(s):
    """Sort key: 'original' → 0, '+N'/'N' → float."""
    if s == 'original':
        return 0.0
    sign = 1 if '+' in s else -1
    val = s.replace('+', '').replace('-', '')
    try:
        return sign * float(val)
    except ValueError:
        return 0.0


def plot_2d_hist(style_order, n_styles, title, out_path, dpi=300):
    styles_sorted = sorted(style_order, key=compare_style)
    hist = np.array([style_order[s] for s in styles_sorted], dtype=float)

    fig, ax = plt.subplots(figsize=(8, max(4, len(styles_sorted) * 0.5)), dpi=dpi)
    divider = make_axes_locatable(ax)
    im = ax.imshow(hist, aspect='auto', vmin=0)
    cax = divider.append_axes('right', size='5%', pad=0.05)
    fig.colorbar(im, cax=cax)
    ax.set_title(title)
    ax.set_xlabel('Rank position (0 = best)')
    ax.set_yticks(range(len(styles_sorted)))
    ax.set_yticklabels(styles_sorted)
    # Annotate cells with fraction
    total_imgs = hist.sum(axis=1, keepdims=True)
    total_imgs[total_imgs == 0] = 1
    for i in range(hist.shape[0]):
        for j in range(hist.shape[1]):
            ax.text(j, i, f'{hist[i, j] / total_imgs[i, 0]:.2f}',
                    ha='center', va='center', fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved → {out_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--markups', type=Path, nargs='+', required=True,
                        help='Annotation TSV files (one per experiment)')
    parser.add_argument('--labels', type=str, nargs='*', default=None,
                        help='Human-readable labels for each TSV (same order)')
    parser.add_argument('--output_dir', type=Path, default=Path('.'),
                        help='Directory for output PDFs (default: .)')
    parser.add_argument('--dpi', type=int, default=300)
    args = parser.parse_args()

    labels = args.labels or [p.stem for p in args.markups]
    if len(labels) != len(args.markups):
        raise ValueError('--labels must have the same length as --markups')

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for tsv_path, label in zip(args.markups, labels):
        print(f'\nProcessing: {tsv_path} ({label})')
        data = pd.read_csv(tsv_path, sep='\t')
        counts = count_votes(data, win=1, draw=0, defeat=0)
        style_order, n_styles = build_rank_histogram(counts)
        print(f'  Styles: {sorted(style_order.keys(), key=compare_style)}')
        out = args.output_dir / f'rank_histogram_{label}.pdf'
        plot_2d_hist(style_order, n_styles, f'Rank histogram — {label}', out, args.dpi)
