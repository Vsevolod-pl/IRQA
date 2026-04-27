#!/usr/bin/env python
"""
Estimate inter-annotator agreement via bootstrapping.

For each annotated pair, we have multiple individual votes. We bootstrap by
randomly sampling one vote per annotator per pair and computing the BT-Spearman
correlation of the bootstrapped MOS with the full-data MOS. The distribution of
this metric across many bootstrap resamples gives an upper bound on how well any
predictor can do (human-level ceiling).

Saves a histogram plot and prints summary statistics.
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm.auto import trange
from matplotlib import pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import load_votes, eval_metrics


def build_votes_matrix(batch_votes: list[dict]):
    """Stack all per-pair vote sequences into a matrix (n_pairs × max_votes)."""
    vote_encoding = {'LEFT': -1, 'RIGHT': 0, 'BOTH': 1}
    rows, meta = [], {'name': [], 'left': [], 'right': []}

    for batch in batch_votes:
        for scene in batch:
            for pair in batch[scene]:
                pair_votes = []
                for label, cnt in batch[scene][pair].items():
                    pair_votes += [vote_encoding.get(label, 0)] * cnt
                rows.append(pair_votes)
                meta['name'].append(scene)
                meta['left'].append(pair[0])
                meta['right'].append(pair[1])

    max_len = max(len(r) for r in rows)
    matrix = np.zeros((len(rows), max_len))
    for i, row in enumerate(rows):
        matrix[i, :len(row)] = row

    return matrix, pd.DataFrame(meta)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--markups', type=Path, nargs='+', required=True,
                        help='Annotation result TSV files')
    parser.add_argument('--n_repeats', type=int, default=1000,
                        help='Bootstrap iterations (default: 1000)')
    parser.add_argument('--output_dir', type=Path, default=Path('.'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    batch_votes = [load_votes(pd.read_csv(p, sep='\t')) for p in args.markups]
    votes, frame = build_votes_matrix(batch_votes)

    gt = votes.mean(axis=1) / 2 + 0.5

    correlations = []
    for _ in trange(args.n_repeats, desc='Bootstrapping'):
        col_idx = rng.integers(0, votes.shape[1], size=votes.shape)
        row_idx = np.arange(votes.shape[0])[:, None]
        sampled = votes[row_idx, col_idx]
        pred = sampled.mean(axis=1) / 2 + 0.5
        correlations.append(eval_metrics(gt, pred, data_test=frame)['BT Spearman per scene'])

    data = np.array(correlations)
    mean, median = data.mean(), np.median(data)
    ci_low, ci_high = np.percentile(data, [2.5, 97.5])
    p25, p75 = np.percentile(data, [25, 75])

    print(f'\nBootstrapped BT-Spearman (human ceiling):')
    print(f'  Mean:    {mean:.4f}')
    print(f'  Median:  {median:.4f}')
    print(f'  25–75%:  [{p25:.4f}, {p75:.4f}]')
    print(f'  95% CI:  [{ci_low:.4f}, {ci_high:.4f}]')

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.hist(data, bins=50, color='lightblue', edgecolor='black', alpha=0.7)
    ax.axvline(mean, color='red', linestyle='--', label=f'Mean: {mean:.3f}')
    ax.axvline(median, color='green', linestyle='--', label=f'Median: {median:.3f}')
    ax.axvline(p75, color='purple', linestyle='--', label=f'75%: {p75:.3f}')
    ax.axvline(p25, color='purple', linestyle='--', label=f'25%: {p25:.3f}')
    ax.axvspan(ci_low, ci_high, color='orange', alpha=0.2,
               label=f'95% CI: [{ci_low:.3f}, {ci_high:.3f}]')
    ax.set_xlabel('BT-Spearman correlation')
    ax.set_ylabel('Frequency')
    ax.set_title('Bootstrapped inter-annotator agreement')
    ax.legend(loc='upper left')
    fig.tight_layout()
    out = args.output_dir / 'bootstrapped_agreement.pdf'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print(f'Plot saved to {out}')
