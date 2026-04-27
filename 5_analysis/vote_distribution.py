#!/usr/bin/env python
"""
Plot the distribution of raw vote differences and processed DMOS (MOS) scores
from crowdsourced pairwise annotation results.

Saves two plots: raw vote histogram and processed MOS histogram.
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from matplotlib import pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import load_votes


def collect_distributions(tsv_paths: list[Path]):
    batch_votes = []
    for p in tsv_paths:
        frame = pd.read_csv(p, sep='\t')
        batch_votes.append(load_votes(frame))

    vote_diffs, both_counts, total_counts = [], [], []
    for batch in batch_votes:
        for name in batch:
            for pair in batch[name]:
                left = batch[name][pair].get('LEFT', 0)
                right = batch[name][pair].get('RIGHT', 0)
                both = batch[name][pair].get('BOTH', 0)
                vote_diffs.append(left - right)
                both_counts.append(both)
                total_counts.append(left + right + both)

    return (np.array(vote_diffs), np.array(both_counts), np.array(total_counts))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--markups', type=Path, nargs='+', required=True,
                        help='Annotation result TSV files')
    parser.add_argument('--output_dir', type=Path, default=Path('.'),
                        help='Directory to save plots (default: current directory)')
    parser.add_argument('--dpi', type=int, default=150)
    args = parser.parse_args()

    diffs, boths, totals = collect_distributions(args.markups)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Raw vote difference
    fig, ax = plt.subplots(figsize=(7, 4), dpi=args.dpi)
    ax.hist(diffs, bins=50)
    ax.set_xlabel('Vote difference (LEFT − RIGHT)')
    ax.set_ylabel('Count')
    ax.set_title('Raw vote difference distribution')
    fig.tight_layout()
    fig.savefig(args.output_dir / 'vote_diff_distribution.pdf', bbox_inches='tight')
    plt.close(fig)

    # Processed MOS
    flip = np.random.default_rng(42).integers(0, 2, diffs.shape) * 2 - 1
    mos = 0.5 + 0.5 * (diffs * flip + boths % 2) / np.maximum(totals, 1)

    vals, counts = np.unique(np.round(mos, 3), return_counts=True)
    fig, ax = plt.subplots(figsize=(7, 4), dpi=args.dpi)
    ax.bar(vals, counts, width=0.03)
    ax.set_xlabel('Processed DMOS')
    ax.set_ylabel('Count')
    ax.set_title('MOS distribution')
    fig.tight_layout()
    fig.savefig(args.output_dir / 'mos_distribution.pdf', bbox_inches='tight')
    plt.close(fig)

    print(f'Saved plots to {args.output_dir}')
    print(f'  Total pairs: {len(diffs)}')
    print(f'  Mean vote diff: {diffs.mean():.2f}  std: {diffs.std():.2f}')
    print(f'  MOS range: [{mos.min():.3f}, {mos.max():.3f}]')
