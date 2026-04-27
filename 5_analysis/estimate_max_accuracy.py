#!/usr/bin/env python
"""
Estimate the maximum achievable pairwise accuracy given annotation noise.

Treats the majority vote across all annotators as ground truth, then bootstraps
by sampling a subset of annotators and measuring how often they agree with the
majority. The resulting distribution approximates the human-level accuracy ceiling.
"""

import argparse
import math
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
from tqdm.auto import tqdm
from matplotlib import pyplot as plt


def load_pair_results(tsv_paths: list[Path]) -> dict:
    frames = [pd.read_csv(p, sep='\t') for p in tsv_paths]
    combined = pd.concat(frames, ignore_index=True)
    filtered = combined[combined['GOLDEN:result'] != 'BOTH']

    pair_results: dict = defaultdict(list)
    for _, row in tqdm(filtered.iterrows(), total=len(filtered), desc='Loading pairs'):
        if pd.isna(row.get('INPUT:image_left')) or pd.isna(row.get('INPUT:image_right')):
            continue
        key = (row['INPUT:image_left'], row['INPUT:image_right'])
        pair_results[key].append(row['OUTPUT:result'])

    # Remove NaN keys
    return {k: v for k, v in pair_results.items()
            if not (isinstance(k[0], float) and math.isnan(k[0]))}


def compute_scores(pair_results: dict, n_votes: int = 25) -> dict:
    scores = {}
    for k, v in pair_results.items():
        left = sum(1 for x in v if x == 'LEFT')
        right = sum(1 for x in v if x == 'RIGHT')
        both = sum(1 for x in v if x == 'BOTH')
        scores[k] = (left - right + (both % 2)) / max(n_votes, len(v))
    return scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--markups', type=Path, nargs='+', required=True,
                        help='Annotation result TSV files')
    parser.add_argument('--n_bootstrap', type=int, default=1000)
    parser.add_argument('--sample_size', type=int, default=25,
                        help='Votes per pair in each bootstrap sample')
    parser.add_argument('--output_dir', type=Path, default=Path('.'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    import random
    random.seed(args.seed)

    pair_results = load_pair_results(args.markups)
    gt_scores = compute_scores(pair_results, args.sample_size)

    accuracies = []
    for _ in tqdm(range(args.n_bootstrap), desc='Bootstrapping'):
        boot = {}
        for k, v in pair_results.items():
            sampled = random.choices(v, k=args.sample_size)
            left = sum(1 for x in sampled if x == 'LEFT')
            right = sum(1 for x in sampled if x == 'RIGHT')
            both = sum(1 for x in sampled if x == 'BOTH')
            boot[k] = (left - right + (both % 2)) / args.sample_size

        y_true = np.array([np.sign(gt_scores[k]) for k in gt_scores])
        y_pred = np.array([np.sign(boot[k]) for k in gt_scores])
        accuracies.append(np.mean(y_true == y_pred))

    acc = np.array(accuracies)
    ci_low, ci_high = np.percentile(acc, [2.5, 97.5])

    print(f'\nMaximum achievable accuracy estimate:')
    print(f'  Mean:    {acc.mean():.4f}')
    print(f'  Median:  {np.median(acc):.4f}')
    print(f'  95% CI:  [{ci_low:.4f}, {ci_high:.4f}]')

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.hist(acc, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
    ax.axvline(acc.mean(), color='red', linestyle='--', label=f'Mean: {acc.mean():.3f}')
    ax.axvspan(ci_low, ci_high, color='orange', alpha=0.2,
               label=f'95% CI: [{ci_low:.3f}, {ci_high:.3f}]')
    ax.set_xlabel('Accuracy')
    ax.set_ylabel('Frequency')
    ax.set_title('Bootstrapped maximum accuracy')
    ax.legend()
    fig.tight_layout()
    out = args.output_dir / 'max_accuracy.pdf'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print(f'Plot saved to {out}')
