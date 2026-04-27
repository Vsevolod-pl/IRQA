#!/usr/bin/env python
"""
Compute mean win rate for each rendering style across all annotated scenes.

Win rate is in [-1, 1]: +1 means always preferred, -1 means always rejected.
Reads one or more Toloka-format TSV result files.
"""

import argparse
import pandas as pd
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import load_votes


def mean_winrate(tsv_paths: list[Path]) -> dict:
    batch_votes = []
    for p in tsv_paths:
        frame = pd.read_csv(p, sep='\t')
        batch_votes.append(load_votes(frame))

    pair_win_cnt: dict = {}
    pair_win_sum: dict = {}
    for batch in batch_votes:
        for name in batch:
            for pair in batch[name]:
                winrate = batch[name][pair].get('LEFT', 0) - batch[name][pair].get('RIGHT', 0)
                pair_sum = sum(batch[name][pair].values())
                ordered = tuple(sorted(pair))
                if pair != ordered:
                    winrate *= -1
                pair_win_cnt[ordered] = pair_win_cnt.get(ordered, 0) + winrate / pair_sum
                pair_win_sum[ordered] = pair_win_sum.get(ordered, 0) + 1

    for pair in pair_win_cnt:
        pair_win_cnt[pair] /= pair_win_sum[pair]

    styles = set(s for p in pair_win_cnt for s in p)
    N = len(styles)
    ranks: dict = {}
    for (st1, st2), wr in pair_win_cnt.items():
        ranks[st1] = ranks.get(st1, 0.0) + wr / (N - 1)
        ranks[st2] = ranks.get(st2, 0.0) - wr / (N - 1)
    return ranks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--markups', type=Path, nargs='+', required=True,
                        help='Annotation result TSV files')
    args = parser.parse_args()

    ranks = mean_winrate(args.markups)
    print('\nMean win rate per style (higher = more preferred):')
    for style, wr in sorted(ranks.items(), key=lambda kv: -kv[1]):
        print(f'  {style:<20}  {wr:+.4f}')
