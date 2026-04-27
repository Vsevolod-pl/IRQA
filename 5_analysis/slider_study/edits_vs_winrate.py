#!/usr/bin/env python
"""
Correlate the number of Lightroom slider edits with the win rate of each
expert-rendered style.

For each scene and style, counts how many sliders differ from the most common
value across all experts. Computes the per-style mean edit count and correlates
it with the probability to win a pairwise comparison.

Outputs:
  - A scatter plot: mean # changed parameters vs probability to win (per expert)
  - A table printed to stdout
  - Optional: per-image scatter (number of edits vs win rate)

Requires:
  - adobe5k_metadata/ — XMP JSON files (one per scene per style)
  - Annotation TSV files (Result_batch_*.tsv)
"""

import sys
import argparse
import numpy as np
import pandas as pd
import scipy.stats as stats
from pathlib import Path
from collections import Counter
from tqdm.auto import tqdm
from matplotlib import pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils import load_json, load_votes


KNOWN_BAD = {'WhiteBalance', 'CameraProfile', 'Version', 'SharpenDetail',
             'ToneCurve', 'ToneCurveName', 'CameraProfileDigest', 'ColorNoiseReduction'}


def load_metadata(metadata_dir):
    metas = {}
    for jp in tqdm(list(Path(metadata_dir).rglob('*.json')), desc='Loading metadata'):
        meta = load_json(jp)
        desc = meta['xmpmeta']['RDF']['Description']
        params = next(d for d in desc if 'AlreadyApplied' in d)
        metas.setdefault(jp.stem, {})[jp.parent.name] = params
    return metas


def find_defaults(metas):
    usage = {}
    for scene in metas:
        for style in metas[scene]:
            for slider, val in metas[scene][style].items():
                if slider in KNOWN_BAD:
                    continue
                usage.setdefault(slider, Counter())[str(val)] += 1
    defaults = {s: max(cnt, key=cnt.__getitem__) for s, cnt in usage.items()}
    defaults['Shadows'] = '0'
    defaults['Tint'] = '0'
    return defaults


def count_changes(scene_params, defaults):
    return sum(1 for s, v in scene_params.items()
               if s in defaults and str(v) != defaults[s])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--markups', type=Path, nargs='+', required=True,
                        help='Annotation result TSV files')
    parser.add_argument('--metadata_dir', type=Path, required=True,
                        help='Root directory of adobe5k_metadata/ JSON files')
    parser.add_argument('--output_dir', type=Path, default=Path('.'))
    parser.add_argument('--dpi', type=int, default=300)
    args = parser.parse_args()

    metas = load_metadata(args.metadata_dir)
    defaults = find_defaults(metas)

    # Load all votes
    all_votes = {}
    for p in tqdm(args.markups, desc='Loading annotations'):
        load_votes(pd.read_csv(p, sep='\t'), all_votes)
    # Strip path prefix from keys if present
    all_votes = {Path(k).stem if '/' in k else k: v for k, v in all_votes.items()}

    # Compute per-scene per-style win rate
    ranks = {scene: {} for scene in all_votes}
    for scene in all_votes:
        for st1, st2 in all_votes[scene]:
            pair = all_votes[scene][(st1, st2)]
            left = pair.get('LEFT', 0)
            right = pair.get('RIGHT', 0)
            total = left + right + pair.get('BOTH', 0)
            if total == 0:
                continue
            wr = (left - right) / total
            ranks[scene][st1] = ranks[scene].get(st1, 0) + (wr * 0.5 + 0.5)
            ranks[scene][st2] = ranks[scene].get(st2, 0) + (-wr * 0.5 + 0.5)

    # Collect per-image per-style (edit_count, win_rate) pairs
    all_edits, all_wins = [], []
    edits_by_style, wins_by_style = {}, {}
    for scene in all_votes:
        stem = Path(scene).stem if '.' in scene else scene
        if stem not in metas:
            continue
        for style in ranks[scene]:
            if style == 'original' or style not in metas.get(stem, {}):
                continue
            n_edits = count_changes(metas[stem][style], defaults)
            win = ranks[scene][style]
            all_edits.append(n_edits)
            all_wins.append(win)
            edits_by_style.setdefault(style, []).append(n_edits)
            wins_by_style.setdefault(style, []).append(win)

    rho = stats.spearmanr(all_edits, all_wins).statistic
    print(f'\nSpearman correlation (edits vs win rate): {rho:.4f}')

    # Per-style summary
    styles = sorted(edits_by_style)
    print('\nPer-style summary:')
    print(f'  {"Style":<20} {"Mean edits":>12} {"Std edits":>10} {"Mean win rate":>14}')
    for st in styles:
        label = st.replace('tiff16_', 'Expert ').replace('original', 'Original')
        me = np.mean(edits_by_style[st])
        se = np.std(edits_by_style[st])
        mw = np.mean(wins_by_style[st])
        print(f'  {label:<20} {me:>12.2f} {se:>10.2f} {mw:>14.4f}')

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Per-image scatter
    fig, ax = plt.subplots(figsize=(7, 5), dpi=args.dpi)
    ax.set_title(f'Spearman ρ = {rho:.4f}')
    ax.set_xlabel('Number of slider changes')
    ax.set_ylabel('Win rate')
    ax.scatter(all_edits, all_wins, s=8, alpha=0.05)
    fig.tight_layout()
    out = args.output_dir / 'edits_vs_winrate_per_image.pdf'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved → {out}')

    # Per-style scatter with error bars
    mean_edits = [np.mean(edits_by_style[st]) for st in styles]
    std_edits = [np.std(edits_by_style[st]) for st in styles]
    mean_wins = [np.mean(wins_by_style[st]) for st in styles]

    fig, ax = plt.subplots(figsize=(6, 5), dpi=args.dpi)
    ax.errorbar(mean_edits, mean_wins, xerr=std_edits, fmt='o',
                color='steelblue', ecolor='gray', capsize=4)
    for i, st in enumerate(styles):
        label = st.replace('tiff16_', '').upper()
        ax.annotate(label, (mean_edits[i], mean_wins[i]),
                    textcoords='offset points', xytext=(8, 4), fontsize=11,
                    bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='gray', alpha=0.7))
    ax.set_xlabel('Mean # of changed parameters')
    ax.set_ylabel('Probability to win')
    ax.grid(True)
    fig.tight_layout()
    out = args.output_dir / 'edits_vs_winrate_per_style.pdf'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved → {out}')
