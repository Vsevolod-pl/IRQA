#!/usr/bin/env python
"""
Analyze how frequently each Lightroom XMP slider is changed from its default
value across all expert-rendered styles (A–E) in the Adobe FiveK dataset.

Requires the adobe5k_metadata/ directory: a tree of JSON files with one file
per (scene, style), each containing the parsed XMP metadata.

Outputs:
  - A horizontal bar chart (PDF) of the 19 most-changed sliders
  - A scatter plot: mean # changed params vs probability to win per expert
"""

import re
import argparse
import numpy as np
from pathlib import Path
from collections import Counter
from matplotlib import pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils import load_json


KNOWN_BAD = {'WhiteBalance', 'CameraProfile', 'Version', 'SharpenDetail',
             'ToneCurve', 'ToneCurveName', 'CameraProfileDigest', 'ColorNoiseReduction'}


def load_metadata(metadata_dir):
    """Load all XMP JSON files. Returns {scene_stem: {style: params_dict}}."""
    metas = {}
    for jp in Path(metadata_dir).rglob('*.json'):
        meta = load_json(jp)
        desc = meta['xmpmeta']['RDF']['Description']
        params = next(d for d in desc if 'AlreadyApplied' in d)
        metas.setdefault(jp.stem, {})[jp.parent.name] = params
    return metas


def find_defaults(metas, bad_params):
    """Most common value per slider across all scenes and styles."""
    usage_cnt = {}
    for scene in metas:
        for style in metas[scene]:
            for slider, val in metas[scene][style].items():
                if slider in bad_params:
                    continue
                usage_cnt.setdefault(slider, Counter())[str(val)] += 1
    defaults = {s: max(cnt, key=cnt.__getitem__) for s, cnt in usage_cnt.items()}
    # Known overrides where most-common != canonical default
    defaults['Shadows'] = '0'
    defaults['Tint'] = '0'
    return defaults, usage_cnt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata_dir', type=Path, required=True,
                        help='Root directory of adobe5k_metadata/ JSON files')
    parser.add_argument('--output_dir', type=Path, default=Path('.'))
    parser.add_argument('--top_n', type=int, default=19,
                        help='Number of sliders to show in the chart (default: 19)')
    parser.add_argument('--winrates', type=str, default=None,
                        help='Optional JSON file with per-style mean win-rate dict '
                             '{style_name: winrate} for the scatter plot')
    parser.add_argument('--dpi', type=int, default=300)
    args = parser.parse_args()

    print('Loading metadata ...')
    metas = load_metadata(args.metadata_dir)
    print(f'  Loaded {len(metas)} scenes')

    defaults, usage_cnt = find_defaults(metas, KNOWN_BAD)

    changes_counter = {
        slider: sum(cnt[v] for v in cnt if v != defaults[slider])
        for slider, cnt in usage_cnt.items()
    }
    sorted_sliders = sorted(changes_counter, key=lambda s: -changes_counter[s])

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # --- Bar chart ---
    top = sorted_sliders[:args.top_n][::-1]
    captions = [' '.join(re.findall('[A-Z][^A-Z]*', s)) for s in top]
    max_val = max(changes_counter[s] for s in top)

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=args.dpi)
    bars = ax.barh(captions, [changes_counter[s] for s in top], color='tab:red')
    ax.bar_label(bars, [f' {changes_counter[s]:,}' for s in top])
    ax.set_xlim(0, max_val * 1.15)
    ax.set_xlabel('Times changed from default')
    fig.tight_layout()
    out = args.output_dir / 'sliders_usage.pdf'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved → {out}')

    # Print table
    print('\nSlider usage (top 30):')
    for s in sorted_sliders[:30]:
        print(f'  {s:<40} {changes_counter[s]:>6,}')

    # --- Scatter: edits vs win rate ---
    if args.winrates:
        import json
        with open(args.winrates) as f:
            winrate_dict = json.load(f)

        styles = [s for s in metas[next(iter(metas))] if s != 'original']
        cnt_per_style = {st: Counter() for st in styles}
        for scene in metas:
            for style in styles:
                if style not in metas[scene]:
                    continue
                for slider, val in metas[scene][style].items():
                    if slider in defaults and str(val) != defaults[slider]:
                        cnt_per_style[style][scene] += 1

        mean_edits = {st: np.mean(list(cnt_per_style[st].values())) for st in styles}
        std_edits = {st: np.std(list(cnt_per_style[st].values())) for st in styles}

        fig, ax = plt.subplots(figsize=(6, 5), dpi=args.dpi)
        for st in styles:
            if st not in winrate_dict:
                continue
            label = st.replace('tiff16_', '').upper()
            x, y = mean_edits[st], winrate_dict[st]
            ax.errorbar(x, y, xerr=std_edits[st], fmt='o', color='steelblue',
                        ecolor='gray', capsize=4)
            ax.annotate(label, (x, y), textcoords='offset points',
                        xytext=(8, 4), fontsize=11,
                        bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='gray', alpha=0.7))
        ax.set_xlabel('Mean # of changed parameters')
        ax.set_ylabel('Probability to win')
        ax.grid(True)
        fig.tight_layout()
        out = args.output_dir / 'edits_vs_winrate.pdf'
        fig.savefig(out, bbox_inches='tight')
        plt.close(fig)
        print(f'Saved → {out}')
