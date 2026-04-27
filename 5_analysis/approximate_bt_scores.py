#!/usr/bin/env python
"""
Compute Bradley-Terry absolute quality scores for each rendering style
per scene from pairwise crowdsourced votes.

BT scores are recovered by least-squares fitting to the log-odds of pairwise
MOS values. Scores are relative within each scene (min-normalised to 0).

Output: JSON with structure {scene_name: {style_name: bt_score, ...}, ...}
"""

import sys
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import load_votes, bt_scores, preprocess_frame


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--markup', type=Path, required=True,
                        help='Processed CSV file (output of calculate_features.py)')
    parser.add_argument('--output', type=Path, required=True,
                        help='Output JSON file')
    args = parser.parse_args()

    data = pd.read_csv(args.markup)
    gt = data.mos.to_numpy()

    scene_bt, _ = bt_scores(gt, gt, data)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(scene_bt, f, indent=2)

    all_scores = [score for scene in scene_bt.values() for score in scene.values()]
    print(f'Computed BT scores for {len(scene_bt)} scenes, '
          f'{len(all_scores)} style entries')
    print(f'Score range: [{min(all_scores):.3f}, {max(all_scores):.3f}]')
    print(f'Saved to {args.output}')

    print('\nGlobal mean BT score per style:')
    style_scores: dict = {}
    for scene in scene_bt:
        for style, score in scene_bt[scene].items():
            style_scores.setdefault(style, []).append(score)
    for style, scores in sorted(style_scores.items()):
        print(f'  {style:<20}  {np.mean(scores):.4f} ± {np.std(scores):.4f}')
