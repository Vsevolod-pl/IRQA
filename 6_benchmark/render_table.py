#!/usr/bin/env python
"""
Aggregate per-dataset JSON result files (produced by predict_scores.py) into a
single CSV table with one row per dataset and one column per metric.

The reported value is the mean of |Pearson|, |Spearman|, |Kendall|.

Usage:
  python render_table.py --json_dir ./results/ --output correlations.csv
  python render_table.py --json_dir ./results/ --metric spearman
"""
import argparse
import json
import pandas as pd
from pathlib import Path


def parse_results(json_files: list[Path], metric: str) -> pd.DataFrame:
    rows = []
    for jp in sorted(json_files):
        with open(jp) as f:
            data = json.load(f)
        row = {'Dataset': jp.stem}
        for method, entry in data.items():
            corr = entry.get('correlations')
            if corr is None:
                row[method] = None
            elif metric == 'mean':
                row[method] = (abs(corr['pearson']) +
                               abs(corr['spearman']) +
                               abs(corr['kendall'])) / 3
            else:
                row[method] = corr.get(metric)
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--json_dir', type=Path, default=Path('.'),
                        help='Directory containing per-dataset .json files')
    parser.add_argument('--output', type=Path, default=Path('correlations.csv'))
    parser.add_argument('--metric', default='mean',
                        choices=['mean', 'pearson', 'spearman', 'kendall'],
                        help='Which correlation to report (default: mean of all three)')
    args = parser.parse_args()

    json_files = list(args.json_dir.glob('*.json'))
    if not json_files:
        raise SystemExit(f'No .json files found in {args.json_dir}')

    df = parse_results(json_files, args.metric)
    df.to_csv(args.output, index=False)
    print(df.to_string(index=False))
    print(f'\nSaved → {args.output}')
