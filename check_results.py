#!/usr/bin/env python3
"""Compare run_all.py output against expected paper results.

Usage:
    python check_results.py --results results.csv --expected expected_results.json [--tol 0.01]

results.csv: CSV saved by run_all.py --output (columns: model, Accuracy, Spearman, Kendall, Top 1 accuracy)
expected_results.json: expected_results.json in this directory
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd


METRIC_MAP = {
    'Accuracy':      'accuracy',
    'Spearman':      'spearman',
    'Kendall':       'kendall',
    'Top 1 accuracy': 'top1',
}


def load_results(path: Path) -> dict:
    """Load results CSV → {model_name: {metric: value}}."""
    df = pd.read_csv(path, index_col=0)
    out = {}
    for model, row in df.iterrows():
        out[model] = {}
        for csv_col, key in METRIC_MAP.items():
            if csv_col in row:
                out[model][key] = float(row[csv_col])
    return out


def load_expected(path: Path) -> dict:
    """Load expected_results.json → flat {model_name: {metric: value}}."""
    with open(path) as f:
        raw = json.load(f)

    expected = {}
    for table_name, entries in raw.items():
        if table_name.startswith('_'):
            continue
        if not isinstance(entries, dict):
            continue
        if table_name == 'Table 1: Main benchmark — all models':
            for model, vals in entries.items():
                if not isinstance(vals, dict):
                    continue
                expected[model] = {k: v for k, v in vals.items() if not k.startswith('_')}
    return expected


def check(results: dict, expected: dict, tol: float) -> bool:
    metrics = list(METRIC_MAP.values())
    header = f"{'Model':<40} {'Metric':<10} {'Got':>6} {'Exp':>6} {'Diff':>7} Status"
    print(header)
    print('-' * len(header))

    all_pass = True
    for model, exp_vals in sorted(expected.items()):
        if model not in results:
            print(f"{'  ' + model:<40} {'—':10} {'—':>6} {'—':>6} {'—':>7}  ⚠️  NOT IN RESULTS")
            all_pass = False
            continue
        got_vals = results[model]
        for metric in metrics:
            if metric not in exp_vals:
                continue
            exp_v = exp_vals[metric]
            if metric not in got_vals:
                print(f"{'  ' + model:<40} {metric:<10} {'—':>6} {exp_v:>6.3f} {'—':>7}  ⚠️  MISSING METRIC")
                all_pass = False
                continue
            got_v = got_vals[metric]
            diff = got_v - exp_v
            ok = abs(diff) <= tol
            status = '✅' if ok else '⚠️ '
            if not ok:
                all_pass = False
            print(f"{'  ' + model:<40} {metric:<10} {got_v:>6.3f} {exp_v:>6.3f} {diff:>+7.3f}  {status}")

    print()
    if all_pass:
        print(f'PASS — all values within ±{tol}')
    else:
        print(f'FAIL — some values exceed ±{tol}')
    return all_pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compare run_all.py output to paper expected values')
    parser.add_argument('--results',  type=Path, required=True,
                        help='CSV output from run_all.py --output')
    parser.add_argument('--expected', type=Path,
                        default=Path(__file__).parent / 'expected_results.json',
                        help='expected_results.json (default: same directory)')
    parser.add_argument('--tol', type=float, default=0.01,
                        help='Maximum allowed absolute deviation (default: 0.01)')
    args = parser.parse_args()

    results  = load_results(args.results)
    expected = load_expected(args.expected)

    ok = check(results, expected, args.tol)
    sys.exit(0 if ok else 1)
