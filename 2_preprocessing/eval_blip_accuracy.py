#!/usr/bin/env python
"""
Evaluate BLIP VQA tagging accuracy against a manually reviewed gold standard
(Supplementary Table 1 in the paper).

For each content category the script reports:
  Accuracy, Precision, Recall, F1

If two independent human annotators are supplied via --annotator1 / --annotator2,
the script also reports their inter-annotator agreement on the same test scenes
as a human-level performance ceiling.

Expected JSON format (same as blip_tagging.py output):
  {filename: {category: "yes" | "no"}}

Example
-------
python 2_preprocessing/eval_blip_accuracy.py \\
  --blip        blip_tags.json \\
  --gold        reviewed_test_set.json \\
  --annotator1  handlabeled1.json \\
  --annotator2  handlabeled2.json \\
  --output_dir  figures/
"""

import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from matplotlib import pyplot as plt


# ── helpers ──────────────────────────────────────────────────────────────────

def load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def binary_metrics(pred: dict, gold: dict, scenes: list, categories: list) -> pd.DataFrame:
    """Return a DataFrame (rows=categories, cols=[accuracy, precision, recall, f1, support])."""
    rows = []
    for cat in categories:
        tp = fp = tn = fn = 0
        for scene in scenes:
            g = gold[scene].get(cat, 'no') == 'yes'
            p = pred[scene].get(cat, 'no') == 'yes'
            if g and p:     tp += 1
            elif not g and p: fp += 1
            elif not g and not p: tn += 1
            else:            fn += 1

        acc  = (tp + tn) / len(scenes)
        prec = tp / (tp + fp) if (tp + fp) else float('nan')
        rec  = tp / (tp + fn) if (tp + fn) else float('nan')
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else float('nan')
        rows.append({
            'category':  cat,
            'accuracy':  acc,
            'precision': prec,
            'recall':    rec,
            'f1':        f1,
            'support':   tp + fn,
        })
    return pd.DataFrame(rows).set_index('category')


def macro_row(df: pd.DataFrame) -> pd.Series:
    return df[['accuracy', 'precision', 'recall', 'f1']].mean().rename('macro avg')


# ── plotting ─────────────────────────────────────────────────────────────────

def render_table(blip_df: pd.DataFrame, human_df: pd.DataFrame | None,
                 output_dir: Path, dpi: int) -> None:
    categories = blip_df.index.tolist()
    n_cats = len(categories)
    metrics = ['accuracy', 'precision', 'recall', 'f1']

    blip_macro = macro_row(blip_df)
    rows_blip  = [blip_df.loc[cat] for cat in categories] + [blip_macro]
    row_labels = categories + ['**macro avg**']

    if human_df is not None:
        human_macro = macro_row(human_df)
        rows_human  = [human_df.loc[cat] for cat in categories] + [human_macro]
        col_headers = ['Category', 'BLIP Acc', 'BLIP Prec', 'BLIP Rec', 'BLIP F1',
                       'Human Acc', 'Human Prec', 'Human Rec', 'Human F1']
        data = [[lbl]
                + [f'{rb[m]:.3f}' for m in metrics]
                + [f'{rh[m]:.3f}' for m in metrics]
                for lbl, rb, rh in zip(row_labels, rows_blip, rows_human)]
    else:
        col_headers = ['Category', 'Accuracy', 'Precision', 'Recall', 'F1']
        data = [[lbl] + [f'{rb[m]:.3f}' for m in metrics]
                for lbl, rb in zip(row_labels, rows_blip)]

    fig_h = max(4, 0.4 * (n_cats + 2) + 1)
    fig, ax = plt.subplots(figsize=(len(col_headers) * 1.35, fig_h))
    ax.axis('off')

    tbl = ax.table(
        cellText=data,
        colLabels=col_headers,
        cellLoc='center',
        loc='center',
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.4)

    # Highlight header and macro row
    n_cols = len(col_headers)
    for col in range(n_cols):
        tbl[(0, col)].set_facecolor('#d0d8e8')
        tbl[(n_cats + 1, col)].set_facecolor('#e8e8d0')

    plt.tight_layout()
    out = output_dir / 'blip_accuracy_table.pdf'
    fig.savefig(out, bbox_inches='tight', dpi=dpi)
    plt.close(fig)
    print(f'Saved table → {out}')


# ── main ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--blip', type=Path, required=True,
                        help='BLIP tags JSON (output of blip_tagging.py)')
    parser.add_argument('--gold', type=Path, required=True,
                        help='Manually reviewed ground-truth JSON (test set)')
    parser.add_argument('--annotator1', type=Path, default=None,
                        help='(optional) First human annotator JSON — for inter-annotator ceiling')
    parser.add_argument('--annotator2', type=Path, default=None,
                        help='(optional) Second human annotator JSON — for inter-annotator ceiling')
    parser.add_argument('--output_dir', type=Path, default=Path('.'),
                        help='Directory for output files (default: .)')
    parser.add_argument('--dpi', type=int, default=150,
                        help='Figure DPI (default: 150)')
    args = parser.parse_args()

    blip  = load_json(args.blip)
    gold  = load_json(args.gold)

    scenes = sorted(set(gold.keys()) & set(blip.keys()))
    if len(scenes) == 0:
        raise ValueError('No common scenes found between --blip and --gold. '
                         'Check that filenames match.')
    print(f'Evaluating on {len(scenes)} scenes, '
          f'{len(gold) - len(scenes)} gold scenes not found in BLIP output.')

    categories = list(list(gold.values())[0].keys())
    print(f'Categories ({len(categories)}): {", ".join(categories)}\n')

    # BLIP accuracy
    blip_df = binary_metrics(blip, gold, scenes, categories)
    blip_macro = macro_row(blip_df)

    print('=== BLIP accuracy ===')
    print(blip_df[['accuracy', 'precision', 'recall', 'f1', 'support']].to_string(float_format='{:.3f}'.format))
    print()
    print(f'Macro avg  acc={blip_macro["accuracy"]:.3f}  '
          f'prec={blip_macro["precision"]:.3f}  '
          f'rec={blip_macro["recall"]:.3f}  '
          f'f1={blip_macro["f1"]:.3f}')
    print()

    # Inter-annotator agreement as ceiling
    human_df = None
    if args.annotator1 and args.annotator2:
        ann1 = load_json(args.annotator1)
        ann2 = load_json(args.annotator2)
        scenes1 = sorted(set(gold.keys()) & set(ann1.keys()) & set(ann2.keys()))

        # Treat annotator2 as "prediction" vs gold
        human_df = binary_metrics(ann2, gold, scenes1, categories)
        # Also show annotator1 vs gold
        human_df1 = binary_metrics(ann1, gold, scenes1, categories)
        human_macro  = macro_row(human_df)
        human_macro1 = macro_row(human_df1)

        # Inter-annotator: ann1 vs ann2
        iaa_df = binary_metrics(ann1, ann2, scenes1, categories)
        iaa_macro = macro_row(iaa_df)

        print('=== Annotator 2 vs gold (human ceiling) ===')
        print(human_df[['accuracy', 'precision', 'recall', 'f1']].to_string(float_format='{:.3f}'.format))
        print(f'\nMacro avg  acc={human_macro["accuracy"]:.3f}  '
              f'prec={human_macro["precision"]:.3f}  '
              f'rec={human_macro["recall"]:.3f}  '
              f'f1={human_macro["f1"]:.3f}')
        print()
        print('=== Inter-annotator agreement (annotator1 vs annotator2) ===')
        print(iaa_df[['accuracy', 'precision', 'recall', 'f1']].to_string(float_format='{:.3f}'.format))
        print(f'\nMacro avg  acc={iaa_macro["accuracy"]:.3f}  '
              f'prec={iaa_macro["precision"]:.3f}  '
              f'rec={iaa_macro["recall"]:.3f}  '
              f'f1={iaa_macro["f1"]:.3f}')
        print()

    # Save CSV
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / 'blip_accuracy.csv'
    out_df = blip_df.rename(columns={c: f'blip_{c}' for c in blip_df.columns})
    if human_df is not None:
        out_df = out_df.join(human_df.rename(columns={c: f'human_{c}' for c in human_df.columns}))
    out_df.to_csv(csv_path, float_format='%.4f')
    print(f'Saved CSV   → {csv_path}')

    render_table(blip_df, human_df, args.output_dir, args.dpi)
