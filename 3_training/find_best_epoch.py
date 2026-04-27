#!/usr/bin/env python
"""
Scan a checkpoint directory and print (or return) the path to the best checkpoint
by a chosen validation metric.

Checkpoints must be .pth files saved by train_nn.py (NN_train_funcs.save_checkpoint).
Each checkpoint stores {'epoch': int, 'metrics': dict, 'model': ..., ...}.
"""

import os
import sys
import argparse
import numpy as np
import torch
from pathlib import Path
from tqdm.auto import tqdm


def load_metrics_from_folder(folder: Path, metric: str = 'Spearmanr'):
    paths, epochs, values = [], [], []
    for fname in tqdm(os.listdir(folder), desc='Loading checkpoints'):
        fpath = folder / fname
        if not fpath.suffix == '.pth':
            continue
        data = torch.load(fpath, weights_only=False, map_location='cpu')
        if 'metrics' not in data or metric not in data['metrics']:
            continue
        ep = int(fname.split('_')[-1][:-4])
        paths.append(str(fpath))
        epochs.append(ep)
        values.append(data['metrics'][metric])

    order = np.argsort(epochs)
    return (
        np.array(paths)[order],
        np.array(epochs)[order],
        np.array(values)[order],
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights_dir', type=Path, required=True,
                        help='Directory containing .pth checkpoint files')
    parser.add_argument('--metric', type=str, default='Spearmanr',
                        help="Metric to maximise (default: 'Spearmanr')")
    parser.add_argument('--print_all', action='store_true',
                        help='Print metric value for every epoch')
    args = parser.parse_args()

    paths, epochs, values = load_metrics_from_folder(args.weights_dir, args.metric)
    if len(paths) == 0:
        print('No valid checkpoints found (place .pth files in --weights_dir).')
        sys.exit(0)

    best_idx = int(np.argmax(values))

    if args.print_all:
        print(f'\n{"Epoch":>6}  {args.metric}')
        for ep, val in zip(epochs, values):
            marker = ' <-- best' if ep == epochs[best_idx] else ''
            print(f'{ep:>6}  {val:.4f}{marker}')

    print(f'\nBest epoch: {epochs[best_idx]}')
    print(f'Best {args.metric}: {values[best_idx]:.4f}')
    print(f'Checkpoint: {paths[best_idx]}')
