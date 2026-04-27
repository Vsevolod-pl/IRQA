#!/usr/bin/env python
"""
Train a CLIP ViT-B/32 + LinearRegression model for pairwise aesthetic preference.

For each image pair (left, right) the feature vector is:
    CLIP(left) - CLIP(right)
A linear regressor maps this difference to a preference score in [0, 1].

The resulting .pkl file is used by eval_nn_models.py (eval_clip_linreg).
"""

import sys
import pickle
import argparse
import numpy as np
import pandas as pd
import torch
import clip
from PIL import Image
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.linear_model import LinearRegression
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import eval_metrics, to_logits, from_logits
from mydatasets import load_img2batchfold


class _PathDataset(Dataset):
    def __init__(self, paths, preprocess):
        self.paths = paths
        self.preprocess = preprocess

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        return self.preprocess(Image.open(self.paths[idx]))


def extract_embeddings(paths, model, preprocess, device, batch_size):
    dataset = _PathDataset(paths, preprocess)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    all_embs = []
    with torch.no_grad():
        for batch in tqdm(loader, desc='Extracting CLIP embeddings', leave=False):
            all_embs.append(model.encode_image(batch.to(device)).cpu().float().numpy())
    return np.concatenate(all_embs, axis=0)


def build_pair_features(data, path2embd, img2batchfold, eps=1e-5):
    y = 0.5 + (1 - eps) * (data.mos.to_numpy() - 0.5)
    X, missing = [], 0
    for _, row in data.iterrows():
        folder = img2batchfold[row['name']]
        left_path = f'{folder}/{row["left"]}/{row["name"]}'
        right_path = f'{folder}/{row["right"]}/{row["name"]}'
        if left_path not in path2embd or right_path not in path2embd:
            missing += 1
            X.append(np.zeros_like(next(iter(path2embd.values()))))
        else:
            X.append(path2embd[left_path] - path2embd[right_path])
    if missing:
        print(f'  Warning: {missing} pairs had missing embeddings')
    return np.stack(X), to_logits(y)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train_markup', type=Path, required=True,
                        help='Processed train CSV (output of calculate_features.py)')
    parser.add_argument('--test_markup', type=Path, required=True,
                        help='Processed test CSV')
    parser.add_argument('--dataset_path', type=Path, required=True,
                        help='Root directory of images (same as used for calculate_features.py)')
    parser.add_argument('--output', type=Path, default=Path('mymodels/weights/clip_linreg.pkl'),
                        help='Output .pkl file (default: mymodels/weights/clip_linreg.pkl)')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()

    model, preprocess = clip.load('ViT-B/32', device=args.device)
    model.eval()

    img2batchfold = load_img2batchfold(args.dataset_path)
    data_train = pd.read_csv(args.train_markup)
    data_test = pd.read_csv(args.test_markup)

    # Collect all unique image paths needed
    all_img_set = set()
    for df in (data_train, data_test):
        for _, row in df.iterrows():
            folder = img2batchfold[row['name']]
            all_img_set.add(f'{folder}/{row["left"]}/{row["name"]}')
            all_img_set.add(f'{folder}/{row["right"]}/{row["name"]}')
    all_img_list = sorted(all_img_set)
    print(f'Unique images: {len(all_img_list)}')

    embeddings = extract_embeddings(all_img_list, model, preprocess, args.device, args.batch_size)
    path2embd = {p: e for p, e in zip(all_img_list, embeddings)}

    X_train, y_train = build_pair_features(data_train, path2embd, img2batchfold)
    X_test, _ = build_pair_features(data_test, path2embd, img2batchfold)
    y_test_probs = data_test.mos.to_numpy()
    print(f'Train: {len(X_train)} pairs | Test: {len(X_test)} pairs | Dim: {X_train.shape[1]}')

    linreg = LinearRegression()
    linreg.fit(X_train, y_train)
    pred = from_logits(linreg.predict(X_test))
    metrics = eval_metrics(pred, y_test_probs, data_test=data_test)
    print('CLIP LinReg | ' + ' | '.join(f'{k}: {v:.4f}' for k, v in metrics.items()))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'wb') as f:
        pickle.dump(linreg, f)
    print(f'Saved → {args.output}')
