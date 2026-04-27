#!/usr/bin/env python
"""
Train simple baseline models (LinearRegression, RandomForestRegressor)
on hand-crafted image and Lightroom XMP features from calculate_features.py.

Saves .pkl files for later use by eval_simple_models.py.
"""

import sys
import pickle
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import eval_metrics, to_logits, from_logits, preprocess_frame


NON_FEATURE_COLS = {'name', 'left', 'right', 'mos', 'mse'}


def build_feature_matrix(data, feat_names):
    X = np.nan_to_num(data[feat_names].to_numpy().astype(float))
    y = to_logits(data.mos.to_numpy())
    return X, y


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train_markup', type=Path, required=True,
                        help='Processed train CSV (output of calculate_features.py)')
    parser.add_argument('--test_markup', type=Path, required=True,
                        help='Processed test CSV')
    parser.add_argument('--output_dir', type=Path, default=Path('mymodels/weights'),
                        help='Directory to save .pkl files (default: mymodels/weights)')
    parser.add_argument('--n_trees', type=int, default=20,
                        help='Number of trees for RandomForest (default: 20)')
    parser.add_argument('--keep_original', action='store_true',
                        help='Include pairs involving the "original" style (excluded by default)')
    args = parser.parse_args()

    raw_train = pd.read_csv(args.train_markup)
    raw_test = pd.read_csv(args.test_markup)

    # Drop low-cardinality columns (constants and binary flags)
    bad_params = [c for c in raw_train.columns if raw_train[c].nunique() <= 2]

    data_train = preprocess_frame(raw_train, bad_params, drop_original=not args.keep_original)
    data_test = preprocess_frame(raw_test, bad_params, drop_original=not args.keep_original)

    feat_names = sorted(c for c in data_train.columns if c not in NON_FEATURE_COLS)
    print(f'Features: {len(feat_names)} | train rows: {len(data_train)} | test rows: {len(data_test)}')

    X_train, y_train = build_feature_matrix(data_train, feat_names)
    X_test, _ = build_feature_matrix(data_test, feat_names)
    y_test_probs = data_test.mos.to_numpy()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Save feature list so eval_simple_models.py can load it
    import json
    feat_path = args.output_dir / 'simple_model_features.json'
    with open(feat_path, 'w') as f:
        json.dump(feat_names, f)
    print(f'Saved feature list → {feat_path}')

    # Linear regression
    linreg = LinearRegression()
    linreg.fit(X_train, y_train)
    linreg_pred = from_logits(linreg.predict(X_test))
    metrics = eval_metrics(linreg_pred, y_test_probs, data_test=data_test)
    print('LinReg      | ' + ' | '.join(f'{k}: {v:.4f}' for k, v in metrics.items()))
    out = args.output_dir / 'linreg.pkl'
    with open(out, 'wb') as f:
        pickle.dump(linreg, f)
    print(f'Saved → {out}')

    # Random forest
    rf = RandomForestRegressor(n_estimators=args.n_trees, random_state=42)
    rf.fit(X_train, y_train)
    rf_pred = from_logits(rf.predict(X_test))
    metrics = eval_metrics(rf_pred, y_test_probs, data_test=data_test)
    print('RandomForest| ' + ' | '.join(f'{k}: {v:.4f}' for k, v in metrics.items()))
    out = args.output_dir / 'rfmodel.pkl'
    with open(out, 'wb') as f:
        pickle.dump(rf, f)
    print(f'Saved → {out}')
