import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pickle
import argparse
import pandas as pd
from pathlib import Path

from utils import eval_metrics, to_logits, from_logits, preprocess_frame

def load_feats(data_train, features=None, diff=False):
    if features is None:
        features = data_train.columns()
    # if True:
    #     return data_train[features].to_numpy()
    if diff:
        if 'left' in features[0]:
            features = [feat[:-5] for feat in features if 'left' in feat]
        X_train = [data_train[f'{feat}_left'].to_numpy()-data_train[f'{feat}_right'].to_numpy() for feat in features]
        return np.stack(X_train, axis=-1)
    else:
        # features = [f'{feat}_{partic}' for feat in features for partic in ['left', 'right']]
        return data_train[features].to_numpy()

bad_params = [
    'category_animals',
    'category_nature',
    'category_indoor',
    'category_sun_sky',
    'category_artificial',
    'category_night',
    'category_man_made',
    'category_day',
    'category_people',
    'category_outdoor',
    'category_mixed',
    'category_None',
    'category_unknown',
    'category_abstract',
    'category_dusk',
    'LuminanceAdjustmentYellow',
    'HueAdjustmentRed',
    'ProcessVersion',
    'BlueSaturation',
    'SaturationAdjustmentMagenta',
    'SplitToningHighlightSaturation',
    'HueAdjustmentBlue',
    'CropTop',
    'PerspectiveVertical',
    'SaturationAdjustmentPurple',
    'HueAdjustmentGreen',
    'PerspectiveRotate',
    'HueAdjustmentOrange',
    'LuminanceAdjustmentOrange',
    'CropAngle',
    'LuminanceAdjustmentMagenta',
    'ShadowTint',
    'CropUnit',
    'SplitToningHighlightHue',
    'PostCropVignetteAmount',
    'LensProfileEnable',
    'SaturationAdjustmentYellow',
    'SplitToningShadowSaturation',
    'CropRight',
    'SaturationAdjustmentGreen',
    'VignetteAmount',
    'CropHeight',
    'SaturationAdjustmentRed',
    'RedHue',
    'SharpenRadius',
    'RedSaturation',
    'LensManualDistortionAmount',
    'ChromaticAberrationB',
    'PerspectiveScale',
    'HueAdjustmentMagenta',
    'SaturationAdjustmentOrange',
    'CropLeft',
    'LuminanceAdjustmentBlue',
    'SharpenEdgeMasking',
    'LuminanceAdjustmentPurple',
    'CropConstrainToWarp',
    'BlueHue',
    'LuminanceSmoothing',
    'HueAdjustmentAqua',
    'GrainAmount',
    'CropBottom',
    'LuminanceAdjustmentRed',
    'PerspectiveHorizontal',
    'GreenHue',
    'GreenSaturation',
    'Defringe',
    'HueAdjustmentPurple',
    'HueAdjustmentYellow',
    'SplitToningBalance',
    'SaturationAdjustmentAqua',
    'LuminanceAdjustmentGreen',
    'CropWidth',
    'ChromaticAberrationR',
    'LuminanceAdjustmentAqua',
    'SplitToningShadowHue',
    'ColorNoiseReduction',
    'IncrementalTint',
    'ParametricHighlightSplit'
]

def eval_simple_models(data, path2linreg='./mymodels/weights/linreg.pkl',
                       path2rfmodel='./mymodels/weights/rfmodel.pkl',
                       path2lin_clf_std='./mymodels/weights/lin_clf_std.pkl'):
    data_test = preprocess_frame(data, bad_params)
    non_train = ['name', 'left', 'right', 'mos', 'mse']

    # Load feature list saved by train_simple_models.py if available,
    # otherwise fall back to all numeric columns in the data.
    import json
    weights_dir = Path(path2linreg).parent
    feat_file = weights_dir / 'simple_model_features.json'
    if feat_file.exists():
        feat_names = json.loads(feat_file.read_text())
        # Keep only columns that exist in this CSV
        feat_names = [f for f in feat_names if f in data_test.columns]
    else:
        feat_names = sorted(c for c in data_test.columns if c not in non_train)

    X_test = load_feats(data_test, features=feat_names)
    y_test_probs = data_test.mos.to_numpy()

    results = {}

    with open(path2linreg, 'rb') as f:
        linreg = pickle.load(f)
    lin_pred = from_logits(linreg.predict(X_test))
    results['Linear Regression'] = {
        'predictions': lin_pred,
        'metrics': eval_metrics(lin_pred, y_test_probs, data_test=data_test)
    }

    with open(path2rfmodel, 'rb') as f:
        rfmodel = pickle.load(f)
    rf_pred = from_logits(rfmodel.predict(X_test))
    results['Random Forest'] = {
        'predictions': rf_pred,
        'metrics': eval_metrics(rf_pred, y_test_probs, data_test=data_test)
    }

    if Path(path2lin_clf_std).exists():
        with open(path2lin_clf_std, 'rb') as f:
            lin_clf_std = pickle.load(f)
        inp = (data_test['std_left'].to_numpy() - data_test['std_right'].to_numpy())[:, None]
        lin_clf_std_pred = lin_clf_std.predict(inp)
        results['SD Linear Regression'] = {
            'predictions': lin_clf_std_pred,
            'metrics': eval_metrics(lin_clf_std_pred, y_test_probs, data_test=data_test)
        }

    return results

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="evaluate")
    parser.add_argument('--markup', type=Path, required=True, help='Path to .csv processed markup file')
    parser.add_argument('--weights_dir', type=Path, default=Path('./mymodels/weights'),
                        help='Directory with linreg.pkl / rfmodel.pkl (default: ./mymodels/weights)')
    parser.add_argument('--output', type=Path, default=None,
                        help='Save metrics table to this CSV file (optional)')

    args = parser.parse_args()
    data = pd.read_csv(args.markup)

    preds_n_metrics = eval_simple_models(
        data,
        path2linreg=str(args.weights_dir / 'linreg.pkl'),
        path2rfmodel=str(args.weights_dir / 'rfmodel.pkl'),
        path2lin_clf_std=str(args.weights_dir / 'lin_clf_std.pkl'))

    metricnames2tablenames = {
        'Accuracy(0.5)': 'Accuracy',
        'BT Spearman per scene': 'Spearman',
        'BT Kendall per scene': 'Kendall',
        'Top 1 accuracy': 'Top 1 accuracy',
    }
    rows = {}
    for name, entry in preds_n_metrics.items():
        print(name + ':', entry['metrics'])
        rows[name] = {new: entry['metrics'][old] for old, new in metricnames2tablenames.items() if old in entry['metrics']}

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame.from_dict(rows, orient='index').to_csv(args.output)
        print(f'Saved → {args.output}')