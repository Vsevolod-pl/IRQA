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

def eval_simple_models(data, path2linreg='./mymodels/weights/linreg.pkl', path2rfmodel='./mymodels/weights/rfmodel.pkl', 
                       path2lin_clf_std='./mymodels/weights/lin_clf_std.pkl'):
    data_test = preprocess_frame(data, bad_params)
    non_train = ['name', 'left', 'right', 'mos', 'mse']
    feat_names = [s for s in data_test.columns if s not in non_train]
    feat_names = [
        'hue_left',
        'hue_right',
        'std_left',
        'std_right',
        'chroma_u_left',
        'chroma_u_right',
        'chroma_v_left',
        'chroma_v_right',
        'lightness_left',
        'lightness_right',
        'saturation_left',
        'saturation_right',
        'Exposure_left',
        'Exposure_right',
        'HighlightRecovery_left',
        'HighlightRecovery_right',
        'Vibrance_left',
        'Vibrance_right',
        'Sharpness_left',
        'Sharpness_right',
        'ParametricLights_left',
        'ParametricLights_right',
        'SaturationAdjustmentBlue_left',
        'SaturationAdjustmentBlue_right',
        'FillLight_left',
        'FillLight_right',
        'ParametricMidtoneSplit_left',
        'ParametricMidtoneSplit_right',
        'SharpenDetail_left',
        'SharpenDetail_right',
        'ParametricDarks_left',
        'ParametricDarks_right',
        'Saturation_left',
        'Saturation_right',
        'Contrast_left',
        'Contrast_right',
        'Shadows_left',
        'Shadows_right',
        'ParametricShadowSplit_left',
        'ParametricShadowSplit_right',
        'ParametricHighlights_left',
        'ParametricHighlights_right',
        'ParametricShadows_left',
        'ParametricShadows_right',
        'Brightness_left',
        'Brightness_right',
        'Clarity_left',
        'Clarity_right']

    threshold = 0.5
    eps = 1e-4

    X_test = load_feats(data_test, features=feat_names)
    y_test_probs = data_test.mos.to_numpy()
    with open(path2linreg, 'rb') as f:
        linreg = pickle.load(f)
    lin_pred = from_logits(linreg.predict(X_test))

    with open(path2rfmodel, 'rb') as f:
        rfmodel = pickle.load(f)
    rf_pred = from_logits(rfmodel.predict(X_test))

    with open(path2lin_clf_std, 'rb') as f:
        lin_clf_std = pickle.load(f)
    inp = data_test['std_left'].to_numpy()[:, None]
    inp = inp - data_test['std_right'].to_numpy()[:, None]
    lin_clf_std_pred = lin_clf_std.predict(inp)

    
    results = {
        'Linear Regression': {
            'predictions': lin_pred,
            'metrics': eval_metrics(lin_pred, y_test_probs, data_test=data_test)
        },
        'Random Forest': {
            'predictions': rf_pred,
            'metrics': eval_metrics(rf_pred, y_test_probs, data_test=data_test)
        },
        'SD Linear Regression': {
            'predictions': lin_clf_std_pred,
            'metrics': eval_metrics(lin_clf_std_pred, y_test_probs, data_test=data_test)
        }
    }

    return results

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="evaluate")
    parser.add_argument('--markup', type=Path, required=True, help='Path to .csv processed markup file')

    args = parser.parse_args()
    data = pd.read_csv(args.markup)

    preds_n_metrics = eval_simple_models(
        data,
        path2linreg='./mymodels/weights/linreg.pkl',
        path2rfmodel='./mymodels/weights/rfmodel.pkl')

    for name in preds_n_metrics:
        print(name+': ', preds_n_metrics[name]['metrics'])