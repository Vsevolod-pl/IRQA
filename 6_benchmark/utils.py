import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr, spearmanr, kendalltau
from tqdm.auto import tqdm


IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}


def process_csv(path2data: str | Path):
    """Load a dataset CSV with columns dis_img_path and optionally score.

    Returns (image_paths, scores_or_None, dataset_name).
    """
    path2data = Path(path2data)
    df = pd.read_csv(path2data)
    df['dis_img_path'] = df['dis_img_path'].apply(
        lambda x: str(path2data.parent.parent / x))
    paths = np.array(df['dis_img_path'])
    scores = np.array(df['score']) if 'score' in df.columns else None
    return paths, scores, path2data.stem


def process_image_folder(path2data: str | Path):
    """Recursively collect all images in a folder."""
    path2data = Path(path2data)
    paths = [str(p) for p in path2data.glob('**/*')
             if p.suffix.lower() in IMAGE_EXTENSIONS]
    return np.array(paths), path2data.stem


def process_data(image_paths: np.ndarray, dataset_name: str, metric_fn) -> dict:
    """Score all images; returns {path: score}."""
    scores = {}
    for path in tqdm(image_paths, desc=dataset_name):
        try:
            scores[path] = metric_fn(path)
        except Exception as e:
            print(f'  Error on {path}: {e}')
    return scores


def calculate_correlation(pred, gt) -> dict:
    pred = np.array(pred, dtype=float)
    gt = np.array(gt, dtype=float)
    pred_n = pred / (pred.max() or 1)
    gt_n   = gt   / (gt.max()   or 1)
    return {
        'pearson':  pearsonr(pred_n, gt_n)[0],
        'spearman': spearmanr(pred_n, gt_n)[0],
        'kendall':  kendalltau(pred_n, gt_n)[0],
    }
