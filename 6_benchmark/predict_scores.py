#!/usr/bin/env python
"""
Run NR-IQA metrics on a dataset and save per-image scores + correlations to JSON.

Supports two input formats:
  - CSV with columns `dis_img_path` (required) and `score` (optional ground truth)
  - Folder of images (no ground truth available)

Metric choices: PIQE, BRISQUE, TV, CLIP_IQA, LIQE, ARNIQA, LARIQA.

Outputs:
  <dataset_name>.json — per-metric dict with optional correlation and per-image scores.

Example:
  python predict_scores.py --path2data /data/LIVE/LIVE.csv \\
      --methods BRISQUE LIQE ARNIQA --device cuda:0
"""
import sys
import argparse
import json
from pathlib import Path

# Insert benchmark dir first so 6_benchmark/utils.py is found before result/utils.py
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(1, str(Path(__file__).parent.parent))

from utils import process_csv, process_image_folder, process_data, calculate_correlation


def build_metric(name: str, device: str, lariqa_weights: str | None):
    """Import and instantiate a metric class by name."""
    # Lazy imports so missing packages only fail for the requested metric
    if name == 'PIQE':
        from pypiqe import piqe
        import imageio.v3 as iio
        class _M:
            def __call__(self, p): return piqe(iio.imread(p))[0]
        return _M()

    if name == 'BRISQUE':
        import torch
        import imageio.v3 as iio
        import numpy as np
        from piq import BRISQUELoss
        model = BRISQUELoss().to(device)
        def _score(p):
            img = torch.tensor(np.transpose(iio.imread(p), (2,0,1))/255).unsqueeze(0).to(device)
            with torch.inference_mode(): return model(img.float()).item()
        return _score

    if name == 'TV':
        import torch
        import imageio.v3 as iio
        import numpy as np
        from piq import TVLoss
        model = TVLoss().to(device)
        def _score(p):
            img = torch.tensor(np.transpose(iio.imread(p), (2,0,1))/255).unsqueeze(0).to(device)
            with torch.inference_mode(): return model(img.float()).item()
        return _score

    if name == 'CLIP_IQA':
        import torch
        import imageio.v3 as iio
        import numpy as np
        from piq import CLIPIQA
        model = CLIPIQA().to(device)
        def _score(p):
            img = torch.tensor(np.transpose(iio.imread(p), (2,0,1))/255).unsqueeze(0).to(device)
            with torch.inference_mode(): return model(img.float()).item()
        return _score

    if name == 'LIQE':
        import pyiqa
        model = pyiqa.create_metric('liqe', as_loss=False).to(device)
        with_inf = __import__('torch').inference_mode
        def _score(p):
            with with_inf(): return model(str(p)).item()
        return _score

    if name == 'ARNIQA':
        import torch
        from PIL import Image
        from torchvision import transforms as T
        model = torch.hub.load('miccunifi/ARNIQA', source='github',
                               model='ARNIQA', regressor_dataset='kadid10k')
        model.eval().to(device)
        pre = T.Compose([T.ToTensor(),
                         T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
        def _score(p):
            img = Image.open(p).convert('RGB')
            ds  = T.Resize((img.size[1]//2, img.size[0]//2))(img)
            x   = pre(img).unsqueeze(0).to(device)
            xd  = pre(ds).unsqueeze(0).to(device)
            with torch.inference_mode():
                return model(x, xd, return_embedding=False, scale_score=True).item()
        return _score

    if name == 'LARIQA':
        if lariqa_weights is None:
            raise ValueError('--lariqa_weights is required for LARIQA')
        try:
            import LARIQA.scripts.inference as lariqa_infer
        except ModuleNotFoundError:
            raise ImportError(
                'LARIQA package not found. '
                'Install it from the LAR-IQA git repository.'
            )
        model = lariqa_infer.load_model(lariqa_weights, use_kan=True, device=device)
        def _score(p):
            img_a, img_s = lariqa_infer.preprocess_image(p, 'RGB', device)
            return lariqa_infer.infer(model, img_a, img_s)
        return _score

    raise ValueError(f'Unknown metric: {name}')


ALL_METRICS = ['PIQE', 'BRISQUE', 'TV', 'CLIP_IQA', 'LIQE', 'ARNIQA', 'LARIQA']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--path2data', '-p', required=True,
                        help='Path to dataset CSV or image folder')
    parser.add_argument('--methods', '-m', nargs='+', default=ALL_METRICS,
                        choices=ALL_METRICS, metavar='METRIC')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--lariqa_weights', default=None,
                        help='Path to LARIQA .pt weights file (required if LARIQA in --methods)')
    parser.add_argument('--output_dir', type=Path, default=Path('.'))
    args = parser.parse_args()

    path = args.path2data
    if path.endswith('.csv'):
        image_paths, scores_gt, dataset_name = process_csv(path)
    elif Path(path).is_dir():
        image_paths, dataset_name = process_image_folder(path)
        scores_gt = None
    else:
        raise ValueError(f'Expected a .csv file or a directory, got: {path}')

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / f'{dataset_name}.json'

    # Load existing results so we can append
    try:
        with open(out_path) as f:
            results = json.load(f)
    except FileNotFoundError:
        results = {}

    for method in args.methods:
        print(f'\n[{method}]')
        try:
            metric_fn = build_metric(method, args.device, args.lariqa_weights)
            scores    = process_data(image_paths, dataset_name, metric_fn)

            entry = {'data': {p: {'pred': s} for p, s in scores.items()}}
            if scores_gt is not None:
                pred_list = [scores[p] for p in image_paths if p in scores]
                gt_list   = list(scores_gt[:len(pred_list)])
                entry['correlations'] = calculate_correlation(pred_list, gt_list)
                print(f"  Spearman: {entry['correlations']['spearman']:.4f}  "
                      f"Pearson: {entry['correlations']['pearson']:.4f}")
            else:
                entry['correlations'] = None

            results[method] = entry
        except Exception as e:
            print(f'  FAILED: {e}')

    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nSaved → {out_path}')
