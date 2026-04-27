import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import pandas as pd
from pathlib import Path

from eval_nn_models import modelweights, eval_models, eval_clip_linreg
from eval_simple_models import eval_simple_models
from eval_sota_metrics import eval_iqa_metrics

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="evaluate")
    parser.add_argument('--device', type=str, default='cuda:0', help='Device to use (e.g., cuda:0, cpu)')
    parser.add_argument('--markup', type=Path, required=True, help='Path to .csv processed markup file')
    parser.add_argument('-d', '--dataset_path', type=Path, required=True, help='Path to folder with images')
    parser.add_argument('-P', '--preload', action='store_true', help='enable preload')
    parser.add_argument('-G', '--preload_on_gpu', action='store_true', help='enable preload to gpu')
    # parser.add_argument('-v', '--verbose', type=int, default=0, help='verbose level')
    args = parser.parse_args()
    test_markup = pd.read_csv(args.markup)
    preds_n_metrics = dict()
    preds_n_metrics = eval_models(
        test_markup,
        modelweights,
        path2batchfold=args.dataset_path,
        preload=args.preload,
        device=args.device)
    preds_n_metrics['Siamese CLIP ViT-B/32'] = eval_clip_linreg(
        test_markup,
        './mymodels/weights/clip_linreg.pkl',
        path2batchfold=args.dataset_path,
        preload=args.preload,
        device=args.device)

    simple_preds_n_metrics = eval_simple_models(
        test_markup,
        path2linreg='./mymodels/weights/linreg.pkl',
        path2rfmodel='./mymodels/weights/rfmodel.pkl')

    sota_preds_n_metrics = eval_iqa_metrics(
        test_markup,
        dataset_path=args.dataset_path,
        device=args.device)

    for name, value in simple_preds_n_metrics.items():
        preds_n_metrics[name] = value

    for name, value in sota_preds_n_metrics.items():
        preds_n_metrics[name] = value

    metricnames2tablenames = {
        'Accuracy(0.5)': 'Accuracy',
        'BT Spearman per scene': 'Spearman',
        'BT Kendall per scene': 'Kendall',
        'Top 1 accuracy': 'Top 1 accuracy'
    }
    new_metrics = dict()
    for model in preds_n_metrics:
        new_metrics[model] = {new_name:preds_n_metrics[model]['metrics'][oldname] for oldname, new_name in metricnames2tablenames.items()}
    metric_table = pd.DataFrame.from_dict(new_metrics, orient='index')
    print(metric_table)