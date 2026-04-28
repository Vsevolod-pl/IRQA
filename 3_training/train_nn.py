#!/usr/bin/env python
"""
Train Siamese/Stacked neural models for pairwise rendering aesthetic preference.

Trains all models listed in mymodels/__init__.py (or a single model with --model).
Checkpoints are saved every --save_freq epochs. The best checkpoint can be found
with find_best_epoch.py.

Optional MLflow logging: pass --mlflow_uri to enable.
Optional Optuna hyperparameter search: pass --optuna_trials N (N > 0).
"""

import sys
import argparse
import traceback
import numpy as np
import pandas as pd
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.transforms import v2 as transforms
from tqdm.auto import trange, tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import load_json
from mydatasets import Adobe5kDataset, transform_adobe5k
from mymodels import models
from NN_helper_functions import Tester
from NN_train_funcs import train_loop


def build_transform():
    return transforms.Compose([
        transform_adobe5k,
        transforms.ConvertImageDtype(torch.float32),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def train_one(model_name, train_loader, tester, params, device, path2save, logging_func=None):
    if logging_func is None:
        logging_func = lambda key, value, step: None

    model = models[model_name]().to(device)
    criterion = torch.nn.BCELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=params['lr'],
        weight_decay=params.get('weight_decay', 0),
    )
    scheduler = torch.optim.lr_scheduler.CyclicLR(
        optimizer,
        base_lr=params['base_lr'],
        max_lr=params['max_lr'],
        step_size_up=params['step_size_up'],
        mode='exp_range',
        gamma=params['gamma'],
        cycle_momentum=False,
    )

    hist = train_loop(
        exp_name=f"{params['run_tag']}_{model_name}",
        train_loader=train_loader,
        tester=tester,
        criterion=criterion,
        model=model,
        optimizer=optimizer,
        sched=scheduler,
        device=device,
        num_epochs=params['num_epochs'],
        save_freq=params['save_freq'],
        path2save=path2save,
        logging_func=logging_func,
        trg=trange,
    )
    return hist


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train_markup', type=Path, required=True,
                        help='CSV produced by calculate_features.py (train split)')
    parser.add_argument('--test_markup', type=Path, required=True,
                        help='CSV produced by calculate_features.py (test split)')
    parser.add_argument('-d', '--dataset_path', type=Path, required=True,
                        help='Root folder with style subfolders')
    parser.add_argument('--model', type=str, default=None,
                        help='Train a single model by name; default: train all')
    parser.add_argument('--num_epochs', type=int, default=50)
    parser.add_argument('--save_freq', type=int, default=5,
                        help='Save checkpoint every N epochs')
    parser.add_argument('--batch_size', type=int, default=25)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--base_lr', type=float, default=1e-7)
    parser.add_argument('--max_lr', type=float, default=2e-3)
    parser.add_argument('--step_size_up', type=int, default=10)
    parser.add_argument('--gamma', type=float, default=0.985)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--run_tag', type=str, default='run',
                        help='Prefix for checkpoint filenames')
    parser.add_argument('--weights_dir', type=Path, default=Path('./weights'),
                        help='Directory to save checkpoints')
    parser.add_argument('-P', '--preload', action='store_true',
                        help='Preload all images to RAM before training')
    parser.add_argument('--device', type=str,
                        default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--mlflow_uri', type=str, default=None,
                        help='MLflow tracking URI (optional)')
    parser.add_argument('--optuna_trials', type=int, default=0,
                        help='Number of Optuna trials for hyperparameter search (0 = disabled)')
    args = parser.parse_args()

    transform = build_transform()
    train_markup = pd.read_csv(args.train_markup)
    test_markup = pd.read_csv(args.test_markup)

    train_set = Adobe5kDataset(train_markup, transform=transform,
                               path2batchfold=args.dataset_path, randomise=True,
                               preload=args.preload, tqdm=tqdm)
    test_set = Adobe5kDataset(test_markup, transform=transform,
                              path2batchfold=args.dataset_path, preload=args.preload, tqdm=tqdm)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    tester = Tester(test_set, device=args.device, tqdm=tqdm, bs=100, preload=False)

    logging_func = None
    if args.mlflow_uri:
        import mlflow
        mlflow.set_tracking_uri(args.mlflow_uri)
        mlflow.set_experiment('REPID training')
        def logging_func(key, value, step):
            mlflow.log_metric(key=key.replace('(', '_').replace(')', '_'), value=value, step=step)

    params = vars(args)
    params['run_tag'] = args.run_tag

    model_names = [args.model] if args.model else list(models.keys())

    if args.optuna_trials > 0:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        for model_name in model_names:
            print(f'\n=== Optuna search for {model_name} ===')

            def objective(trial):
                p = {
                    **params,
                    'lr':           trial.suggest_float('lr', 1e-7, 1e-3, log=True),
                    'weight_decay': trial.suggest_float('weight_decay', 1e-5, 1e-2, log=True),
                    'max_lr':       trial.suggest_float('max_lr', 1e-4, 1e-2, log=True),
                    'base_lr':      trial.suggest_float('base_lr', 1e-8, 1e-6, log=True),
                    'step_size_up': trial.suggest_int('step_size_up', 5, 20),
                    'gamma':        trial.suggest_float('gamma', 0.95, 0.99),
                    'num_epochs':   20,
                }
                try:
                    train_one(model_name, train_loader, tester, p, args.device, args.weights_dir)
                    return -tester.eval(models[model_name]())['Spearmanr']
                except Exception:
                    traceback.print_exc()
                    return float('inf')

            study = optuna.create_study(direction='minimize')
            study.optimize(objective, n_trials=args.optuna_trials)
            best = study.best_params
            print(f'Best params for {model_name}:', best)
            best_path = args.weights_dir / f'{model_name}_best_params.json'
            import json
            with open(best_path, 'w') as f:
                json.dump({'params': best, 'best_spearman': -study.best_value}, f, indent=2)

    else:
        for model_name in model_names:
            print(f'\n=== Training {model_name} ===')
            if args.mlflow_uri:
                import mlflow
                with mlflow.start_run(run_name=f'{args.run_tag}_{model_name}'):
                    mlflow.log_params(params)
                    train_one(model_name, train_loader, tester, params, args.device,
                              args.weights_dir, logging_func)
            else:
                train_one(model_name, train_loader, tester, params, args.device, args.weights_dir)
