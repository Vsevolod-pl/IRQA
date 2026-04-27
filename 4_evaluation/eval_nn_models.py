#!/usr/bin/env python
# coding: utf-8
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))


import os
import clip
import torch
import pickle
import mlflow
import tempfile
import argparse
import traceback
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats
from pathlib import Path
from matplotlib import pyplot as plt
from tqdm.auto import trange, tqdm

from utils import load_json, store_results, eval_metrics, from_logits

from torchvision.transforms import v2 as transforms
from torch.utils.data import Dataset, DataLoader

from mymodels import models
from NN_helper_functions import Tester
from mydatasets import Adobe5kDataset, transform_adobe5k, load_img2batchfold


def load_metrics_from_folder(path):
    res = {'path': []}
    ep_s = []
    for fl in tqdm(os.listdir(path)):
        data = torch.load(path+'/'+fl, weights_only=False, map_location='cpu')
        ep_s.append(int(fl.split('_')[-1][:-4]))
        for key in data['metrics']:
            if key not in res:
                res[key] = list()
            res[key].append(data['metrics'][key])
        res['path'].append(path+'/'+fl)
    res = {key:np.array(arr) for key, arr in res.items()}
    ep_sort = np.argsort(ep_s)
    res = {key:arr[ep_sort] for key, arr in res.items()}
    res['epoch'] = np.array(ep_s)[ep_sort]
    return res


def best_weights(folder, metric='Spearmanr'):
    metrics = load_metrics_from_folder(folder)
    best_ep = metrics[metric].argmax()
    return metrics['path'][best_ep]


def eval_models(test_markup, modelweights, path2batchfold, preload=False, device='cpu'):
    result = dict()

    transform = transforms.Compose([
        transform_adobe5k,
        # transforms.Resize(224),
        transforms.ConvertImageDtype(torch.float32),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    test_set = Adobe5kDataset(test_markup, transform=transform, path2batchfold=path2batchfold, preload=preload, tqdm=tqdm)

    tester = Tester(test_set, device=device, tqdm=tqdm, bs=50, preload=False)
    for name, (modelname, path) in tqdm(modelweights.items()):
        model = models[modelname]()
        weights = torch.load(path, weights_only=False)['model']
        model.load_state_dict(weights)
        model.train(False);
        model.to(device);
        test_predict, test_lbls = tester.predict(model, tqdm=tqdm)

        result[name] = {
            'predictions': test_predict,
            'metrics': eval_metrics(test_predict, test_lbls, data_test=test_markup)
        }
        
    return result


def eval_clip_linreg(test_markup, linregweights, path2batchfold, preload=False, device='cpu'):
    # 1. Загрузка моделей
    model, preprocess = clip.load("ViT-B/32", device=device)
    
    # Загрузка весов линейной регрессии через pickle
    with open(linregweights, 'rb') as f:
        linreg = pickle.load(f)
        
    img2batchfold = load_img2batchfold(path2batchfold)
    
    # 2. Определение датасета
    class CLIP_Adobe5kDataset(Dataset):
        def __init__(self, paths):
            self.paths = paths # Сюда должен приходить list, а не set
    
        def __len__(self):
            return len(self.paths)
    
        def __getitem__(self, idx):
            # DataLoader сам добавит размерность батча, unsqueeze не нужен
            return preprocess(Image.open(self.paths[idx]))

    # 3. Сбор всех уникальных путей к картинкам
    all_imgs_set = set()
    for idx in test_markup.index: # Правильная итерация по DataFrame
        img_name = test_markup.name[idx]
        # Убрал слэш перед test_markup, так как в твоем оригинальном коде 
        # img2batchfold[name] уже возвращал строку со слэшем на конце
        all_imgs_set.add(f'{img2batchfold[img_name]}/{test_markup.left[idx]}/{img_name}')
        all_imgs_set.add(f'{img2batchfold[img_name]}/{test_markup.right[idx]}/{img_name}')
    
    # Превращаем set в list, чтобы зафиксировать порядок для датасета
    all_imgs = list(all_imgs_set) 
    
    # 4. Извлечение эмбеддингов
    dataset = CLIP_Adobe5kDataset(all_imgs)
    dataloader = DataLoader(dataset, batch_size=100, shuffle=False)
    
    res = []
    for batch in tqdm(dataloader, desc="Extracting CLIP embeddings"):
        with torch.no_grad():
            # batch уже имеет правильную форму (batch_size, C, H, W)
            emb = model.encode_image(batch.to(device)).detach().cpu().numpy()
            res.append(emb)
            
    embeddings = np.concatenate(res, axis=0)
    
    # Создаем словарь для быстрого поиска эмбеддинга по пути к файлу
    path2embd = {path: emb for path, emb in zip(all_imgs, embeddings)}
    
    # 5. Формирование признаков (X_test) и таргета (y_test)
    eps = 1e-5
    # y = 0.5 + (1 - eps) * (test_markup.mos.to_numpy() - 0.5)
    # y_test = to_logits(y)
    y_test = test_markup.mos.to_numpy()
    
    X_test = []
    for idx in test_markup.index:
        img_name = test_markup.name[idx]
        path2left = f'{img2batchfold[img_name]}/{test_markup.left[idx]}/{img_name}'
        path2right = f'{img2batchfold[img_name]}/{test_markup.right[idx]}/{img_name}'
        
        # Вычитаем эмбеддинги, как в функции load_from_frame
        X_test.append(path2embd[path2left] - path2embd[path2right])
        
    X_test = np.stack(X_test)
    
    # 6. Предикт и подсчет метрик
    pred = linreg.predict(X_test)
    
    metrics = eval_metrics(from_logits(pred), y_test, test_markup)
    
    return {'predictions': pred, 'metrics': metrics}

modelweights = {
    'Siamese Resnet50': ('siamese_resnet50', './mymodels/weights/siamese_resnet50.pth'),
    'Siamese Resnet152': ('siamese_resnet152', './mymodels/weights/siamese_resnet152.pth'),
    'Siamese MobileNetV2': ('old_siamese_mobile_net', './mymodels/weights/old_siamese_mobile_net.pth'),
    'Siamese MobileNetV3(L)': ('siamese_mobilenet_v3_large', './mymodels/weights/siamese_mobilenet_v3_large.pth'),
    'Stacked Resnet50': ('stacked_resnet50', './mymodels/weights/stacked_resnet50.pth'),
    'Stacked Resnet152': ('stacked_resnet152', './mymodels/weights/stacked_resnet152.pth'),
    'Stacked MobileNetV2': ('old_stacked_mobile_net', './mymodels/weights/old_stacked_mobile_net.pth'),
    'Stacked MobileNetV3(L)': ('stacked_mobilenet_v3_large', './mymodels/weights/stacked_mobilenet_v3_large.pth'),
    'Stacked ConvNextV2 Nano': ('stacked_convnextv2_nano', './mymodels/weights/stacked_convnextv2_nano.pth'),
    'Siamese ConvNextV2 Nano': ('siamese_convnextv2_nano', './mymodels/weights/siamese_convnextv2_nano.pth'),
    'Features Stacked MobileNetV3(L)': ('features_stacked_mobilenet_v3_large', './mymodels/weights/features_stacked_mobilenet_v3_large.pth'),
    'Features Stacked Resnet152': ('features_stacked_resnet152', './mymodels/weights/features_stacked_resnet152.pth'),
    'Features Siamese MobileNetV3(L)': ('features_siamese_mobilenet_v3_large', './mymodels/weights/features_siamese_mobilenet_v3_large.pth'),
    'Features Siamese Resnet152': ('features_siamese_resnet152', './mymodels/weights/features_siamese_resnet152.pth')
}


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

    for name in preds_n_metrics:
        print(preds_n_metrics[name]['metrics'])