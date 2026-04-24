#!/usr/bin/env python
# coding: utf-8

import os
import cv2
import colour
import argparse
import numpy as np
import pandas as pd
from PIL import Image
from io import BytesIO
from scipy import stats
from pathlib import Path
from tqdm.notebook import tqdm
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split

from utils import load_pairs, process_files, load_json, load_votes


def load_img(bts, fname):
    img = Image.open(BytesIO(bts))
    return '/'.join(fname.split('/')[-2:]), np.array(img)


def mse(img_l, img_r):
        return np.mean((img_l - img_r)**2)


def load_meta(path2img):
    pps = Path(path2img).parts
    if pps[-2] == 'original':
        return dict()
    pm = Path(path2img).with_suffix('.json')
    meta = load_json(pm)
    for params in meta['xmpmeta']['RDF']['Description']:
        if 'AlreadyApplied' in params:
            return params

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="process raw markup")
    parser.add_argument('--markup', type=Path, required=True, help='Path to .tsv markup file')
    parser.add_argument('--version_name', type=str, required=True, help='name of the produced file')
    parser.add_argument('-d', '--dataset_path', type=Path, required=True, help='Path to folder with images')
    parser.add_argument('--metadata_path', type=Path, help='Path to folder with .json metadatas')
    parser.add_argument('--categories_path', type=Path, help='Path to adobe5k categories.txt')
    parser.add_argument('-s', '--split', action='store_true', help='perform and save train test split')
    parser.add_argument('-v', '--verbose', type=int, default=0, help='verbose level')

    args = parser.parse_args()

    batches_to_combine = [args.markup]

    all_pairs = dict()
    for path2csv in tqdm(batches_to_combine):
        frame = pd.read_csv(path2csv, sep='\t')
        load_votes(frame, all_pairs)

    path2data = args.dataset_path

    all_files = set()
    for path2csv in tqdm(batches_to_combine):
        frame = pd.read_csv(path2csv, sep='\t')
        all_files.update(frame['INPUT:image_left'].dropna())
        all_files.update(frame['INPUT:image_right'].dropna())

    all_files = [fl.rstrip() for fl in all_files]

    path2name = dict()
    for url in all_files:
        style, name = url.split('/')[-3:]
        path2name[style] = path2name.get(style, dict())
        path2name[style][name] = str(Path(path2data, style, name))

    files = []
    for url in all_files:
        style, name = url.split('/')[-3:]
        path2name[style] = path2name.get(style, dict())
        files.append(str(Path(path2data, style, name)))

    imgs = dict(process_files(files, load_img))

    path2meta = args.metadata_path
    if args.metadata_path is None:
        path2meta = str(Path(args.dataset_path).parent/'adobe5k_metadata')
    
    metas = {'/'.join(f.split('/')[-2:]):load_meta('/'.join([path2meta]+f.split('/')[-2:])) for f in files}

    float_fields_in_meta = set()
    failed_ = set()
    for m in metas:
        for p in metas[m]:
            try:
                float(metas[m][p])
                float_fields_in_meta.add(p)
            except:
                failed_.add(p)

    if args.verbose == 2:
        float_fields_in_meta.intersection(failed_)

    float_fields_in_meta -= failed_

    categories_path = args.categories_path
    if args.categories_path is None:
        categories_path = str(Path(args.dataset_path).parent/'categories.txt')
    name2categories = dict()
    with open(categories_path) as f:
        for s in f:
            name, *categories = s.rstrip('\n').split(',')
            name2categories[name] = categories
    all_categories = set(cat for name in name2categories for cat in name2categories[name])

    data = {'name': [],
            'left': [],
            'right': [],
            'mos': [],
            'mse': [],
            'hue_left': [],
            'hue_right': [],
            'std_left': [],
            'std_right': [],
            'chroma_u_left': [],
            'chroma_u_right': [],
            'chroma_v_left': [],
            'chroma_v_right': [],
            'lightness_left': [],
            'lightness_right': [],
            'saturation_left': [],
            'saturation_right': [],
           }

    for cat in all_categories:
        data[f'category_{cat}'] = []

    for p in float_fields_in_meta:
        data[p+'_left'] = []
        data[p+'_right'] = []

    fails = []
    for img in tqdm(all_pairs):
        for left, right in all_pairs[img]:
            if imgs[f'{left}/{img}'].shape == imgs[f'{right}/{img}'].shape:
                gray_l = cv2.cvtColor(imgs[f'{left}/{img}'], cv2.COLOR_RGB2GRAY)
                gray_r = cv2.cvtColor(imgs[f'{right}/{img}'], cv2.COLOR_RGB2GRAY)
                hsv_l = cv2.cvtColor(imgs[f'{left}/{img}'], cv2.COLOR_RGB2HSV)
                hsv_r = cv2.cvtColor(imgs[f'{right}/{img}'], cv2.COLOR_RGB2HSV)
                yuv_l = cv2.cvtColor(imgs[f'{left}/{img}'], cv2.COLOR_RGB2YUV)
                yuv_r = cv2.cvtColor(imgs[f'{right}/{img}'], cv2.COLOR_RGB2YUV)
                data['name'].append(img)
                data['left'].append(left)
                data['right'].append(right)
                LEFT = all_pairs[img][left, right].get('LEFT', 0)
                RIGHT = all_pairs[img][left, right].get('RIGHT', 0)
                BOTH = all_pairs[img][left, right].get('BOTH', 0)
                data['mos'].append((LEFT-RIGHT+BOTH%2)/(2*LEFT+2*BOTH+2*RIGHT)+0.5)
                data['mse'].append(mse(imgs[f'{left}/{img}'], imgs[f'{right}/{img}']))
                data['lightness_left'].append(hsv_l[:,:,2].mean())
                data['lightness_right'].append(hsv_r[:,:,2].mean())
                data['saturation_left'].append(hsv_l[:,:,1].mean())
                data['saturation_right'].append(hsv_r[:,:,1].mean())
                data['hue_left'].append(hsv_l[:,:,0].mean())
                data['hue_right'].append(hsv_r[:,:,0].mean())
                data['std_left'].append(np.std(gray_l))
                data['std_right'].append(np.std(gray_r))
                data['chroma_u_left'].append(yuv_l[:,:,1].mean())
                data['chroma_u_right'].append(yuv_r[:,:,1].mean())
                data['chroma_v_left'].append(yuv_l[:,:,2].mean())
                data['chroma_v_right'].append(yuv_r[:,:,2].mean())
                for p in float_fields_in_meta:
                    data[p+'_left'].append(float(metas[f'{left}/{img}'].get(p, 'nan')))
                    data[p+'_right'].append(float(metas[f'{right}/{img}'].get(p, 'nan')))
                for cat in all_categories:
                    data[f'category_{cat}'].append(cat in name2categories[img[:-5]])
            else:
                fails.append((img, left, right))

    fail_names = set([f[0] for f in fails])

    if args.verbose == 1:
        print(len(fail_names))
    if args.verbose == 2:
        print(fail_names)

    cur_ver = args.version_name

    frame = pd.DataFrame(data, columns=list(data))
    frame.to_csv(f'./{cur_ver}.csv', index=False)

    if args.split:
        good_scenes = np.setdiff1d(np.unique(frame.name), list(fail_names))
        train_names, test_names = train_test_split(good_scenes)

        is_train = [n in train_names for n in frame.name]
        non_train = np.invert(is_train)

        train_markup, test_markup = train_test_split(frame)
        train_markup = frame[is_train].reset_index().drop(columns='index')
        test_markup = frame[non_train].reset_index().drop(columns='index')
        train_markup.to_csv(f'./train_{cur_ver}.csv', index=False)
        test_markup.to_csv(f'./test_{cur_ver}.csv', index=False)
