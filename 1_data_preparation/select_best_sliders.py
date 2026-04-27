#!/usr/bin/env python
"""
From a single-parameter experiment (e.g. contrast values -100..+100), pick
the best-rated slider value per image based on crowd votes and save those images
to an output directory.

Input TSV must have columns: INPUT:image_left, INPUT:image_right, OUTPUT:result.
Image URLs must follow the pattern .../exp_name/style_folder/image_name.
"""

import argparse
import shutil
from pathlib import Path
from PIL import Image
from tqdm.auto import tqdm
import pandas as pd


def count_votes(data: pd.DataFrame):
    counts = {}
    for _, row in data.iterrows():
        if row['OUTPUT:result'] not in ('LEFT', 'RIGHT', 'BOTH'):
            continue
        if pd.isna(row.get('GOLDEN:result', float('nan'))):
            pass
        style_left = row['INPUT:image_left'].split('/')[-2]
        img_name = row['INPUT:image_left'].split('/')[-1]
        style_right = row['INPUT:image_right'].split('/')[-2]

        counts.setdefault(img_name, {})
        counts[img_name].setdefault(style_left, 0)
        counts[img_name].setdefault(style_right, 0)

        if row['OUTPUT:result'] == 'LEFT':
            counts[img_name][style_left] += 1
            counts[img_name][style_right] -= 1
        elif row['OUTPUT:result'] == 'RIGHT':
            counts[img_name][style_left] -= 1
            counts[img_name][style_right] += 1
    return counts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--markup', type=Path, required=True,
                        help='TSV file with annotation results')
    parser.add_argument('--images_dir', type=Path, required=True,
                        help='Root directory containing style subfolders with images')
    parser.add_argument('--output_dir', type=Path, required=True,
                        help='Directory to save best-rated images')
    parser.add_argument('--max_size', type=int, default=1000,
                        help='Max dimension for output images (default: 1000)')
    args = parser.parse_args()

    data = pd.read_csv(args.markup, sep='\t')
    counts = count_votes(data)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for img_name, style_scores in tqdm(counts.items(), desc='Selecting best'):
        best_style = max(style_scores, key=lambda s: style_scores[s])
        src = args.images_dir / best_style / img_name
        if not src.exists():
            print(f'Warning: {src} not found, skipping')
            continue
        img = Image.open(src)
        w, h = img.size
        scale = min(args.max_size / w, args.max_size / h, 1.0)
        if scale < 1.0:
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        img.save(args.output_dir / img_name)
        saved += 1

    print(f'Saved {saved} best-rated images to {args.output_dir}')
