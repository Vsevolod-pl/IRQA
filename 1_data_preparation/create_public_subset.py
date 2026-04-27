#!/usr/bin/env python
"""
Extract a random N-scene subset from the full annotated dataset.

Selects scenes that have a complete set of annotations (--min_votes non-BOTH
annotation rows per scene), then randomly samples --n_scenes of them.
Copies images and XMP metadata for selected scenes, and writes a cleaned TSV
with relative image paths (stripping any URL prefixes).
"""

import argparse
import random
import shutil
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm


def count_meaningful_lines(name: str, lines: list[str]) -> int:
    return sum(1 for line in lines if name in line and line.split('\t')[3].strip() != 'BOTH')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--markups', type=Path, nargs='+', required=True,
                        help='One or more annotation result TSV files')
    parser.add_argument('--images_dir', type=Path, required=True,
                        help='Root directory with style subfolders (tiff16_a … original)')
    parser.add_argument('--metadata_dir', type=Path, default=None,
                        help='Root directory with XMP metadata JSON files (optional)')
    parser.add_argument('--output_dir', type=Path, required=True,
                        help='Destination directory for the subset')
    parser.add_argument('--n_scenes', type=int, default=100,
                        help='Number of scenes to select (default: 100)')
    parser.add_argument('--min_votes', type=int, default=375,
                        help='Minimum non-BOTH annotation rows per scene (default: 375)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    # Load all markup lines and identify image names
    all_lines = []
    for p in args.markups:
        with open(p) as f:
            all_lines += f.readlines()

    all_frames = [pd.read_csv(p, sep='\t') for p in args.markups]
    combined = pd.concat(all_frames, ignore_index=True)

    names_raw = set(combined['INPUT:image_left'].dropna()) | set(combined['INPUT:image_right'].dropna())
    all_names = list(set(n.split('/')[-1].strip() for n in names_raw))

    # Select scenes with complete annotations
    print('Counting annotations per scene…')
    good_names = [n for n in tqdm(all_names)
                  if count_meaningful_lines(n, all_lines) >= args.min_votes]
    print(f'{len(good_names)} scenes with ≥{args.min_votes} votes')

    if len(good_names) < args.n_scenes:
        raise ValueError(f'Only {len(good_names)} complete scenes, but --n_scenes={args.n_scenes}')

    selected = random.sample(good_names, args.n_scenes)
    selected_set = set(selected)

    # Write subset markup (relative paths, no ASSIGNMENT:link column)
    subset_lines = [all_lines[0]]
    for line in all_lines[1:]:
        if any(name in line for name in selected_set):
            subset_lines.append(line)

    markup_out = args.output_dir / 'raw_markup.tsv'
    markup_out.parent.mkdir(parents=True, exist_ok=True)
    with open(markup_out, 'w') as f:
        f.writelines(subset_lines)

    df = pd.read_csv(markup_out, sep='\t')
    df['INPUT:image_left'] = df['INPUT:image_left'].apply(
        lambda s: '/'.join(str(s).split('/')[-2:]) if pd.notna(s) else s)
    df['INPUT:image_right'] = df['INPUT:image_right'].apply(
        lambda s: '/'.join(str(s).split('/')[-2:]) if pd.notna(s) else s)
    if 'ASSIGNMENT:link' in df.columns:
        df.drop(columns=['ASSIGNMENT:link'], inplace=True)
    df.to_csv(markup_out, sep='\t', index=False)

    # Copy images
    styles = [d.name for d in args.images_dir.iterdir() if d.is_dir()]
    for style in styles:
        (args.output_dir / 'images' / style).mkdir(parents=True, exist_ok=True)
    for name in tqdm(selected, desc='Copying images'):
        for style in styles:
            src = args.images_dir / style / name
            if src.exists():
                shutil.copy(src, args.output_dir / 'images' / style / name)

    # Copy metadata
    if args.metadata_dir and args.metadata_dir.exists():
        for style in [d.name for d in args.metadata_dir.iterdir() if d.is_dir()]:
            (args.output_dir / 'adobe5k_metadata' / style).mkdir(parents=True, exist_ok=True)
        for name in tqdm(selected, desc='Copying metadata'):
            stem = Path(name).stem
            for style in ['tiff16_a', 'tiff16_b', 'tiff16_c', 'tiff16_d', 'tiff16_e']:
                src = args.metadata_dir / style / f'{stem}.json'
                if src.exists():
                    shutil.copy(src, args.output_dir / 'adobe5k_metadata' / style / f'{stem}.json')

    print(f'Subset of {len(selected)} scenes written to {args.output_dir}')
