#!/usr/bin/env python
"""
Generate pairwise comparison task files (TSV) for crowdsourcing annotation.

Each row represents a pair of images to compare. For each scene, all pairs of
rendering styles are generated. Rows with identical images (GOLDEN:result=BOTH)
serve as attention checks.

The TSV format is compatible with Yandex Toloka and similar platforms.
"""

import os
import argparse
import pandas as pd
from pathlib import Path


def gen_tsv(base_url, style_folders, image_names, include_original_url=None):
    """Generate all pairwise comparison rows for a set of images and styles.

    Args:
        base_url: Public URL prefix; images are at {base_url}/{style}/{name}.
        style_folders: List of rendering style folder names.
        image_names: List of image filenames.
        include_original_url: If set, also pair each style against this URL prefix
            (used for adding a "neutral" original comparison).

    Returns:
        DataFrame with columns INPUT:image_left, INPUT:image_right, GOLDEN:result.
    """
    pairs = []
    for name in image_names:
        for i, first_fold in enumerate(style_folders):
            if include_original_url:
                pairs.append((
                    f'{base_url}/{first_fold}/{name}',
                    f'{include_original_url}/{name}',
                    None,
                ))
            else:
                for second_fold in style_folders[i + 1:]:
                    pairs.append((
                        f'{base_url}/{first_fold}/{name}',
                        f'{base_url}/{second_fold}/{name}',
                        None,
                    ))

    if include_original_url:
        golden = [(f'{include_original_url}/{n}', f'{include_original_url}/{n}', 'BOTH')
                  for n in image_names]
    else:
        golden = [(f'{base_url}/{fold}/{n}', f'{base_url}/{fold}/{n}', 'BOTH')
                  for n in image_names for fold in style_folders]

    all_rows = [(l, r, g) for l, r, g in pairs + golden]
    return pd.DataFrame(all_rows, columns=['INPUT:image_left', 'INPUT:image_right', 'GOLDEN:result'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images_dir', type=Path, required=True,
                        help='Local directory containing style subfolders with images')
    parser.add_argument('--base_url', type=str, required=True,
                        help='Public URL prefix where images are hosted '
                             '(e.g. https://example.com/images/batch1)')
    parser.add_argument('--output', type=Path, required=True,
                        help='Output TSV file path')
    parser.add_argument('--original_url', type=str, default=None,
                        help='URL prefix for a separate "original/neutral" style to pair against all others')
    args = parser.parse_args()

    style_folders = sorted([d for d in os.listdir(args.images_dir)
                             if (args.images_dir / d).is_dir()])
    if not style_folders:
        raise ValueError(f'No subdirectories found in {args.images_dir}')

    image_names = sorted(os.listdir(args.images_dir / style_folders[0]))

    df = gen_tsv(
        base_url=args.base_url,
        style_folders=style_folders,
        image_names=image_names,
        include_original_url=args.original_url,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, sep='\t', index=False)
    print(f'Wrote {len(df)} rows ({len(df) - len(image_names) * len(style_folders)} comparison pairs) '
          f'to {args.output}')
