#!/usr/bin/env python
"""Downscale all JPEG images in a folder by a given factor."""

import argparse
import cv2
from pathlib import Path
from tqdm.auto import tqdm


def downscale(src: Path, dst: Path, factor: int) -> None:
    img = cv2.imread(str(src))
    if img is None:
        print(f'Warning: could not read {src}, skipping')
        return
    h, w = img.shape[:2]
    resized = cv2.resize(img, (w // factor, h // factor))
    cv2.imwrite(str(dst), resized)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_dir', type=Path, required=True,
                        help='Folder containing images to downscale')
    parser.add_argument('--output_dir', type=Path, required=True,
                        help='Destination folder')
    parser.add_argument('--factor', type=int, default=10,
                        help='Downscale factor (default: 10)')
    parser.add_argument('--ext', type=str, default='.jpeg',
                        help='Image extension to process (default: .jpeg)')
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    images = list(args.input_dir.glob(f'*{args.ext}'))
    if not images:
        images = list(args.input_dir.glob(f'*{args.ext.upper()}'))

    for src in tqdm(images, desc='Downscaling'):
        downscale(src, args.output_dir / src.name, args.factor)

    print(f'Processed {len(images)} images → {args.output_dir}')
