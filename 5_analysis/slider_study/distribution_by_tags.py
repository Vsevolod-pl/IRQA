#!/usr/bin/env python
"""
Compare Lightroom XMP slider distributions between content categories and the
full Adobe FiveK dataset.

For each (tag, slider, render) triple, the per-category distribution is
compared to the overall distribution using cosine similarity. Low similarity
means that scenes in that category tend to receive systematically different
edits for that slider.

Outputs (in --output_dir):
  - cosine_similarity_heatmap.pdf — heatmap of mean cosine similarity per
    (tag, slider) averaged across renders
  - histogram_<tag>_<slider>_<render>.pdf — overlay histograms for the top-N
    most divergent (tag, slider, render) triples
  - distribution_similarity.csv — full table of cosine similarities

Requires: adobe5k_metadata/ JSON tree + BLIP tags JSON (from blip_tagging.py).
"""

import argparse
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm.auto import tqdm
from matplotlib import pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils import load_json


KNOWN_BAD = {'WhiteBalance', 'CameraProfile', 'Version', 'SharpenDetail',
             'ToneCurve', 'ToneCurveName', 'CameraProfileDigest',
             'ColorNoiseReduction', 'AlreadyApplied'}


def load_metadata(metadata_dir):
    """Returns {scene_stem: {style: {slider: value}}}."""
    metas = {}
    for jp in Path(metadata_dir).rglob('*.json'):
        meta = load_json(jp)
        desc = meta['xmpmeta']['RDF']['Description']
        params = next(d for d in desc if 'AlreadyApplied' in d)
        metas.setdefault(jp.stem, {})[jp.parent.name] = params
    return metas


def floatify(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float('nan')


class EmpiricalPDF:
    """Discrete empirical PDF built from a sample (NaN values ignored)."""

    def __init__(self, sample):
        arr = np.array([floatify(v) for v in sample])
        arr = arr[~np.isnan(arr)]
        vals, counts = np.unique(arr, return_counts=True)
        self.vals = vals
        self.probs = counts / counts.sum()

    def __len__(self):
        return len(self.vals)

    def project_onto(self, reference):
        """
        Project this PDF onto the support of `reference`, returning a vector
        of the same length as reference.probs (zero where support doesn't overlap).
        """
        probs2 = np.zeros_like(reference.probs)
        inds = np.searchsorted(reference.vals, self.vals)
        inds = np.clip(inds, 0, len(reference.probs) - 1)
        for i, p in zip(inds, self.probs):
            probs2[i] += p
        return probs2


def cosine(a, b):
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / norm) if norm > 0 else 0.0


def compute_similarities(metas, tags_frame):
    """
    Returns a list of dicts with keys: tag, slider, render, cosine_sim, n_scenes.
    """
    all_sliders = set()
    for scene in metas:
        for style in metas[scene]:
            all_sliders.update(metas[scene][style].keys())
    all_sliders -= KNOWN_BAD

    renders = sorted({r for scene in metas for r in metas[scene]})

    # Full distribution PDFs per (render, slider)
    full_pdfs = {}
    for render in renders:
        for slider in all_sliders:
            sample = [metas[sc][render].get(slider) for sc in metas if render in metas[sc]]
            pdf = EmpiricalPDF(sample)
            if len(pdf) >= 2:
                full_pdfs[(render, slider)] = pdf

    rows = []
    for tag in tqdm(tags_frame.columns, desc='Tags'):
        tagged_scenes = tags_frame.index[tags_frame[tag]].tolist()
        if len(tagged_scenes) < 10:
            continue
        for render in renders:
            for slider in all_sliders:
                key = (render, slider)
                if key not in full_pdfs:
                    continue
                sample = [metas[sc][render].get(slider)
                          for sc in tagged_scenes if render in metas.get(sc, {})]
                tag_pdf = EmpiricalPDF(sample)
                if len(tag_pdf) < 2:
                    continue
                proj = tag_pdf.project_onto(full_pdfs[key])
                sim = cosine(full_pdfs[key].probs, proj)
                rows.append({'tag': tag, 'slider': slider, 'render': render,
                             'cosine_sim': sim, 'n_scenes': len(tagged_scenes)})
    return pd.DataFrame(rows), full_pdfs, all_sliders, renders


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata_dir', type=Path, required=True,
                        help='Root of adobe5k_metadata/ JSON tree')
    parser.add_argument('--tags', type=Path, required=True,
                        help='BLIP tags JSON (output of blip_tagging.py)')
    parser.add_argument('--output_dir', type=Path, default=Path('.'))
    parser.add_argument('--top_n', type=int, default=20,
                        help='Number of most-divergent triples to plot (default: 20)')
    parser.add_argument('--sim_threshold', type=float, default=0.9,
                        help='Cosine similarity threshold below which a triple '
                             'is considered divergent (default: 0.9)')
    parser.add_argument('--dpi', type=int, default=200)
    args = parser.parse_args()

    print('Loading metadata ...')
    metas = load_metadata(args.metadata_dir)
    print(f'  {len(metas)} scenes loaded')

    print('Loading BLIP tags ...')
    tags_raw = load_json(args.tags)
    tags_frame = (pd.DataFrame.from_dict(tags_raw, orient='index') == 'yes')
    print(f'  {len(tags_frame)} scenes × {len(tags_frame.columns)} categories')

    print('Computing cosine similarities ...')
    df, full_pdfs, all_sliders, renders = compute_similarities(metas, tags_frame)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # --- Save full table ---
    csv_path = args.output_dir / 'distribution_similarity.csv'
    df.to_csv(csv_path, index=False)
    print(f'Saved → {csv_path}')

    # --- Heatmap (mean across renders) ---
    pivot = (df.groupby(['tag', 'slider'])['cosine_sim']
               .mean()
               .unstack(fill_value=1.0))
    fig, ax = plt.subplots(figsize=(max(8, len(pivot.columns) * 0.5),
                                    max(5, len(pivot) * 0.4)), dpi=args.dpi)
    im = ax.imshow(pivot.values, aspect='auto', cmap='RdYlGn', vmin=0.7, vmax=1.0)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=9)
    plt.colorbar(im, ax=ax, label='Cosine similarity (higher = more similar to full dataset)')
    ax.set_title('Slider distribution similarity: per-category vs full dataset')
    fig.tight_layout()
    heatmap_path = args.output_dir / 'cosine_similarity_heatmap.pdf'
    fig.savefig(heatmap_path, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved → {heatmap_path}')

    # --- Per-triple histograms for most divergent cases ---
    divergent = df[df['cosine_sim'] <= args.sim_threshold].nsmallest(args.top_n, 'cosine_sim')
    print(f'\n{len(divergent)} divergent (tag, slider, render) triples '
          f'with cosine_sim ≤ {args.sim_threshold}:')

    for _, row in divergent.iterrows():
        tag, slider, render = row['tag'], row['slider'], row['render']
        tagged_scenes = tags_frame.index[tags_frame[tag]].tolist()

        full_vals = [floatify(metas[sc][render].get(slider))
                     for sc in metas if render in metas.get(sc, {})]
        tag_vals = [floatify(metas[sc][render].get(slider))
                    for sc in tagged_scenes if render in metas.get(sc, {})]
        full_vals = [v for v in full_vals if not np.isnan(v)]
        tag_vals = [v for v in tag_vals if not np.isnan(v)]

        if not full_vals or not tag_vals:
            continue

        bins = np.linspace(min(min(full_vals), min(tag_vals)),
                           max(max(full_vals), max(tag_vals)), 40)
        fig, ax = plt.subplots(figsize=(6, 3), dpi=args.dpi)
        ax.hist(full_vals, bins=bins, density=True, alpha=0.5,
                label=f'All scenes (n={len(full_vals)})')
        ax.hist(tag_vals, bins=bins, density=True, alpha=0.7,
                label=f'{tag} (n={len(tag_vals)})')
        render_label = render.replace('tiff16_', '').upper()
        ax.set_title(f'{slider} — {tag} — render {render_label}  '
                     f'(sim={row["cosine_sim"]:.3f})')
        ax.set_xlabel(slider)
        ax.set_ylabel('Density')
        ax.legend(fontsize=8)
        fig.tight_layout()
        safe = lambda s: s.replace(' ', '_').replace('/', '_')
        fname = f'histogram_{safe(tag)}_{safe(slider)}_{safe(render)}.pdf'
        out = args.output_dir / fname
        fig.savefig(out, bbox_inches='tight')
        plt.close(fig)
        print(f'  sim={row["cosine_sim"]:.3f}  {tag:<25} {slider:<25} {render}  → {fname}')
