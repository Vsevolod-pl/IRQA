import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pyiqa
import torch
import argparse
import numpy as np
import pandas as pd
from PIL import Image
from pypiqe import piqe
import imageio.v3 as iio
from pathlib import Path
from abc import ABC, abstractmethod
import torchvision.transforms as transforms
from piq import TVLoss, BRISQUELoss, CLIPIQA
try:
    import LARIQA.scripts.inference as LARIQA_infer
    _lariqa_available = True
except ModuleNotFoundError:
    _lariqa_available = False

from mydatasets import load_img2batchfold
from utils import eval_metrics

def np2tensor(img: np.ndarray):
    img_tensor = torch.tensor(np.transpose(img, (2, 0, 1))) / 255
    return img_tensor.unsqueeze(0)


class Metric(ABC):
    def __init__(self):
        pass

    @abstractmethod
    def __call__(self, path2img):
        pass


class PiqeMetric(Metric):
    def __init__(self, device=None):
        super().__init__()
        self.model = piqe
        if device is not None:
            pass

    def __call__(self, path2img: str | Path):
        img = iio.imread(path2img)
        return self.model(img)[0]


class ClipMetric(Metric):
    def __init__(self, device='cuda:0'):
        super().__init__()
        self.device = device
        self.model = CLIPIQA().to(device)

    @torch.inference_mode()
    def __call__(self, path2img: str | Path):
        img = iio.imread(path2img)
        img = np2tensor(img).to(self.device)
        return self.model(img).item()


class LiqeMetric(Metric):
    def __init__(self, device='cuda:0'):
        super().__init__()
        self.device = device
        self.model = pyiqa.create_metric('liqe', as_loss=False).to(device)

    @torch.inference_mode()
    def __call__(self, path2img: str | Path):
        return self.model(str(path2img)).item()


class BrisqueMetric(Metric):
    def __init__(self, device='cuda:0'):
        super().__init__()
        self.device = device
        self.model = BRISQUELoss().to(device)

    @torch.inference_mode()
    def __call__(self, path2img: str | Path):
        img = iio.imread(path2img)
        img = np2tensor(img).to(self.device)
        return self.model(img).item()


class TvMetric(Metric):
    def __init__(self, device='cuda:0'):
        super().__init__()
        self.device = device
        self.model = TVLoss().to(device)

    @torch.inference_mode()
    def __call__(self, path2img: str | Path):
        img = iio.imread(path2img)
        img = np2tensor(img).to(self.device)
        return self.model(img).item()


class ArniqaMetric(Metric):
    def __init__(self, device='cuda:0'):
        super().__init__()
        self.device = device
        self.model = torch.hub.load(repo_or_dir="miccunifi/ARNIQA",
                                    source="github",
                                    model="ARNIQA",
                                    regressor_dataset="kadid10k")
        self.model.eval().to(device)

        self.preprocess = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    @torch.inference_mode()
    def __call__(self, path2img: str | Path):
        # Load and convert image
        img = Image.open(path2img).convert("RGB")

        # Get half-scale image
        img_ds = transforms.Resize((img.size[1] // 2, img.size[0] // 2))(img)

        # Preprocess images
        img = self.preprocess(img).unsqueeze(0).to(self.device)
        img_ds = self.preprocess(img_ds).unsqueeze(0).to(self.device)

        # Compute quality score
        score = self.model(img, img_ds, return_embedding=False,
                           scale_score=True)
        return score.item()

class LariqaMetric(Metric):
    def __init__(self, device='cuda:0',
                 path2model='mymodels/weights/lariqa.pt',
                 use_kan=True):
        if not _lariqa_available:
            raise ImportError(
                'LARIQA package not found. '
                'Install it from the LAR-IQA git repository and provide --lariqa_weights.'
            )
        super().__init__()
        self.device = device
        self.model = LARIQA_infer.load_model(path2model, use_kan, device)

    @torch.inference_mode()
    def __call__(self, path2img: str | Path):
        img_a, img_s = LARIQA_infer.preprocess_image(path2img, 'RGB', self.device)
        return LARIQA_infer.infer(self.model, img_a, img_s)


metric_database = {
    'PIQE': PiqeMetric,
    'LIQE': LiqeMetric,
    'CLIP_IQA': ClipMetric,
    'BRISQUE': BrisqueMetric,
    'TV': TvMetric,
    'ARNIQA': ArniqaMetric,
    'LARIQA': LariqaMetric,
}

def sigmoid(x):
    return 1/(1+np.exp(-x))

def set_of_images(markup, dataset_path):
    img_paths = set()
    img2batchfold = load_img2batchfold(dataset_path)
    for idx in range(len(markup)):
        img_name = markup.name[idx]
        img_paths.add(f'{img2batchfold[img_name]}/{markup.left[idx]}/{img_name}')
        img_paths.add(f'{img2batchfold[img_name]}/{markup.right[idx]}/{img_name}')
    return img_paths

def eval_iqa_metrics(test_markup, dataset_path, device='cuda:0', lariqa_weights=None):
    y_test_probs = test_markup.mos.to_numpy()
    img_paths = set_of_images(test_markup, dataset_path)

    active_metrics = dict(metric_database)
    if lariqa_weights is None:
        active_metrics.pop('LARIQA', None)

    def _build(name, cls):
        if name == 'LARIQA':
            return cls(device=device, path2model=lariqa_weights)
        return cls(device)

    metric_fns = {name: _build(name, cls) for name, cls in active_metrics.items()}
    precalculated_scores = dict()
    for metric_name, metric_fn in metric_fns.items():
        precalculated_scores[metric_name] = {('/'.join(Path(img_path).parts[-2:])):metric_fn(img_path) for img_path in img_paths}

    predicts = {name: [] for name in active_metrics}
    for i in range(len(test_markup)):
        left = f'{test_markup.left[i]}/{test_markup.name[i]}'
        right = f'{test_markup.right[i]}/{test_markup.name[i]}'
        for name in active_metrics:
            predicts[name].append(precalculated_scores[name][left] - precalculated_scores[name][right])

    predicts = {name: np.array(arr) for name, arr in predicts.items()}
    result = dict()
    for name in predicts:
        test_predict = sigmoid(predicts[name])
        tmp_mets = eval_metrics(test_predict, y_test_probs)
        if tmp_mets['Spearmanr'] < 0.:
            test_predict = sigmoid(-predicts[name])
        result[name] = {
            'predictions': test_predict,
            'metrics': eval_metrics(test_predict, y_test_probs, data_test=test_markup)
        }
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="evaluate")
    parser.add_argument('--device', type=str, default='cuda:0', help='Device to use (e.g., cuda:0, cpu)')
    parser.add_argument('--markup', type=Path, required=True, help='Path to .csv processed markup file')
    parser.add_argument('-d', '--dataset_path', type=Path, required=True, help='Path to folder with images')
    parser.add_argument('--lariqa_weights', type=Path, default=None,
                        help='Path to LARIQA .pt weights (omit to skip LARIQA)')
    parser.add_argument('-P', '--preload', action='store_true', help='Preload images to RAM')
    parser.add_argument('--output', type=Path, default=None,
                        help='Save metrics table to this CSV file (optional)')
    args = parser.parse_args()
    test_markup = pd.read_csv(args.markup)

    preds_n_metrics = eval_iqa_metrics(
        test_markup,
        args.dataset_path,
        device=args.device,
        lariqa_weights=args.lariqa_weights)

    metricnames2tablenames = {
        'Accuracy(0.5)': 'Accuracy',
        'BT Spearman per scene': 'Spearman',
        'BT Kendall per scene': 'Kendall',
        'Top 1 accuracy': 'Top 1 accuracy',
    }
    rows = {}
    for name, entry in preds_n_metrics.items():
        print(name + ':', entry['metrics'])
        rows[name] = {new: entry['metrics'][old] for old, new in metricnames2tablenames.items() if old in entry['metrics']}

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame.from_dict(rows, orient='index').to_csv(args.output)
        print(f'Saved → {args.output}')
