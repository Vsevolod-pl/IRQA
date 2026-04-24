import torch
import numpy as np
from torch.utils.data import DataLoader

from utils import eval_metrics


class Tester:
    def __init__(self, test_set, bs=50, device='cpu', thr=0.5, tqdm=lambda a:a, preload=True, dataloader_kwargs={}):
        self.device = device
        self.thr = thr
        self.preload = preload
        self.test_set = test_set

        if preload:
            test_loader = DataLoader(test_set, batch_size=bs, shuffle=False)
            self.test_batches = []
            for img1, img2, labels in tqdm(test_loader):
                self.test_batches.append((img1, img2, labels))
                # self.test_lbls.append(labels)
        else:
            self.test_batches = DataLoader(test_set, batch_size=bs, shuffle=False, **dataloader_kwargs)
            # for img1, img2, labels in tqdm(test_loader):
            #     self.test_lbls.append(labels)
        # self.test_lbls = np.concatenate(self.test_lbls)

    def predict(self, model, tqdm=lambda a:a):
        test_predict = []
        test_lbls = []
        model.eval()
        with torch.no_grad():
            for img1, img2, labels in tqdm(self.test_batches):
                img1, img2 = img1.to(self.device), img2.to(self.device)
                test_predict.append(model(img1, img2).squeeze().detach().cpu().numpy())
                test_lbls.append(labels.detach().cpu().numpy())
        return np.concatenate(test_predict), np.concatenate(test_lbls)

    def eval(self, model, tqdm=lambda a:a):
        test_predict, test_lbls = self.predict(model, tqdm)
        return eval_metrics(test_predict, test_lbls, data_test=self.test_set.markup, thr=self.thr)
