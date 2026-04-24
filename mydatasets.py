import os
import torch
import random
import torchvision
from PIL import Image
from pathlib import Path
from torch.utils.data import Dataset
from torchvision.transforms.v2 import functional as transforms


def load_img2batchfold(path2dataset):
    img2batchfold = dict()
    for p in Path(path2dataset).rglob('*'):
        img2batchfold[p.name] = str(p.parent.parent.resolve())
    return img2batchfold


def transform_adobe5k(img):
    if img.shape[1] == 1000:
        img = torch.transpose(img, 2, 1)
    if img.shape[0] >= 600:
        img = transforms.center_crop(img, (600, 1000))
    else:
        img = transforms.resize(img, (600, 1000))
    return img


def read_img(path):
    return torchvision.transforms.functional.pil_to_tensor(Image.open(path))


class Adobe5kDataset(Dataset):
    def __init__(self, markup, transform=None, path2batchfold=None, randomise=False,
                 preload=False, preload_transform=None, device='cpu', tqdm=lambda a:a,
                 augmentation=None):
        self.markup = markup
        self.transform = transform
        self.img2batchfold = load_img2batchfold(path2batchfold)
        self.randomise = randomise
        self.preload = preload
        self.device = device
        self.preload_transform = preload_transform
        self.augmentation = augmentation

        if preload:
            img_paths = set()
            for idx in range(len(self.markup)):
                img_name = self.markup.name[idx]
                img_paths.add(f'{self.img2batchfold[img_name]}/{self.markup.left[idx]}/{img_name}')
                img_paths.add(f'{self.img2batchfold[img_name]}/{self.markup.right[idx]}/{img_name}')
            self.imgs = []
            self.img2idx = dict()
            for i, img_path in tqdm(list(enumerate(img_paths))):
                img = torchvision.io.decode_image(img_path)
                if self.preload_transform is not None:
                    img = self.preload_transform(img)
                self.imgs.append(img.to(self.device))
                self.img2idx[img_path] = i
            # self.imgs = torch.stack(self.imgs)


    def __len__(self):
        return len(self.markup)


    def __getitem__(self, idx):
        img_name = self.markup.name[idx]
        img1_path = f'{self.img2batchfold[img_name]}/{self.markup.left[idx]}/{img_name}'
        img2_path = f'{self.img2batchfold[img_name]}/{self.markup.right[idx]}/{img_name}'
        label = self.markup.mos[idx]
        if self.randomise:
            if random.randint(0, 1):
                img1_path, img2_path = img2_path, img1_path
                label = 1.- label

        if self.preload:
            img1 = self.imgs[self.img2idx[img1_path]]
            img2 = self.imgs[self.img2idx[img2_path]]
        else:
            img1 = torchvision.io.decode_image(img1_path)
            img2 = torchvision.io.decode_image(img2_path)

        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)

        if self.augmentation:
            img1, img2 = self.augmentation(img1, img2)
        return img1, img2, label


class AnyDataset(Dataset):
    def __init__(self, markup, transform=None, randomise=False, preload=False, tqdm=lambda a:a):
        self.markup = markup
        self.transform = transform
        self.randomise = randomise
        self.preload = preload

        if preload:
            img_paths = set()
            for idx in range(len(self.markup)):
                img_name = self.markup.name[idx]
                img_paths.add(self.markup.left)
                img_paths.add(self.markup.right)
            self.imgs = []
            self.img2idx = dict()
            for i, img_path in tqdm(list(enumerate(img_paths))):
                self.imgs.append(read_img(img_path))
                self.img2idx[img_path] = i
            # self.imgs = torch.stack(self.imgs)


    def __len__(self):
        return len(self.markup)


    def __getitem__(self, idx):
        img1_path = self.markup.left[idx]
        img2_path = self.markup.right[idx]
        label = self.markup.mos[idx]
        if self.randomise:
            if random.randint(0, 1):
                img1_path, img2_path = img2_path, img1_path
                label = 1. - label

        if self.preload:
            img1 = self.imgs[self.img2idx[img1_path]]
            img2 = self.imgs[self.img2idx[img2_path]]
        else:
            img1 = read_img(img1_path)
            img2 = read_img(img2_path)

        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)

        return img1, img2, label