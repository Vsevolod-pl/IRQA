import torch
import numpy as np
import clip
import random
from itertools import product
import torch.nn.functional as F
import torch.nn as nn
from torchvision.transforms.v2 import Normalize

from transformers import CLIPModel, AutoTokenizer, AutoProcessor

dists = ['jpeg2000 compression', 'jpeg compression', 'white noise', 'gaussian blur', 'fastfading', 'fnoise', 'contrast', 'lens', 'motion', 'diffusion', 'shifting',
         'color quantization', 'oversaturation', 'desaturation', 'white with color', 'impulse', 'multiplicative',
         'white noise with denoise', 'brighten', 'darken', 'shifting the mean', 'jitter', 'noneccentricity patch',
         'pixelate', 'quantization', 'color blocking', 'sharpness', 'realistic blur', 'realistic noise',
         'underexposure', 'overexposure', 'realistic contrast change', 'other realistic']

scenes = ['animal', 'cityscape', 'human', 'indoor', 'landscape', 'night', 'plant', 'still_life', 'others']
qualitys = ['bad', 'poor', 'fair', 'good', 'perfect']

type2label = {'jpeg2000 compression':0, 'jpeg compression':1, 'white noise':2, 'gaussian blur':3, 'fastfading':4, 'fnoise':5, 'contrast':6, 'lens':7, 'motion':8,
              'diffusion':9, 'shifting':10, 'color quantization':11, 'oversaturation':12, 'desaturation':13,
              'white with color':14, 'impulse':15, 'multiplicative':16, 'white noise with denoise':17, 'brighten':18,
              'darken':19, 'shifting the mean':20, 'jitter':21, 'noneccentricity patch':22, 'pixelate':23,
              'quantization':24, 'color blocking':25, 'sharpness':26, 'realistic blur':27, 'realistic noise':28,
              'underexposure':29, 'overexposure':30, 'realistic contrast change':31, 'other realistic':32}

dist_map = {'jpeg2000 compression':'jpeg2000 compression', 'jpeg compression':'jpeg compression',
                   'white noise':'noise', 'gaussian blur':'blur', 'fastfading': 'jpeg2000 compression', 'fnoise':'noise',
                   'contrast':'contrast', 'lens':'blur', 'motion':'blur', 'diffusion':'color', 'shifting':'blur',
                   'color quantization':'quantization', 'oversaturation':'color', 'desaturation':'color',
                   'white with color':'noise', 'impulse':'noise', 'multiplicative':'noise',
                   'white noise with denoise':'noise', 'brighten':'overexposure', 'darken':'underexposure', 'shifting the mean':'other',
                   'jitter':'spatial', 'noneccentricity patch':'spatial', 'pixelate':'spatial', 'quantization':'quantization',
                   'color blocking':'spatial', 'sharpness':'contrast', 'realistic blur':'blur', 'realistic noise':'noise',
                   'underexposure':'underexposure', 'overexposure':'overexposure', 'realistic contrast change':'contrast', 'other realistic':'other'}

map2label = {'jpeg2000 compression':0, 'jpeg compression':1, 'noise':2, 'blur':3, 'color':4,
             'contrast':5, 'overexposure':6, 'underexposure':7, 'spatial':8, 'quantization':9, 'other':10}

dists_map = ['jpeg2000 compression', 'jpeg compression', 'noise', 'blur', 'color', 'contrast', 'overexposure',
            'underexposure', 'spatial', 'quantization', 'other']

scene2label = {'animal':0, 'cityscape':1, 'human':2, 'indoor':3, 'landscape':4, 'night':5, 'plant':6, 'still_life':7,
               'others':8}


class LIQE(nn.Module):
    def __init__(self, ckpt):
        super(LIQE, self).__init__()
        # self.model, preprocess = clip.load("ViT-B/32", jit=False, device='cpu')
        model_name="openai/clip-vit-base-patch32"
        self.model = CLIPModel.from_pretrained(model_name)
        self.processor = AutoProcessor.from_pretrained(model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        checkpoint = torch.load(ckpt)
        self.model.load_state_dict(checkpoint)
        
        texts = [f"a photo of a {c} with {d} artifacts, which is of {q} quality" for q, c, d in product(qualitys, scenes, dists_map)]
        joint_texts = tokenizer(texts, padding=True, return_tensors="pt")

        with torch.no_grad():
            text_features = self.model.get_text_features(**joint_texts)
            text_features = text_features / text_features.norm(dim=1, keepdim=True)
        self.register_buffer('text_features', text_features)
        self.step = 32
        self.num_patch = 15
        self.normalize = Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))

    def get_features(self, x):
        # xprocs = self.processor(images=x, return_tensors="pt", do_rescale=False)['pixel_values']
        
        batch_size = x.size(0)
        x = self.normalize(x)
        x = x.unfold(2, 224, self.step).unfold(3, 224, self.step).permute(0, 2, 3, 1, 4, 5).reshape(batch_size, -1, 3, 224, 224)

        sel_step = x.size(0) // self.num_patch
        sel = torch.zeros(self.num_patch)
        for i in range(self.num_patch):
            sel[i] = sel_step * i
        sel = sel.long()
        x = x[:, sel, ...]
        x = x.reshape(batch_size*self.num_patch, x.shape[2], x.shape[3], x.shape[4])
        #num_patch = x.size(1)
        #x = x.view(-1, x.size(2), x.size(3), x.size(4))
        # print('in_feats: ', x.shape)
        # print(xprocs.shape, x.shape)
        # print((xprocs-x).abs().max())
        image_features = self.model.get_image_features(x)
        # print('out_feats: ', image_features.shape)

        # normalized features
        return image_features / image_features.norm(dim=1, keepdim=True)

    def get_logits(self, image_features, batch_size):
        logit_scale = self.model.logit_scale.exp()
        logits_per_image = logit_scale * image_features @ self.text_features.t()

        logits_per_image = logits_per_image.view(batch_size, self.num_patch, -1)
        logits_per_image = logits_per_image.mean(1)
        return F.softmax(logits_per_image, dim=1)


    def forward(self, x):
        batch_size = x.size(0)
        image_features = self.get_features(x)

        # cosine similarity as logits
        logits_per_image = self.get_logits(image_features, batch_size)

        logits_per_image = logits_per_image.view(-1, len(qualitys), len(scenes), len(dists_map))
        
        logits_quality = logits_per_image.sum(3).sum(2)

        similarity_scene = logits_per_image.sum(3).sum(1)
        similarity_distortion = logits_per_image.sum(1).sum(1)
        distortion_index = similarity_distortion.argmax(dim=1)
        scene_index = similarity_scene.argmax(dim=1)

        scene = [scenes[s] for s in scene_index]
        distortion = [dists_map[d] for d in distortion_index]

        quality = 1 * logits_quality[:, 0] + 2 * logits_quality[:, 1] + 3 * logits_quality[:, 2] + \
                             4 * logits_quality[:, 3] + 5 * logits_quality[:, 4]

        return quality, scene, distortion

if __name__ == '__main__':
    with torch.no_grad():
        device = 'cuda:0'#'cuda:0' if torch.cuda.is_available() else 'cpu'
        ckpt = './converted.pth'
        liqe = LIQE(ckpt).to(device)

        x = torch.rand(2,3,1024,1024).to(device)
        q, s, d = liqe(x)
        print(q, s, d)