import torch
import torch.nn as nn
import torchvision.models as models

from .features import extract_features

class FeatureResNetStack(nn.Module):
    def __init__(self, resnet=None, n_channels=1000, feature_size=6):
        super(FeatureResNetStack, self).__init__()
        
        if resnet is None:
            resnet = models.resnet34(pretrained=False)
        self.resnet = resnet

        conv1 = self.resnet.conv1
        self.resnet.conv1 = nn.Conv2d(6, conv1.out_channels, kernel_size=conv1.kernel_size, stride=conv1.stride, padding=conv1.padding, bias=False)
        
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Linear(n_channels + feature_size*2, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1),
            nn.Sigmoid()
        )

    def forward(self, x1, x2):
        # Extract features from both images
        with torch.no_grad():
            feats1 = extract_features(x1)
            feats2 = extract_features(x2)
        embs = self.resnet(torch.cat((x1, x2), dim=1))
        embs2 = torch.cat((embs, feats1, feats2), dim=1)
        probability = self.classifier(embs2)
        
        return probability