import torch
import torch.nn as nn
import torchvision.models as models

class MobileNetStack(nn.Module):
    def __init__(self, mobilenet=None):
        super(MobileNetStack, self).__init__()
        
        if mobilenet is None:
            mobilenet = models.mobilenet_v2(pretrained=False)
        self.mobilenet = mobilenet

        n_channels = self.mobilenet.features[0][0].out_channels
        
        self.mobilenet.features[0] = nn.Sequential(
            nn.Conv2d(6, n_channels, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False),
            nn.BatchNorm2d(n_channels, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True),
            nn.ReLU6(inplace=True)
        )

        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Linear(1000, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1),
            nn.Sigmoid()
        )

    def forward(self, x1, x2):
        # Extract features from both images
        embs = self.mobilenet(torch.cat((x1, x2), dim=1))
        probability = self.classifier(embs)
        
        return probability