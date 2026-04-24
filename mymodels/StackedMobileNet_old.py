import torch
import torch.nn as nn
import torchvision.models as models

class MobileNetStack(nn.Module):
    def __init__(self, pretrained=False):
        super(MobileNetStack, self).__init__()
        # Load a pre-trained MobileNetV2
        self.mobilenet = models.mobilenet_v2(pretrained=pretrained)

        self.mobilenet.features[0] = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False),
            nn.BatchNorm2d(32, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True),
            nn.ReLU6(inplace=True)
        )
        
        self.mobilenet.classifier = nn.Sequential(
            nn.Linear(1280, 512),  # MobileNetV2 output features: 1280 per image
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1),
            nn.Sigmoid()  # Output a probability between 0 and 1
        )

    def forward(self, x1, x2):
        # Extract features from both images
        probability = self.mobilenet(torch.cat((x1, x2), dim=1))
        
        return probability