import torch
import torch.nn as nn
import torchvision.models as models

class ResNetStack(nn.Module):
    def __init__(self, resnet=None, n_channels=1000):
        super(ResNetStack, self).__init__()
        
        if resnet is None:
            resnet = models.resnet34(pretrained=False)
        self.resnet = resnet

        conv1 = self.resnet.conv1
        self.resnet.conv1 = nn.Conv2d(6, conv1.out_channels, kernel_size=conv1.kernel_size, stride=conv1.stride, padding=conv1.padding, bias=False)
        
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Linear(n_channels, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1),
            nn.Sigmoid()
        )

    def forward(self, x1, x2):
        # Extract features from both images
        embs = self.resnet(torch.cat((x1, x2), dim=1))
        probability = self.classifier(embs)
        
        return probability