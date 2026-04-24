import torch
import torch.nn as nn
import torchvision.models as models

from .features import extract_features

class FeatureSiamese(nn.Module):
    def __init__(self, backbone=None, n_channels=1000, feature_size=6):
        super(FeatureSiamese, self).__init__()

        if backbone is None:
            backbone = models.mobilenet_v2(pretrained=False)
        self.backbone = backbone
        
        # Define a new head to process concatenated features
        self.fc = nn.Sequential(
            nn.ReLU(),
            nn.Linear(n_channels * 2 + feature_size*2, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1),
            nn.Sigmoid()  # Output a probability between 0 and 1
        )

    def forward(self, x1, x2):
        # Extract features from both images
        features1 = self.backbone(x1)
        features2 = self.backbone(x2)
        with torch.no_grad():
            feats1 = extract_features(x1)
            feats2 = extract_features(x2)
        # Concatenate the features
        combined_features = torch.cat((features1, features2, feats1, feats2), dim=1)
        
        # Pass through the fully connected layers
        probability = self.fc(combined_features)
        
        return probability