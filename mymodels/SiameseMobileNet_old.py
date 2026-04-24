import torch
import torch.nn as nn
import torchvision.models as models

class MobileNetSiamese(nn.Module):
    def __init__(self, pretrained=False):
        super(MobileNetSiamese, self).__init__()
        # Load a pre-trained MobileNetV2
        self.mobilenet = models.mobilenet_v2(pretrained=pretrained)
        
        # Remove the final classification layer
        self.mobilenet.classifier = nn.Identity()  # Remove the last layer
        
        # Define a new head to process concatenated features
        self.fc = nn.Sequential(
            nn.Linear(1280 * 2, 512),  # MobileNetV2 output features: 1280 per image
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1),
            nn.Sigmoid()  # Output a probability between 0 and 1
        )

    def forward(self, x1, x2):
        # Extract features from both images
        features1 = self.mobilenet(x1)
        features2 = self.mobilenet(x2)
        
        # Concatenate the features
        combined_features = torch.cat((features1, features2), dim=1)
        
        # Pass through the fully connected layers
        probability = self.fc(combined_features)
        
        return probability