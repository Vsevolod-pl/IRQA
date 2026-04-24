import torch
import torch.nn as nn
import torchvision.models as models

class ScoreModel(nn.Module):
    def __init__(self, backbone=None, n_channels=1000):
        super(ScoreModel, self).__init__()

        if backbone is None:
            backbone = models.mobilenet_v2(pretrained=False)
        self.backbone = backbone
        
        # Define a new head to process concatenated features
        self.fc = nn.Sequential(
            nn.ReLU(),
            nn.Linear(n_channels, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1),
            # nn.Sigmoid()  # Output a probability between 0 and 1
        )

    def predict_score(self, x):
        return self.fc(self.backbone(x))

    def forward(self, x1, x2):
        # Extract features from both images
        score1 = self.predict_score(x1)
        score2 = self.predict_score(x2)
        
        probability = 1/(1+torch.exp(score2-score1))
        
        return probability