import torch
import torch.nn as nn
from pathlib import Path

if __name__ == '__main__':
    from LIQE import LIQE
else:
    from .LIQE import LIQE


PARENTFOLDER = Path(__file__).parent.resolve()


class SiameseLIQE(nn.Module):
    def __init__(self, ckpt=None):
        super(SiameseLIQE, self).__init__()

        if ckpt is None:
            ckpt = str(PARENTFOLDER/'converted.pth')

        self.LIQE = LIQE(ckpt)
        n_channels = 495
        
        # Define a new head to process concatenated features
        self.fc = nn.Sequential(
            nn.Linear(n_channels * 2, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, 896),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(896, 768),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(768, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid()  # Output a probability between 0 and 1
        )

    def forward(self, x1, x2):
        # print('input: ', x1.shape)
        # print(x1.dtype)
        with torch.no_grad():
            batch_size = x1.size(0)
            features1 = self.LIQE.get_logits(self.LIQE.get_features(x1), batch_size)
            features2 = self.LIQE.get_logits(self.LIQE.get_features(x2), batch_size)
        # print(features1.shape)
        # Concatenate the features
        combined_features = torch.cat((features1, features2), dim=1)
        # Pass through the fully connected layers
        probability = self.fc(combined_features)
        
        return probability

if __name__ == '__main__':
    with torch.no_grad():
        device = 'cuda:0'#'cuda:0' if torch.cuda.is_available() else 'cpu'
        ckpt = './converted.pth'
        model = SiameseLIQE().to(device)

        x = torch.randn(50,3,224,224).to(device)
        y = torch.randn(50,3,224,224).to(device)
        pred = model(x, y)
        print(pred)