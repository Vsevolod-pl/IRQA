import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor

class CLIP_finetune(nn.Module):
    def __init__(self, model_name="openai/clip-vit-base-patch32"):
        super(CLIP_finetune, self).__init__()
        self.clip = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)

        embedding_dim = self.clip.text_embed_dim
        self.dropout = nn.Dropout()
        self.classifier = nn.Linear(embedding_dim * 2, 1)

    def forward(self, image1, image2):
        # Get image embeddings from CLIP
        img1_emb = self.clip.get_image_features(pixel_values=image1)
        img2_emb = self.clip.get_image_features(pixel_values=image2)
        
        # Concatenate embeddings
        combined = torch.cat(
            [
                img1_emb / img1_emb.norm(dim=-1, keepdim=True),
                img2_emb / img2_emb.norm(dim=-1, keepdim=True)
            ],
            dim=-1)
        
        # Classification head
        combined = self.dropout(combined)
        logits = self.classifier(combined)
        
        return torch.sigmoid(logits).squeeze()
