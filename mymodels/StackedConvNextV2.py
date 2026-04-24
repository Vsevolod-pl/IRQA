import torch
import torch.nn as nn
import timm # pip install timm

class ConvNeXtV2Stack(nn.Module):
    def __init__(self, model_name='convnextv2_nano', pretrained=True):
        super(ConvNeXtV2Stack, self).__init__()
        
        # Загружаем модель без "головы" классификации (num_classes=0)
        # Это вернет нам чистые признаки (features) вместо 1000 классов ImageNet
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        
        # --- Модификация первого слоя (Stem) для приема 6 каналов ---
        # В ConvNeXt первый слой находится в backbone.stem[0]
        old_stem = self.backbone.stem[0]
        
        # Создаем новый сверточный слой: 6 каналов на входе вместо 3
        new_stem = nn.Conv2d(
            in_channels=6, 
            out_channels=old_stem.out_channels,
            kernel_size=old_stem.kernel_size,
            stride=old_stem.stride,
            padding=old_stem.padding,
            bias=(old_stem.bias is not None)
        )

        # "Smart Weight Initialization":
        # Если мы используем предобученную модель, мы не хотим учить первый слой с нуля.
        # Мы копируем веса из RGB каналов в новые каналы, деля их на 2,
        # чтобы сохранить масштаб активаций.
        if pretrained:
            with torch.no_grad():
                # Копируем веса для первых 3 каналов (Image 1)
                new_stem.weight[:, :3, :, :] = old_stem.weight / 2
                # Копируем веса для вторых 3 каналов (Image 2)
                new_stem.weight[:, 3:, :, :] = old_stem.weight / 2
                
                if old_stem.bias is not None:
                    new_stem.bias = old_stem.bias

        # Заменяем слой в модели
        self.backbone.stem[0] = new_stem

        # Получаем размерность выходных фичей (например, 640 для Nano, 768 для Tiny)
        n_features = self.backbone.num_features

        # Ваша классификационная голова
        # Обратите внимание: вход теперь n_features, а не 1000
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1),
            nn.Sigmoid()
        )

    def forward(self, x1, x2):
        # x1, x2 shape: [Batch, 3, H, W]
        # Concatenate: [Batch, 6, H, W]
        x = torch.cat((x1, x2), dim=1)
        
        # Извлекаем признаки
        embs = self.backbone(x)
        
        # Предсказываем вероятность
        probability = self.classifier(embs)
        
        return probability

# Пример использования
if __name__ == "__main__":
    # Создаем модель (Nano - хорошая замена MobileNet, быстрая и легкая)
    model = ConvNeXtV2Stack(model_name='convnextv2_nano', pretrained=True)
    
    # Тестовый прогон
    img1 = torch.randn(2, 3, 224, 224) # Batch size 2
    img2 = torch.randn(2, 3, 224, 224)
    
    output = model(img1, img2)
    print(f"Output shape: {output.shape}") # Должно быть [2, 1]
    print(output)