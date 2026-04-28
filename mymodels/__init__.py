import timm
from torchvision import models as tmodels

from .Siamese import Siamese
from .StackedResNet import ResNetStack
try:
    from .CLIP_finetune import CLIP_finetune
    from .SiameseLIQE import SiameseLIQE
    _clip_available = True
except ModuleNotFoundError:
    _clip_available = False
from .StackedMobileNet import MobileNetStack
from .Siamese_features import FeatureSiamese
from .StackedMobileNetFeatures import FeatureMobileNetStack
from .StackedResNetFeatures import FeatureResNetStack
from .SiameseMobileNet_old import MobileNetSiamese as MobileNetSiamese_old
from .StackedMobileNet_old import MobileNetStack as MobileNetStack_old
from .StackedConvNextV2 import ConvNeXtV2Stack
from .ScoreModel import ScoreModel

def convnext_constructor(name):
    def constructor(name=name):
        return ConvNeXtV2Stack(name)
    return constructor


def siamese_convnext_constructor(name, pretrained=True):
    def constructor(name=name):
        backbone = timm.create_model(name, pretrained=pretrained, num_classes=0)
        n_features = backbone.num_features
        return Siamese(backbone, n_channels=n_features)
    return constructor


models = {
    "old_siamese_mobile_net": MobileNetSiamese_old,
    "old_stacked_mobile_net": MobileNetStack_old,
}
if _clip_available:
    models["clip_finetune"] = CLIP_finetune
    models["siamese_LIQE"]  = SiameseLIQE

for model in tmodels.list_models():
    if model.startswith('mobilenet'):
        models["siamese_"+model] = lambda name=model: Siamese(tmodels.get_model(name))
        models["score_model_"+model] = lambda name=model: ScoreModel(tmodels.get_model(name))
        models["stacked_"+model] = lambda name=model: MobileNetStack(tmodels.get_model(name))
        models["features_siamese_"+model] = lambda name=model: FeatureSiamese(tmodels.get_model(name))
        models["features_stacked_"+model] = lambda name=model: FeatureMobileNetStack(tmodels.get_model(name))

for model in tmodels.list_models():
    if model.startswith('resnet'):
        models["siamese_"+model] = lambda name=model: Siamese(tmodels.get_model(name))
        models["score_model_"+model] = lambda name=model: ScoreModel(tmodels.get_model(name))
        models["stacked_"+model] = lambda name=model: ResNetStack(tmodels.get_model(name))
        models["features_siamese_"+model] = lambda name=model: FeatureSiamese(tmodels.get_model(name))
        models["features_stacked_"+model] = lambda name=model: FeatureResNetStack(tmodels.get_model(name))
        
for model_name in timm.list_models():
    if 'convnextv2' in model_name:
        models["stacked_"+model_name] = convnext_constructor(model_name)
        models["siamese_"+model_name] = siamese_convnext_constructor(model_name)