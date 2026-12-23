import torch.nn as nn
from torchvision.models import densenet121, DenseNet121_Weights

from core.registry import register_model


@register_model("densenet121")
def build_densenet(cfg):
    # cfg is the model section from configs/default.yaml.
    pretrained = bool(cfg.get("pretrained", False))
    num_classes = int(cfg.get("num_classes", 1))

    weights = DenseNet121_Weights.DEFAULT if pretrained else None
    model = densenet121(weights=weights)

    # OpenCVMedicalPreprocessor outputs 3 channels.
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model
