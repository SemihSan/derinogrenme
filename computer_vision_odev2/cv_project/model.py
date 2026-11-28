import torch
from torch import nn
from torchvision.models import resnet18


def build_model():
    """32x32 CIFAR-10 için 3x3 stem; ImageNet ağırlıkları kullanılmaz."""
    model = resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def load_checkpoint(path, device="cpu"):
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved.get("architecture") != "resnet18_cifar":
        raise ValueError("Checkpoint bu projedeki ResNet-18 mimarisiyle eşleşmiyor.")
    model = build_model().to(device)
    model.load_state_dict(saved["state_dict"])
    return model.eval(), saved
