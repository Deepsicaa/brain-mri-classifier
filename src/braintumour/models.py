"""Model definitions and checkpoint I/O (weights + class map + preprocessing + seed together)."""
import torch
from torch import nn
from torchvision import models as tvm

from .config import CLASSES, PREPROCESS


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int = len(CLASSES)):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


def build_model(arch: str, pretrained: bool = True, num_classes: int = len(CLASSES)) -> nn.Module:
    if arch == "cnn":
        return SmallCNN(num_classes)
    if arch == "resnet18":
        weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = tvm.resnet18(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    raise ValueError(f"Unknown arch {arch!r}")


def save_checkpoint(path, model, arch, seed, extra=None):
    torch.save({
        "arch": arch,
        "state_dict": model.state_dict(),
        "classes": list(CLASSES),
        "class_to_idx": {c: i for i, c in enumerate(CLASSES)},
        "preprocess": dict(PREPROCESS),
        "seed": seed,
        "extra": extra or {},
    }, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["arch"], pretrained=False, num_classes=len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


def pick_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
