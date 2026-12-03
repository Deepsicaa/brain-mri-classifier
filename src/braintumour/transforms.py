"""Single source of preprocessing for training, evaluation and the demo app."""
from PIL import Image
from torchvision import transforms as T

from .config import PREPROCESS


def load_image(path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def build_eval_transform(cfg: dict = PREPROCESS):
    size = cfg["image_size"]
    return T.Compose([
        T.Resize((size, size), interpolation=T.InterpolationMode.BILINEAR, antialias=True),
        T.ToTensor(),
        T.Normalize(cfg["mean"], cfg["std"]),
    ])


def build_train_transform(cfg: dict = PREPROCESS):
    """Eval transform plus random augmentation (training only)."""
    size = cfg["image_size"]
    return T.Compose([
        T.Resize((size, size), interpolation=T.InterpolationMode.BILINEAR, antialias=True),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        T.ColorJitter(brightness=0.15, contrast=0.15),
        T.ToTensor(),
        T.Normalize(cfg["mean"], cfg["std"]),
    ])
