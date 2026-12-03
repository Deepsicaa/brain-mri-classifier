"""Shared constants. Class order defines the model's output indices."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
CHECKPOINTS = ROOT / "checkpoints"
DATASET_LOCATION = REPORTS / "dataset_location.json"

KAGGLE_HANDLE = "masoudnickparvar/brain-tumor-mri-dataset"

# Canonical labels (model output order) and the on-disk folder names that map to them.
CLASSES = ["glioma", "meningioma", "no_tumour", "pituitary"]
FOLDER_TO_LABEL = {
    "glioma": "glioma",
    "meningioma": "meningioma",
    "notumor": "no_tumour",
    "pituitary": "pituitary",
}
DISPLAY_NAMES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "no_tumour": "No tumour",
    "pituitary": "Pituitary tumour",
}
SPLIT_FOLDERS = {"Training": "train", "Testing": "test"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

SEED = 42

PREPROCESS = {
    "image_size": 224,
    "color_mode": "RGB",
    "resize": "direct_resize_to_square",
    "interpolation": "bilinear",
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}
