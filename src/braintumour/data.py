"""Dataset location resolution and a PyTorch Dataset over the split manifest."""
import json
import os
from pathlib import Path

import pandas as pd
from torch.utils.data import Dataset

from .config import CLASSES, DATASET_LOCATION, KAGGLE_HANDLE, REPORTS
from .transforms import load_image


def download_dataset() -> Path:
    import kagglehub
    return Path(kagglehub.dataset_download(KAGGLE_HANDLE))


def resolve_data_dir(data_dir: str | None = None) -> Path:
    """Explicit dir > $BRAINTUMOUR_DATA_DIR > dataset_location.json written by the audit."""
    data_dir = data_dir or os.environ.get("BRAINTUMOUR_DATA_DIR")
    if data_dir:
        return Path(data_dir).expanduser().resolve()
    if DATASET_LOCATION.exists():
        return Path(json.loads(DATASET_LOCATION.read_text())["data_dir"])
    raise FileNotFoundError("No dataset location. Run scripts/audit.py first or pass --data-dir.")


def load_splits(path: Path = REPORTS / "splits.csv") -> pd.DataFrame:
    return pd.read_csv(path)


class MRIDataset(Dataset):
    def __init__(self, df: pd.DataFrame, data_dir: Path, transform):
        self.paths = [Path(data_dir) / p for p in df["rel_path"]]
        self.labels = [CLASSES.index(l) for l in df["label"]]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(load_image(self.paths[i])), self.labels[i]
