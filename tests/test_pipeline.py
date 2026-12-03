"""Fast checks of the shared pipeline. Data-dependent tests skip when the dataset/splits/checkpoint are absent."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from braintumour.config import CHECKPOINTS, CLASSES, FOLDER_TO_LABEL, PREPROCESS, REPORTS
from braintumour.inference import Predictor
from braintumour.models import build_model, load_checkpoint, save_checkpoint
from braintumour.transforms import build_eval_transform, build_train_transform

SPLITS = REPORTS / "splits.csv"
MANIFEST = REPORTS / "manifest.csv"


def test_class_mapping_is_complete_and_ordered():
    assert CLASSES == ["glioma", "meningioma", "no_tumour", "pituitary"]
    assert sorted(FOLDER_TO_LABEL.values()) == sorted(CLASSES)


@pytest.mark.parametrize("mode,size", [("L", (300, 220)), ("RGB", (512, 512)), ("RGBA", (150, 400))])
def test_eval_transform_shape_any_input(mode, size):
    img = Image.new(mode, size)
    x = build_eval_transform(PREPROCESS)(img.convert("RGB"))
    assert x.shape == (3, PREPROCESS["image_size"], PREPROCESS["image_size"])
    assert x.dtype == torch.float32


def test_eval_transform_is_deterministic_train_is_not():
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8))
    ev = build_eval_transform(PREPROCESS)
    assert torch.equal(ev(img), ev(img))
    tr = build_train_transform(PREPROCESS)
    torch.manual_seed(0)
    outs = [tr(img) for _ in range(5)]
    assert any(not torch.equal(outs[0], o) for o in outs[1:])


@pytest.mark.parametrize("arch", ["cnn", "resnet18"])
def test_checkpoint_round_trip(tmp_path, arch):
    torch.manual_seed(0)
    m = build_model(arch, pretrained=False).eval()
    p = tmp_path / f"{arch}.pt"
    save_checkpoint(p, m, arch, seed=42)
    m2, ck = load_checkpoint(p)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(m(x), m2(x), atol=1e-6)
    assert ck["classes"] == CLASSES and ck["preprocess"] == PREPROCESS and ck["seed"] == 42


@pytest.mark.skipif(not MANIFEST.exists(), reason="audit not run")
def test_manifest_reconciles():
    m = pd.read_csv(MANIFEST)
    assert m.rel_path.is_unique
    assert int(m.decode_ok.sum()) + int((~m.decode_ok).sum()) == len(m)
    assert (m.loc[~m.decode_ok, "error"].fillna("") != "").all()


@pytest.mark.skipif(not SPLITS.exists(), reason="splits not generated")
def test_splits_are_group_and_hash_disjoint():
    s = pd.read_csv(SPLITS)
    used = s[s.split != "excluded"]
    assert (used.groupby("group_id").split.nunique() == 1).all()
    assert (used.groupby("sha256").split.nunique() == 1).all()
    assert set(used[used.split == "test"].orig_split) == {"test"}
    assert set(used.split) == {"train", "val", "test"}
    # label conflicts are excluded everywhere
    assert (used.groupby("group_id").label.nunique() == 1).all()


@pytest.mark.skipif(not (CHECKPOINTS / "selected.pt").exists() or not SPLITS.exists(), reason="no selected checkpoint")
def test_end_to_end_cpu_prediction():
    from braintumour.data import resolve_data_dir
    try:
        data_dir = resolve_data_dir()
    except FileNotFoundError:
        pytest.skip("dataset location unknown")
    s = pd.read_csv(SPLITS)
    row = s[s.split == "test"].iloc[0]
    out = Predictor(CHECKPOINTS / "selected.pt", device="cpu").predict_image(Path(data_dir) / row.rel_path)
    assert out["label"] in CLASSES
    assert abs(sum(out["probs"].values()) - 1) < 1e-4
