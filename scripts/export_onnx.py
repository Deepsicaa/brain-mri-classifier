"""Export the selected PyTorch checkpoint to ONNX (for PyTorch-free deployment) and verify parity.

Usage: python scripts/export_onnx.py [--verify]
Writes checkpoints/selected.onnx and checkpoints/selected.json (class order, preprocessing, model info).
--verify compares ONNX (PIL/NumPy preprocessing) against PyTorch (torchvision preprocessing) on every
held-out test slice and fails if any label differs or any score differs by more than 1e-4.
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from braintumour.config import CHECKPOINTS, REPORTS
from braintumour.data import resolve_data_dir
from braintumour.models import load_checkpoint

ONNX = CHECKPOINTS / "selected.onnx"
META = CHECKPOINTS / "selected.json"
TOL = 1e-4


def export():
    model, ckpt = load_checkpoint(CHECKPOINTS / "selected.pt", device="cpu")
    size = ckpt["preprocess"]["image_size"]
    dummy = torch.randn(1, 3, size, size)
    torch.onnx.export(model, (dummy,), str(ONNX), input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=18, dynamo=False)
    META.write_text(json.dumps({"arch": ckpt["arch"], "classes": ckpt["classes"], "preprocess": ckpt["preprocess"],
                                "seed": ckpt["seed"], "val_macro_f1": ckpt["extra"].get("val_macro_f1"),
                                "source_checkpoint": "selected.pt"}, indent=2))
    with torch.no_grad():
        ref = model(dummy).numpy()
    from braintumour.onnx_runtime import OnnxPredictor
    p = OnnxPredictor(ONNX)
    out = p.session.run(None, {p.input_name: dummy.numpy()})[0]
    print(f"exported {ONNX.name} ({ONNX.stat().st_size / 1e6:.1f} MB); same-tensor max |Δlogit| = {np.abs(out - ref).max():.2e}")


def verify():
    from braintumour.inference import Predictor
    from braintumour.onnx_runtime import OnnxPredictor
    pt = Predictor(CHECKPOINTS / "selected.pt", device="cpu")
    ox = OnnxPredictor(ONNX)
    data = resolve_data_dir()
    test = pd.read_csv(REPORTS / "splits.csv").query("split == 'test'")
    worst, mism = 0.0, 0
    for rel in test.rel_path:
        a = pt.predict_image(data / rel)
        b = ox.predict_image(data / rel)
        mism += a["label"] != b["label"]
        worst = max(worst, max(abs(a["probs"][c] - b["probs"][c]) for c in a["probs"]))
    print(f"parity on {len(test)} held-out slices: label mismatches = {mism}, max |Δscore| = {worst:.2e}")
    if mism or worst > TOL:
        raise SystemExit("ONNX parity check FAILED")
    print("ONNX parity check passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    export()
    if args.verify:
        verify()
