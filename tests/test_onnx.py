"""The ONNX deployment model must match the PyTorch checkpoint (labels identical, scores within 1e-4)."""
from pathlib import Path

import pandas as pd
import pytest

from braintumour.config import CHECKPOINTS, REPORTS

ONNX = CHECKPOINTS / "selected.onnx"
pytest.importorskip("onnxruntime")


@pytest.mark.skipif(not ONNX.exists() or not (CHECKPOINTS / "selected.pt").exists(), reason="no ONNX export")
def test_onnx_matches_pytorch_on_held_out_sample():
    from braintumour.data import resolve_data_dir
    from braintumour.inference import Predictor
    from braintumour.onnx_runtime import OnnxPredictor
    from braintumour.uploads import decode_upload
    try:
        data = resolve_data_dir()
    except FileNotFoundError:
        pytest.skip("dataset location unknown")
    pt, ox = Predictor(CHECKPOINTS / "selected.pt", device="cpu"), OnnxPredictor(ONNX)
    rels = pd.read_csv(REPORTS / "splits.csv").query("split == 'test'").rel_path.iloc[::50]
    for rel in rels:
        path = Path(data) / rel
        a = pt.predict_image(path)
        b = ox.predict_image(decode_upload(path.read_bytes()).image)  # upload path, as on Vercel
        assert a["label"] == b["label"]
        assert max(abs(a["probs"][c] - b["probs"][c]) for c in a["probs"]) < 1e-4
