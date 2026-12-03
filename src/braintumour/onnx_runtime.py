"""PyTorch-free inference for deployment (e.g. Vercel): ONNX model + PIL/NumPy preprocessing.

Reproduces the checkpoint's saved evaluation preprocessing exactly as torchvision applies it to PIL images:
RGB -> Resize((224, 224), bilinear, antialias) [torchvision delegates to PIL.Image.resize(BILINEAR)] ->
ToTensor (/255, CHW) -> Normalize(mean, std). Parity with the PyTorch model is checked by
`scripts/export_onnx.py --verify` and tests/test_onnx.py.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image


class OnnxPredictor:
    def __init__(self, model_path, meta_path=None):
        import onnxruntime as ort

        model_path = Path(model_path)
        meta = json.loads(Path(meta_path or model_path.with_suffix(".json")).read_text())
        self.classes = meta["classes"]
        self.preprocess = meta["preprocess"]
        self.arch = meta["arch"]
        self.val_macro_f1 = meta.get("val_macro_f1")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def to_tensor(self, image: Image.Image) -> np.ndarray:
        size = self.preprocess["image_size"]
        im = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        x = np.asarray(im, dtype=np.float32) / 255.0
        x = (x - np.asarray(self.preprocess["mean"], np.float32)) / np.asarray(self.preprocess["std"], np.float32)
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    def predict_image(self, image_or_path) -> dict:
        if isinstance(image_or_path, (str, Path)):
            with Image.open(image_or_path) as im:
                image = im.convert("RGB")
        else:
            image = image_or_path
        logits = self.session.run(None, {self.input_name: self.to_tensor(image)})[0][0].astype(np.float64)
        e = np.exp(logits - logits.max())
        probs = e / e.sum()
        idx = int(probs.argmax())
        return {"label": self.classes[idx], "probs": dict(zip(self.classes, probs.tolist()))}
