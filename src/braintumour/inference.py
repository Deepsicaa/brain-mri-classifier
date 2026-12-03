"""CPU inference shared by the evaluation script and the Streamlit app."""
import torch

from .models import load_checkpoint
from .transforms import build_eval_transform, load_image


class Predictor:
    def __init__(self, checkpoint_path, device="cpu"):
        self.model, self.ckpt = load_checkpoint(checkpoint_path, device)
        self.device = device
        self.classes = self.ckpt["classes"]
        self.transform = build_eval_transform(self.ckpt["preprocess"])

    @torch.no_grad()
    def predict_image(self, image_or_path) -> dict:
        img = load_image(image_or_path) if not hasattr(image_or_path, "convert") else image_or_path.convert("RGB")
        x = self.transform(img).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(x), dim=1)[0].cpu().tolist()
        idx = max(range(len(probs)), key=probs.__getitem__)
        return {"label": self.classes[idx], "probs": dict(zip(self.classes, probs))}
