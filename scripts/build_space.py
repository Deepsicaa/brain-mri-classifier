"""Assemble a self-contained Hugging Face Space bundle (Docker) for the website.

Usage: python scripts/build_space.py [--out .tmp/hf-space]
Copies only what the running site needs: code, frontend source, selected checkpoint, reports, and the held-out
test images (training images are not included). The output directory is git-ignored.
"""
import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT_FILES = ["splits.csv", "test_predictions.csv", "test_metrics.json", "train_cnn_history.csv",
                "train_resnet18_history.csv", "manifest.csv", "duplicates.csv", "near_duplicates.csv"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / ".tmp" / "hf-space"))
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    shutil.copy(ROOT / "deploy" / "Dockerfile", out / "Dockerfile")
    shutil.copy(ROOT / "deploy" / "requirements-space.txt", out / "requirements-space.txt")
    shutil.copy(ROOT / "deploy" / "SPACE_README.md", out / "README.md")
    shutil.copy(ROOT / "pyproject.toml", out / "pyproject.toml")
    shutil.copytree(ROOT / "src", out / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    shutil.copytree(ROOT / "frontend", out / "frontend",
                    ignore=shutil.ignore_patterns("node_modules", "dist", ".env*", "*.log"))
    (out / "checkpoints").mkdir()
    shutil.copy(ROOT / "checkpoints" / "selected.pt", out / "checkpoints" / "selected.pt")

    (out / "reports").mkdir()
    for f in REPORT_FILES:
        shutil.copy(ROOT / "reports" / f, out / "reports" / f)
    loc = json.loads((ROOT / "reports" / "dataset_location.json").read_text())
    (out / "reports" / "dataset_location.json").write_text(json.dumps(
        {"data_dir": "/app/data", "source": loc.get("source"), "kaggle_version": loc.get("kaggle_version")}, indent=2))

    src = Path(loc["data_dir"])
    test = pd.read_csv(ROOT / "reports" / "splits.csv").query("split == 'test'")
    for rel in test.rel_path:
        dst = out / "data" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src / rel, dst)

    (out / ".gitattributes").write_text("*.pt filter=lfs diff=lfs merge=lfs -text\n*.jpg filter=lfs diff=lfs merge=lfs -text\n"
                                        "*.png filter=lfs diff=lfs merge=lfs -text\n*.csv filter=lfs diff=lfs merge=lfs -text\n")
    n = sum(1 for _ in out.rglob("*") if _.is_file())
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"Space bundle: {out}  ({n} files, {size:.1f} MB, {len(test)} held-out images)")


if __name__ == "__main__":
    main()
