"""Assemble a self-contained Vercel deployment (static site + one PyTorch-free Python function).

Usage:
    python scripts/export_onnx.py --verify      # once: creates checkpoints/selected.onnx (+ .json) and checks parity
    python scripts/build_vercel.py [--out .tmp/vercel-app] [--skip-frontend-build]
    cd .tmp/vercel-app && vercel deploy --prod

Layout: public/ (built React site), api/index.py (FastAPI function), lib/ (ONNX predictor + upload validation),
model/ (ONNX + metadata), meta/ (precomputed examples, results and about JSON), public/examples/ (held-out
test images as static files, neutral names). Training images are not included. The output directory is git-ignored.
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / ".tmp" / "vercel-app"))
    ap.add_argument("--skip-frontend-build", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)

    onnx = ROOT / "checkpoints" / "selected.onnx"
    if not onnx.exists():
        raise SystemExit("Missing checkpoints/selected.onnx. Run: python scripts/export_onnx.py --verify")

    if out.exists():  # keep the .vercel link folder so redeploys go to the same project
        for child in out.iterdir():
            if child.name != ".vercel":
                shutil.rmtree(child) if child.is_dir() else child.unlink()
    out.mkdir(parents=True, exist_ok=True)

    # static site
    if not args.skip_frontend_build:
        subprocess.run(["npm", "run", "build"], cwd=ROOT / "frontend", check=True)
    shutil.copytree(ROOT / "frontend" / "dist", out / "public")

    # function + helpers
    shutil.copytree(ROOT / "deploy" / "vercel" / "api", out / "api", ignore=shutil.ignore_patterns("__pycache__"))
    for f in ["requirements.txt", "vercel.json"]:
        shutil.copy(ROOT / "deploy" / "vercel" / f, out / f)
    (out / "lib").mkdir()
    for f in ["onnx_runtime.py", "uploads.py"]:
        shutil.copy(ROOT / "src" / "braintumour" / f, out / "lib" / f)
    (out / "model").mkdir()
    shutil.copy(onnx, out / "model" / "selected.onnx")
    shutil.copy(onnx.with_suffix(".json"), out / "model" / "selected.json")

    # precomputed metadata, using the same code paths as the local API
    from braintumour import api as local_api
    from braintumour.data import resolve_data_dir
    from braintumour.examples import load_examples

    (out / "meta").mkdir()
    (out / "meta" / "results.json").write_text(json.dumps(local_api.results()))
    (out / "meta" / "about.json").write_text(json.dumps(local_api.about()))

    data_dir = resolve_data_dir()
    ex = load_examples()
    # Example images are served as static CDN files (keeps the function under Vercel's 250 MB limit).
    # The originals carry no EXIF/comments (checked), and names are neutral IDs, so nothing reveals the label.
    (out / "public" / "examples").mkdir()
    index = {}
    for example_id, r in ex.iterrows():
        name = example_id.replace(" ", "_") + Path(r.rel_path).suffix.lower()
        shutil.copy(data_dir / r.rel_path, out / "public" / "examples" / name)
        index[example_id] = {"file": name, "label": r.label,
                             "correct": None if r.correct != r.correct else bool(r.correct)}
    (out / "meta" / "examples.json").write_text(json.dumps(index))

    (out / ".vercelignore").write_text("__pycache__\n*.pyc\n")
    files = [p for p in out.rglob("*") if p.is_file() and ".vercel" not in p.parts]
    fn = sum(p.stat().st_size for p in files if p.parts[len(out.parts)] in {"api", "lib", "model", "meta"})
    print(f"Vercel bundle: {out}  ({len(files)} files; function payload {fn / 1e6:.1f} MB before dependencies; "
          f"{len(index)} held-out images)")


if __name__ == "__main__":
    main()
