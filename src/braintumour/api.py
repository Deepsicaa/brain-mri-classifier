"""Small HTTP API over the existing classifier, plus static hosting of the React website.

Run:  uvicorn braintumour.api:app --port 8000
Then open http://localhost:8000 (after `npm run build` in frontend/), or use the Vite dev server, which proxies /api.

Every prediction runs the saved checkpoint on CPU with the preprocessing stored in that checkpoint
(the same `Predictor` used by scripts/evaluate.py and the Streamlit app). Example IDs are neutral; the
dataset label is only returned by the explicit /label endpoint.
"""
import io
import json
import time
from functools import lru_cache
from pathlib import Path
from threading import Lock

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image

from .config import CHECKPOINTS, CLASSES, DISPLAY_NAMES, PREPROCESS, REPORTS, ROOT
from .data import resolve_data_dir
from .examples import FILTERS, filter_examples, has_outcomes, load_examples
from .uploads import MAX_BYTES, SUITABILITY_NOTE, UploadProblem, decode_upload

CHECKPOINT = CHECKPOINTS / "selected.pt"
FRONTEND_DIST = ROOT / "frontend" / "dist"
SETUP_COMMANDS = [
    "python scripts/audit.py",
    "python scripts/make_splits.py",
    "python scripts/train.py --arch cnn",
    "python scripts/train.py --arch resnet18",
    "python scripts/train.py --select",
]

app = FastAPI(title="Brain MRI Classifier API", docs_url="/api/docs", openapi_url="/api/openapi.json")

_predictor = None
_predictor_lock = Lock()


def _problem(status: int, code: str, message: str, **extra):
    raise HTTPException(status_code=status, detail={"code": code, "message": message, **extra})


def get_predictor():
    global _predictor
    if not CHECKPOINT.exists():
        _problem(503, "checkpoint_missing", "No trained model found at checkpoints/selected.pt.",
                 commands=SETUP_COMMANDS)
    with _predictor_lock:
        if _predictor is None:
            import torch

            from .inference import Predictor
            torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
            _predictor = Predictor(CHECKPOINT, device="cpu")
    return _predictor


def get_data_dir() -> Path:
    try:
        return resolve_data_dir()
    except FileNotFoundError:
        _problem(503, "dataset_missing", "Dataset location unknown. Run `python scripts/audit.py` "
                                         "or set BRAINTUMOUR_DATA_DIR.")


def get_examples() -> pd.DataFrame:
    try:
        return load_examples()
    except FileNotFoundError:
        _problem(503, "splits_missing", "No split file found. Run `python scripts/audit.py` and "
                                        "`python scripts/make_splits.py`.")


def get_row(example_id: str) -> pd.Series:
    df = get_examples()
    if example_id not in df.index:
        _problem(404, "unknown_example", f"No held-out example called {example_id!r}.")
    return df.loc[example_id]


# ---------------------------------------------------------------- classifier

@app.get("/api/health")
def health():
    try:
        data_ok = resolve_data_dir().exists()
    except FileNotFoundError:
        data_ok = False
    return {"status": "ok", "checkpoint": CHECKPOINT.exists(), "dataset": data_ok,
            "splits": (REPORTS / "splits.csv").exists(), "setup_commands": SETUP_COMMANDS,
            "uploads": {"max_bytes": MAX_BYTES, "formats": ["image/jpeg", "image/png", "image/webp"],
                        "server_heic": False, "mri_suitability_check": False}}


@app.get("/api/examples")
def examples(filter: str = Query("all", pattern="^(all|correct|incorrect)$")):
    df = get_examples()
    pool = filter_examples(df, filter)
    counts = {f: int(len(filter_examples(df, f))) for f in FILTERS} if has_outcomes(df) else {"all": len(df)}
    return {"filter": filter, "has_outcomes": has_outcomes(df), "counts": counts,
            "ids": sorted(pool.example_id.tolist())}


@app.get("/api/examples/{example_id}/image")
def example_image(example_id: str):
    row = get_row(example_id)
    path = get_data_dir() / row.rel_path
    if not path.exists():
        _problem(503, "image_missing", "The dataset image for this example is not on disk.")
    # Re-encode so no file name or metadata reaches the browser; keep the original pixels and aspect ratio.
    with Image.open(path) as im:
        im = im.convert("L") if im.mode in ("L", "LA", "P", "1", "I;16") else im.convert("RGB")
        buf = io.BytesIO()
        im.save(buf, "PNG", optimize=False)
    return Response(buf.getvalue(), media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})


@app.get("/api/examples/{example_id}/prediction")
def example_prediction(example_id: str):
    row = get_row(example_id)
    predictor = get_predictor()
    path = get_data_dir() / row.rel_path
    t0 = time.perf_counter()
    out = predictor.predict_image(path)  # live CPU inference, saved preprocessing
    ms = (time.perf_counter() - t0) * 1000
    with Image.open(path) as im:
        w, h = im.size
    return {
        "id": example_id,
        "label": out["label"],
        "label_display": DISPLAY_NAMES[out["label"]],
        "scores": [{"label": c, "display": DISPLAY_NAMES[c], "score": float(out["probs"][c])} for c in CLASSES],
        "inference_ms": round(ms, 1),
        "image": {"width": w, "height": h},
        "model": {"arch": predictor.ckpt["arch"], "val_macro_f1": predictor.ckpt["extra"].get("val_macro_f1")},
    }


@app.get("/api/examples/{example_id}/label")
def example_label(example_id: str):
    row = get_row(example_id)
    return {"id": example_id, "label": row.label, "label_display": DISPLAY_NAMES[row.label]}


@app.post("/api/predict")
async def predict_upload(request: Request):
    """Classify one user-supplied image (raw request body: JPEG, PNG or WebP bytes).

    The body is read into memory only (no multipart temp files), validated by decoding, stripped of metadata,
    classified, and discarded. Nothing is written to disk and the image is never logged.
    """
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_BYTES:
        _problem(413, "too_large_file", "The image is larger than 10 MB.")
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_BYTES:
            _problem(413, "too_large_file", "The image is larger than 10 MB.")
    try:
        clean = decode_upload(bytes(body))
    except UploadProblem as e:
        _problem(e.status, e.code, e.message)
    finally:
        del body
    predictor = get_predictor()
    t0 = time.perf_counter()
    out = predictor.predict_image(clean.image)  # same checkpoint, preprocessing and class mapping as examples
    ms = (time.perf_counter() - t0) * 1000
    return {
        "label": out["label"],
        "label_display": DISPLAY_NAMES[out["label"]],
        "scores": [{"label": c, "display": DISPLAY_NAMES[c], "score": float(out["probs"][c])} for c in CLASSES],
        "inference_ms": round(ms, 1),
        "image": {"width": clean.width, "height": clean.height, "format": clean.source_format},
        "model": {"arch": predictor.ckpt["arch"], "val_macro_f1": predictor.ckpt["extra"].get("val_macro_f1")},
        "suitability": {"verified": False, "message": SUITABILITY_NOTE},
    }


# ---------------------------------------------------------------- reports

def _read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


@app.get("/api/results")
def results():
    metrics = _read_json(REPORTS / "test_metrics.json")
    if metrics is None:
        _problem(404, "results_missing", "No test evaluation found. Run `python scripts/evaluate.py`.")
    models = []
    for arch, name in [("cnn", "Small CNN"), ("resnet18", "ResNet-18 (ImageNet-pretrained)")]:
        f = REPORTS / f"train_{arch}_history.csv"
        if f.exists():
            h = pd.read_csv(f)
            b = h.loc[h.val_macro_f1.idxmax()]
            models.append({"arch": arch, "name": name, "epochs": int(len(h)), "best_epoch": int(b.epoch),
                           "val_macro_f1": float(b.val_macro_f1), "val_acc": float(b.val_acc),
                           "selected": arch == metrics["arch"],
                           "history": h[["epoch", "val_macro_f1", "val_acc", "train_loss", "val_loss"]].to_dict("records")})
    preds = REPORTS / "test_predictions.csv"
    confusions = []
    if preds.exists():
        p = pd.read_csv(preds)
        e = p[p.label != p.pred]
        for (a, b), n in e.groupby(["label", "pred"]).size().sort_values(ascending=False).items():
            confusions.append({"label": a, "pred": b, "label_display": DISPLAY_NAMES[a],
                               "pred_display": DISPLAY_NAMES[b], "count": int(n)})
    return {
        "evaluated_at": metrics["evaluated_at"], "arch": metrics["arch"], "train_info": metrics["train_info"],
        "classes": CLASSES, "display": DISPLAY_NAMES,
        "test": metrics["test"], "test_one_per_group": metrics["test_one_per_group"],
        "confusion_matrix": metrics["confusion_matrix"],
        "tumour_predicted_no_tumour": metrics["tumour_predicted_no_tumour"],
        "no_tumour_predicted_tumour": metrics["no_tumour_predicted_tumour"],
        "models": models, "confusions": confusions,
    }


@lru_cache(maxsize=1)
def _about_cached(mtime_key: str):
    loc = _read_json(REPORTS / "dataset_location.json") or {}
    m = pd.read_csv(REPORTS / "manifest.csv")
    counts = (m[m.decode_ok].groupby(["orig_label", "orig_split"]).size().unstack(fill_value=0)
              .reindex(index=CLASSES, columns=["train", "test"], fill_value=0))
    dups = pd.read_csv(REPORTS / "duplicates.csv")
    near = pd.read_csv(REPORTS / "near_duplicates.csv")
    conf = near[near.confirmed]
    s = pd.read_csv(REPORTS / "splits.csv")
    tab = pd.crosstab(s.label, s.split).reindex(index=CLASSES, columns=["train", "val", "test", "excluded"],
                                                fill_value=0)
    reasons = s.exclusion_reason.fillna("").loc[lambda x: x != ""].value_counts().to_dict()
    return {
        "dataset": {"name": "Brain Tumor MRI Dataset", "author": "Masoud Nickparvar", "license": "CC BY 4.0",
                    "kaggle_version": loc.get("kaggle_version"), "files": int(len(m)),
                    "decoded": int(m.decode_ok.sum()), "failed": int((~m.decode_ok).sum())},
        "original_counts": [{"label": c, "display": DISPLAY_NAMES[c], "train": int(counts.loc[c, "train"]),
                             "test": int(counts.loc[c, "test"])} for c in CLASSES],
        "duplicates": {"exact_groups": int(len(dups)),
                       "exact_cross_split": int(dups.kind.str.contains("cross_split").sum()),
                       "near_candidates": int(len(near)), "near_confirmed": int(len(conf)),
                       "near_confirmed_cross_split": int(conf.cross_split.sum()),
                       "near_confirmed_label_conflicts": int(conf.label_differs.sum())},
        "split_counts": [{"label": c, "display": DISPLAY_NAMES[c], **{k: int(tab.loc[c, k]) for k in tab.columns}}
                         for c in CLASSES],
        "exclusions": {k: int(v) for k, v in reasons.items()},
        "patient_ids": False,
        "preprocessing": PREPROCESS,
    }


@app.get("/api/about")
def about():
    needed = ["manifest.csv", "duplicates.csv", "near_duplicates.csv", "splits.csv"]
    if not all((REPORTS / f).exists() for f in needed):
        _problem(404, "audit_missing", "Audit reports not found. Run `python scripts/audit.py` and "
                                       "`python scripts/make_splits.py`.")
    key = "|".join(str((REPORTS / f).stat().st_mtime) for f in needed)
    return _about_cached(key)


@app.exception_handler(HTTPException)
async def _http_error(_, exc: HTTPException):
    detail = exc.detail if isinstance(exc.detail, dict) else {"code": "error", "message": str(exc.detail)}
    return JSONResponse(status_code=exc.status_code, content={"error": detail})


# ---------------------------------------------------------------- website (built React app)

@app.get("/api/{rest:path}")
def api_not_found(rest: str):
    _problem(404, "not_found", f"Unknown API path /api/{rest}")


@app.get("/{path:path}", include_in_schema=False)
def website(path: str):
    """Serve frontend/dist; unknown paths fall back to index.html so /classifier etc. load directly."""
    if not (FRONTEND_DIST / "index.html").exists():
        return JSONResponse(status_code=503, content={"error": {
            "code": "frontend_not_built", "message": "Build the website first: cd frontend && npm run build"}})
    target = (FRONTEND_DIST / path).resolve()
    if path and target.is_file() and FRONTEND_DIST.resolve() in target.parents:
        return FileResponse(target)
    return FileResponse(FRONTEND_DIST / "index.html", headers={"Cache-Control": "no-cache"})
