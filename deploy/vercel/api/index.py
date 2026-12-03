"""Vercel serverless API for the Brain MRI Classifier (PyTorch-free).

Same endpoints and JSON shapes as src/braintumour/api.py, so the React site works unchanged:
  GET  /api/health                       GET /api/examples?filter=all|correct|incorrect
  GET  /api/examples/{id}/image          GET /api/examples/{id}/prediction     GET /api/examples/{id}/label
  POST /api/predict  (raw JPEG/PNG/WebP)  GET /api/results                      GET /api/about

Inference: ONNX export of the selected checkpoint + the same preprocessing implemented in PIL/NumPy
(parity with PyTorch verified on all held-out slices by scripts/export_onnx.py --verify).
Uploads are read into memory only, validated by decoding, stripped of metadata, classified and discarded.
Nothing is written to disk or logged.
"""
import io
import json
import sys
import time
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Query, Request
import urllib.request
from functools import lru_cache

from fastapi.responses import JSONResponse, RedirectResponse, Response
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lib"))  # helpers live outside api/ (every .py in api/ would become a function)

from onnx_runtime import OnnxPredictor  # noqa: E402
from uploads import SUITABILITY_NOTE, UploadProblem, decode_upload  # noqa: E402
MODEL = ROOT / "model" / "selected.onnx"
META = ROOT / "meta"
DATA = ROOT / "data"  # optional local copy; on Vercel the example images are static files under /examples/
VERCEL_BODY_LIMIT = int(4.5 * 1024 * 1024)  # platform request-body limit
DISPLAY = {"glioma": "Glioma", "meningioma": "Meningioma", "no_tumour": "No tumour", "pituitary": "Pituitary tumour"}
SETUP = ["python scripts/export_onnx.py --verify", "python scripts/build_vercel.py"]

app = FastAPI(title="Brain MRI Classifier API (Vercel)", docs_url="/api/docs", openapi_url="/api/openapi.json")
_examples = json.loads((META / "examples.json").read_text())  # {id: {file, label, correct}}
_ids = sorted(_examples)
_predictor = None
_lock = Lock()


def _problem(status, code, message, **extra):
    raise HTTPException(status_code=status, detail={"code": code, "message": message, **extra})


@app.exception_handler(HTTPException)
async def _http_error(_, exc: HTTPException):
    detail = exc.detail if isinstance(exc.detail, dict) else {"code": "error", "message": str(exc.detail)}
    return JSONResponse(status_code=exc.status_code, content={"error": detail})


def predictor() -> OnnxPredictor:
    global _predictor
    if not MODEL.exists():
        _problem(503, "checkpoint_missing", "The model file is missing from this deployment.", commands=SETUP)
    with _lock:
        if _predictor is None:
            _predictor = OnnxPredictor(MODEL)
    return _predictor


def row(example_id: str) -> dict:
    if example_id not in _examples:
        _problem(404, "unknown_example", f"No held-out example called {example_id!r}.")
    return _examples[example_id]


def _scores(out):
    return [{"label": c, "display": DISPLAY[c], "score": float(out["probs"][c])} for c in predictor().classes]


@app.get("/api/health")
def health():
    return {"status": "ok", "checkpoint": MODEL.exists(), "dataset": True, "splits": True, "setup_commands": SETUP,
            "runtime": "onnx",
            "uploads": {"max_bytes": VERCEL_BODY_LIMIT, "formats": ["image/jpeg", "image/png", "image/webp"],
                        "server_heic": False, "mri_suitability_check": False}}


@app.get("/api/examples")
def examples(filter: str = Query("all", pattern="^(all|correct|incorrect)$")):
    def pick(f):
        if f == "all":
            return _ids
        want = f == "correct"
        return [i for i in _ids if _examples[i]["correct"] is want]
    return {"filter": filter, "has_outcomes": True, "counts": {f: len(pick(f)) for f in ("all", "correct", "incorrect")},
            "ids": pick(filter)}


def _origin(request: Request) -> str:
    host = request.headers.get("x-forwarded-host") or request.headers.get("host")
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme
    return f"{proto}://{host}"


@lru_cache(maxsize=256)
def _fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=10) as r:  # noqa: S310 - same-deployment static file
        return r.read()


def example_bytes(request: Request, file: str) -> bytes:
    """Example images are static files (metadata-free originals, neutral names). Read the same bytes the browser sees."""
    local = DATA / file
    if local.exists():
        return local.read_bytes()
    try:
        return _fetch(f"{_origin(request)}/examples/{file}")
    except Exception:
        _problem(503, "image_missing", "The example image could not be loaded.")


@app.get("/api/examples/{example_id}/image")
def example_image(example_id: str):
    return RedirectResponse(f"/examples/{row(example_id)['file']}", status_code=307,
                            headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/examples/{example_id}/prediction")
def example_prediction(example_id: str, request: Request):
    r = row(example_id)
    p = predictor()
    with Image.open(io.BytesIO(example_bytes(request, r["file"]))) as im:
        image = im.convert("RGB")
        w, h = im.size
    t0 = time.perf_counter()
    out = p.predict_image(image)
    ms = (time.perf_counter() - t0) * 1000
    return {"id": example_id, "label": out["label"], "label_display": DISPLAY[out["label"]], "scores": _scores(out),
            "inference_ms": round(ms, 1), "image": {"width": w, "height": h},
            "model": {"arch": p.arch, "val_macro_f1": p.val_macro_f1}}


@app.get("/api/examples/{example_id}/label")
def example_label(example_id: str):
    r = row(example_id)
    return {"id": example_id, "label": r["label"], "label_display": DISPLAY[r["label"]]}


@app.post("/api/predict")
async def predict_upload(request: Request):
    body = await request.body()
    try:
        clean = decode_upload(body)
    except UploadProblem as e:
        _problem(e.status, e.code, e.message)
    finally:
        del body
    p = predictor()
    t0 = time.perf_counter()
    out = p.predict_image(clean.image)
    ms = (time.perf_counter() - t0) * 1000
    return {"label": out["label"], "label_display": DISPLAY[out["label"]], "scores": _scores(out),
            "inference_ms": round(ms, 1),
            "image": {"width": clean.width, "height": clean.height, "format": clean.source_format},
            "model": {"arch": p.arch, "val_macro_f1": p.val_macro_f1},
            "suitability": {"verified": False, "message": SUITABILITY_NOTE}}


@app.get("/api/results")
def results():
    return json.loads((META / "results.json").read_text())


@app.get("/api/about")
def about():
    return json.loads((META / "about.json").read_text())


@app.api_route("/api/{rest:path}", methods=["GET", "POST"])
def not_found(rest: str):
    _problem(404, "not_found", f"Unknown API path /api/{rest}")
