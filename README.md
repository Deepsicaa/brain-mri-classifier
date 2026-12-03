# Brain MRI tumour classifier: educational demo

An educational image classifier that assigns one of four **dataset labels** to a 2D brain MRI slice: glioma, meningioma, pituitary tumour or no tumour. It uses PyTorch, torchvision, scikit-learn and Streamlit, and was trained on Masoud Nickparvar's [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Kaggle, CC BY 4.0).

> **Not a medical device.** This is a portfolio and learning project. Its outputs are limited to the four labels of one public dataset, and it must not be used for diagnosis.

## Results

All numbers below come from completed runs on 2026-11-29 (Apple M4, MPS for training, CPU for evaluation). Dataset: Kaggle version 2.

**Model selection (validation, n=553)**: `reports/model_selection.md`

| model | best epoch | val macro-F1 | val accuracy |
|---|---|---|---|
| Small CNN (from scratch, 25 epochs) | 25 | 0.933 | 0.926 |
| **ResNet-18 (ImageNet-pretrained, 12 epochs), selected** | 10 | **0.975** | 0.978 |

The CNN's validation score was unstable in early epochs (see `reports/training_curves.png`). It settled once the learning rate annealed.

**Held-out test set, evaluated once (n=1,592)**: `reports/evaluation.md`

| | accuracy | macro-F1 |
|---|---|---|
| All kept test images | **0.922** | **0.922** |
| One image per content group (n=1,182) | 0.906 | 0.863 |

| class | recall | precision | support |
|---|---|---|---|
| Glioma | 0.824 | 0.994 | 398 |
| Meningioma | 0.889 | 0.921 | 395 |
| No tumour | 0.995 | 0.819 | 400 |
| Pituitary tumour | 0.980 | 0.990 | 399 |

![Confusion matrix](reports/confusion_matrix.png)

**Main failure: 88 tumour images (7.4% of tumour test images) were predicted as "no tumour"**: 47 glioma, 39 meningioma and 2 pituitary, many at high confidence. Most of those shown are axial T2/FLAIR-style slices with visible lesions. The likely cause is the source confound described under Limitations; see `reports/error_review.md`. Validation (0.975) is clearly higher than test (0.922), which suggests validation shares more source style with training than the test set does.

## Quick start (macOS / Linux, Python 3.10+)

```bash
cd "Brain tumour classifier"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### 1. Audit the dataset

```bash
python scripts/audit.py                                   # downloads via kagglehub (no credentials needed for this public dataset)
python scripts/audit.py --data-dir /path/to/brain-tumor-mri-dataset   # or use an existing local copy (contains Training/ and Testing/)
```

Outputs in `reports/`: `audit.md` (summary), `manifest.csv` (one row per file, including failed decodes), `class_counts.csv`, `sample_grid.png`, `duplicates.csv`, `near_duplicates.csv` and `near_duplicate_review.png`. The script asserts that manifest rows equal the files discovered and that decoded plus failed equals the row count. The downloaded files are never modified.

### 2. Create the split

```bash
python scripts/make_splits.py --seed 42 --val-frac 0.15
```

Writes `reports/splits.csv` (one row per image with `split` ∈ train / val / test / excluded, `group_id` and `exclusion_reason`) and `reports/splits_summary.md`. Group disjointness is asserted.

### 3. Train both models

```bash
python scripts/train.py --arch cnn --smoke-test        # one batch: shapes, labels, finite loss, checkpoint reload
python scripts/train.py --arch resnet18 --smoke-test
python scripts/train.py --arch cnn                     # 25 epochs, small CNN from scratch
python scripts/train.py --arch resnet18                # 12 epochs, ImageNet-pretrained ResNet-18
python scripts/train.py --select                       # best validation macro-F1 -> checkpoints/selected.pt
```

The device is picked automatically (CUDA → Apple MPS → CPU). Each checkpoint stores the weights, class-index mapping, preprocessing config, seed and training info.

### 4. Evaluate once on the held-out test set

```bash
python scripts/evaluate.py      # refuses to overwrite an existing evaluation unless --force
```

Outputs: `reports/evaluation.md`, `test_metrics.json`, `test_predictions.csv`, `confusion_matrix.png`, `test_errors.png` and `test_tumour_as_no_tumour.png`. The manual error analysis is in `reports/error_review.md`.

### 5. Open the website (primary demo)

```bash
./scripts/serve.sh
```

Then open **http://localhost:8000**. The script builds the React site if needed (`frontend/dist`), then serves the website and its API from one FastAPI process. You need Node.js 18 or newer for the build (tested with Node 25).

| Route | What it shows |
|---|---|
| `/` | Landing page with the scroll-driven particle brain (static version for reduced motion or no WebGL) |
| `/classifier` | Three input tabs. **Try an example**: pick a held-out slice by neutral ID, filter all / correct / incorrect, then reveal the dataset label. **Upload from gallery**: one JPEG/PNG/WebP up to 10 MB, chosen or dragged in. **Use camera**: live capture with Capture / Retake / Use photo, falling back to the device camera app. Uploads and captures are reviewed first (Rotate / Replace / Clear / Run classifier) and stay on the device until Run. |
| `/results` | Test metrics, per-class table, confusion matrix, common errors, model selection and training curves |
| `/about` | Dataset, audit findings, split counts, model details and limitations |

Deep links such as `http://localhost:8000/classifier?filter=incorrect&slice=0012` load directly. Every prediction runs the saved checkpoint on CPU with the preprocessing stored in it (`braintumour.inference.Predictor`, the same code used by `scripts/evaluate.py`). The API (`src/braintumour/api.py`, docs at `/api/docs`) never sends file names. The dataset label only comes from the explicit reveal endpoint. If `checkpoints/selected.pt` is missing, the classifier page shows the commands to create it.

**Uploads and camera captures** (`POST /api/predict`, raw image bytes):
- The server reads the image into memory only (no temp files), decodes it to check the real format (JPEG, PNG or WebP), and checks size (≤ 10 MB) and pixel dimensions (32–8000 px per side, ≤ 40 MP). It applies EXIF orientation, drops all metadata, and rejects blank or corrupt images. The image is never saved or logged.
- It uses the same checkpoint, preprocessing and class mapping as the examples. Uploading a held-out image gives identical scores to the example viewer (`tests/test_uploads.py`).
- **No MRI suitability check exists.** The app says so beside every upload result, and does not offer "Reveal dataset label" for uploads.
- HEIC/HEIF: the server can't decode it (Pillow without `pillow-heif`). Browsers that can open HEIC (Safari) convert it on the device; other browsers explain how to export a JPEG.
- The camera needs a secure context. Live preview works on `http://localhost` and over HTTPS. Opened from a phone over plain `http://<your-ip>:8000`, it falls back to the device camera app.

**Developing the frontend** (hot reload; Vite proxies `/api` to port 8000):

```bash
# Terminal 1: API
source .venv/bin/activate
uvicorn braintumour.api:app --port 8000 --reload

# Terminal 2: site
cd frontend
npm install
npm run dev        # http://localhost:5173
npm run build      # type-check + production build into frontend/dist
```

**Theme.** Colours, type, spacing and radii are defined once in `frontend/src/theme/tokens.css`, with a JS mirror in `tokens.ts` for the WebGL and SVG code. `base.css` holds the shared components: buttons, panels, dropdowns, segmented controls, score bars, tables, tooltips, loading, empty and error states, and focus rings. `layout.css` holds the one header and footer. New pages inherit all of it by using these classes inside `.page > .container`.

**Streamlit (alternative UI).** `streamlit run app/streamlit_app.py` still works and uses the same palette (`.streamlit/config.toml`) and the same example and filter logic (`braintumour.examples`). The React site is the primary interface.

### Checks

```bash
python -m pytest -q
```

The tests cover the class mapping, transform shapes and determinism, checkpoint round-trips, manifest reconciliation, split group and hash disjointness, and an end-to-end CPU prediction. Data-dependent tests skip if the audit, splits or checkpoint are missing.

## Deploying to Vercel

PyTorch (~630 MB) is too large for a Vercel function (250 MB limit). So the Vercel build runs an **ONNX export of the same checkpoint** with onnxruntime, and reimplements the saved preprocessing in PIL/NumPy. On all 1,592 held-out slices it matches PyTorch: identical labels, scores within 1e-5 (`scripts/export_onnx.py --verify`, `tests/test_onnx.py`).

```bash
source .venv/bin/activate
pip install onnx onnxruntime onnxscript        # export tooling (local only)
python scripts/export_onnx.py --verify         # checkpoints/selected.onnx + parity check on every test slice
python scripts/build_vercel.py                 # assembles .tmp/vercel-app
cd .tmp/vercel-app && vercel deploy --prod     # first time: `vercel login`
```

The bundle contains:
- `public/`: the built site, plus the 1,592 held-out images as static files with neutral names. They carry no metadata.
- `api/index.py`: one FastAPI function with the same endpoints as the local API.
- `lib/`, `model/` and `meta/`: the ONNX predictor and upload validation, the ONNX model, and precomputed example, results and about data.

Training images are not deployed. The function is about 45 MB, plus about 158 MB of dependencies.

Vercel limits request bodies to 4.5 MB, and the API advertises this limit. Larger images (the site allows up to 10 MB) are shrunk or re-encoded in the browser before upload. The review step shows exactly what will be sent and says when this happened.

Hugging Face Spaces alternative (full PyTorch, Docker): `python scripts/build_space.py` assembles `.tmp/hf-space` with `deploy/Dockerfile`.

## Training on a Kaggle GPU instead

`notebooks/kaggle_train.ipynb` runs the same scripts on Kaggle. Add the dataset as an input, then either upload this repo as a private dataset or set `REPO_GIT_URL`. It writes `outputs.zip`; unzip it into the repo root to get `checkpoints/selected.pt` and `reports/`.

## Obtaining the selected checkpoint

Checkpoints are kept out of Git (`checkpoints/` is ignored). To reproduce one, run steps 1–3 locally (about 35 minutes on an Apple M4 with MPS: CNN ~45 s/epoch, ResNet-18 ~36 s/epoch) or use the Kaggle notebook. Training is seeded (`--seed 42`), but GPU/MPS kernels are not bit-deterministic, so the numbers can differ slightly between runs.

## Project layout

```
src/braintumour/   config.py (labels, preprocessing), transforms.py (shared preprocessing), data.py,
                   models.py (SmallCNN, ResNet-18, checkpoint I/O), inference.py (Predictor used by eval & app), plots.py
scripts/           audit.py, make_splits.py, train.py, evaluate.py
src/braintumour/api.py   FastAPI layer: /api/examples, /prediction, /label, /results, /about; serves frontend/dist
src/braintumour/examples.py  neutral example IDs + correct/incorrect filters (shared by API and Streamlit)
app/               streamlit_app.py (alternative UI)
frontend/          React + TypeScript + Vite site: src/theme/ (tokens, base, layout), src/pages/ (Landing, Classifier,
                   Results, About, NotFound), src/components/ (header, dropdown, score bars, charts, states),
                   src/brain/ (particle brain: generateBrain.ts, BrainScene.ts, scroll.ts, StaticBrain.tsx)
scripts/serve.sh   build the site if needed and serve site + API on http://localhost:8000
notebooks/         kaggle_train.ipynb
tests/             test_pipeline.py
docs/              patient_id_evidence.md (documentation check, included in the audit report)
reports/           generated audit, split, training and evaluation reports
```

## What the audit found, and how the split handles it

See `reports/audit.md` and `reports/splits_summary.md` for full details.

- **Version 2 of the dataset**, 7,200 JPEGs, 1,400 train and 400 test per class. All 7,200 decode, and none conflict at byte level.
- **Exact duplicates:** 153 groups, all within a single split.
- **Re-encoded, flipped and rotated copies of the same picture cross train and test.** They were found with pHash under eight flips/rotations and confirmed by pixel correlation ≥ 0.95, plus a visual check. Most are in the no-tumour class (Br35H). The dataset notes say overlap was eliminated, which is true only at the byte level.
- **Label conflicts:** near-identical images carry different labels (glioma↔meningioma, meningioma↔pituitary). All 29 affected files are excluded from every split.
- **No reliable patient identifiers** exist in the download or the documentation (`docs/patient_id_evidence.md`). Patient identity is never inferred from filenames.
- **Split:** the supplied test set is kept, minus 8 label-conflict files. 1,708 training images that duplicate a test image are removed. Validation comes from a seeded `StratifiedGroupKFold` over content groups. Training ends up imbalanced (no-tumour is the smallest class), so it uses class-weighted cross-entropy.

## Limitations

- **Image-level results.** With no patient IDs, slices from the same patient or scan can sit in both training and test. Unconfirmed near-duplicate candidates are not grouped. Real-world performance would be lower.
- **Source confound.** No-tumour images come from a different source (Br35H; mostly axial FLAIR/T2 slices) than most tumour images (figshare; mostly contrast-enhanced T1 slices). A model can reach high scores partly by recognising source or sequence style rather than pathology.
- The model always picks one of the four dataset labels, even for images unlike the training data.
