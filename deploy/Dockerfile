# Brain MRI Classifier: website + API + CPU model in one container (Hugging Face Spaces, port 7860).
# Build context = the bundle produced by `python scripts/build_space.py`.

# ---- 1. build the React site
FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---- 2. runtime
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    BRAINTUMOUR_DATA_DIR=/app/data OMP_NUM_THREADS=2 HOME=/home/user
RUN useradd -m -u 1000 user
WORKDIR /app
COPY requirements-space.txt ./
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.0 torchvision==0.29.0 \
 && pip install -r requirements-space.txt
COPY --chown=user pyproject.toml ./
COPY --chown=user src/ src/
RUN pip install --no-deps -e .
COPY --chown=user checkpoints/ checkpoints/
COPY --chown=user reports/ reports/
COPY --chown=user data/ data/
COPY --chown=user --from=web /web/dist frontend/dist
USER user
EXPOSE 7860
# --no-access-log: upload requests are never logged (the image bytes never were; this also drops paths)
CMD ["uvicorn", "braintumour.api:app", "--host", "0.0.0.0", "--port", "7860", "--no-access-log", "--proxy-headers", "--forwarded-allow-ips", "*"]
