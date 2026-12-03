#!/usr/bin/env bash
# Build the React site if needed, then serve the website + API on one port.
# Usage: ./scripts/serve.sh            -> http://localhost:8000
#        PORT=9000 ./scripts/serve.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${PORT:-8000}"

if [ ! -x .venv/bin/python ]; then
  echo "Python env missing. Run: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e ." >&2
  exit 1
fi
if [ ! -d frontend/node_modules ]; then
  (cd frontend && npm install --no-audit --no-fund)
fi
# rebuild when there is no build or any frontend source is newer than it
if [ ! -f frontend/dist/index.html ] || [ -n "$(find frontend/src frontend/index.html -newer frontend/dist/index.html -print -quit)" ]; then
  (cd frontend && npm run build)
fi
echo "Brain MRI Classifier -> http://localhost:${PORT}"
exec .venv/bin/uvicorn braintumour.api:app --host 127.0.0.1 --port "${PORT}"
