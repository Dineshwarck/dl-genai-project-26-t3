#!/bin/bash
set -e

echo "1. Ensuring ONNX models are present..."
python scripts/fetch_onnx_only.py

echo "2. Starting FastAPI backend on port 8000..."
uvicorn app.main:app --host 0.0.0.0 --port 8000 &

echo "3. Waiting for API /health..."
for i in $(seq 1 30); do
  if python -c "import requests; r = requests.get('http://127.0.0.1:8000/health', timeout=2); exit(0 if r.status_code == 200 else 1)" 2>/dev/null; then
    echo "API is healthy!"
    break
  fi
  sleep 2
done

echo "4. Starting Streamlit UI on port 7860..."
exec streamlit run ui/app.py --server.port 7860 --server.address 0.0.0.0 --server.headless true