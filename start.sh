#!/usr/bin/env sh
set -eu

# Start FastAPI backend in the background
uvicorn backend.main:app --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!

# Ensure backend is cleaned up if Streamlit exits
trap 'kill "$BACKEND_PID" 2>/dev/null || true' EXIT

# Start Streamlit on Hugging Face Spaces' required port (7860)
exec streamlit run frontend/app.py --server.port 7860 --server.address 0.0.0.0
