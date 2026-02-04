#!/bin/bash

# Start FastAPI server in background
echo "Starting FastAPI server..."
cd "$(dirname "$0")"
python -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload &

echo "API server started at http://localhost:8000"
echo "API docs available at http://localhost:8000/docs"
echo ""
echo "Press Ctrl+C to stop the server"

# Wait
wait
