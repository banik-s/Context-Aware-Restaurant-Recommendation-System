#!/bin/bash

# Start Streamlit UI
echo "Starting Streamlit UI..."
cd "$(dirname "$0")"
streamlit run src/ui/streamlit_app.py --server.port 8501 --server.address 0.0.0.0

echo "UI started at http://localhost:8501"
echo ""
echo "Press Ctrl+C to stop the UI"
