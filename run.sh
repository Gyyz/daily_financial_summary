#!/bin/bash
# ============================================================
# YouTube Finance Daily Summarizer - Run Script
# ============================================================
# Activates the virtual environment and runs the pipeline.
# Usage:
#   ./run.sh                  # Full pipeline
#   ./run.sh --fetch-only     # Only fetch & list today's videos
#   ./run.sh --summary-only   # Only generate summaries (skip video)
#   ./run.sh --dry-run        # Show what would be done
#   ./run.sh --health-check   # Check all backend connectivity

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# --- Activate virtual environment ---
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found. Run setup.sh first."
    exit 1
fi
source venv/bin/activate

# --- Set CUDA library paths (pip-installed NVIDIA packages) ---
PY_VERSION=$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
NVIDIA_LIB_DIR="$SCRIPT_DIR/venv/lib/python${PY_VERSION}/site-packages/nvidia"
if [ -d "$NVIDIA_LIB_DIR" ]; then
    export LD_LIBRARY_PATH="$NVIDIA_LIB_DIR/cublas/lib:$NVIDIA_LIB_DIR/cudnn/lib:${LD_LIBRARY_PATH:-}"
fi

# --- Run the pipeline, passing all arguments through ---
python main.py "$@"
