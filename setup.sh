#!/bin/bash
# ============================================================
# YouTube Finance Daily Summarizer - One-Click Setup
# ============================================================
# This script installs all dependencies and sets up the environment.
# Run: chmod +x setup.sh && ./setup.sh
#
# Options:
#   --cpu    Skip NVIDIA CUDA packages (CPU-only transcription)

set -e

CPU_ONLY=false
for arg in "$@"; do
    case $arg in
        --cpu) CPU_ONLY=true ;;
    esac
done

echo "=========================================="
echo "  YouTube Finance Daily - Setup"
echo "=========================================="

# --- Check Python ---
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found. Please install Python 3.10+"
    exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
PYTHON_MAJOR=$(echo "$PYTHON_VERSION" | cut -d. -f1)
PYTHON_MINOR=$(echo "$PYTHON_VERSION" | cut -d. -f2)

if [ "$PYTHON_MAJOR" -lt 3 ] || { [ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -lt 10 ]; }; then
    echo "❌ Python 3.10+ required, found $PYTHON_VERSION"
    exit 1
fi
echo "✓ Python $PYTHON_VERSION detected"

# --- Install python3-venv if needed (Debian/Ubuntu) ---
if ! python3 -m venv --help &> /dev/null; then
    echo "Installing python${PYTHON_VERSION}-venv..."
    if command -v apt &> /dev/null; then
        sudo apt install -y "python${PYTHON_VERSION}-venv"
    else
        echo "❌ python3-venv not available. Please install it manually."
        exit 1
    fi
fi

# --- Create virtual environment ---
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi
source venv/bin/activate
echo "✓ Virtual environment activated"

# --- Install Python dependencies ---
echo ""
echo "Installing Python dependencies..."
pip install --upgrade pip

if [ "$CPU_ONLY" = true ]; then
    echo "  (CPU-only mode: skipping NVIDIA CUDA packages)"
    # Install everything except nvidia-* lines
    grep -v '^nvidia-' requirements.txt | pip install -r /dev/stdin
else
    pip install -r requirements.txt
fi

# Install test dependencies
pip install pytest pytest-asyncio
echo "✓ Python packages installed"

# --- Verify CUDA libraries (GPU mode) ---
if [ "$CPU_ONLY" = false ] && command -v nvidia-smi &> /dev/null; then
    echo ""
    echo "Verifying CUDA libraries..."
    NVIDIA_LIB_DIR="$(pwd)/venv/lib/python${PYTHON_VERSION}/site-packages/nvidia"
    if [ -f "$NVIDIA_LIB_DIR/cublas/lib/libcublas.so.12" ]; then
        echo "✓ CUDA runtime libraries installed (cublas, cudnn)"
        echo "  → LD_LIBRARY_PATH is set automatically by run.sh"
    else
        echo "⚠ CUDA libraries not found. GPU transcription may fail."
        echo "  Fix: pip install nvidia-cublas-cu12 nvidia-cudnn-cu12"
    fi
fi

# --- Check system dependencies ---
echo ""
echo "Checking system dependencies..."

# FFmpeg
if command -v ffmpeg &> /dev/null; then
    echo "✓ FFmpeg found: $(ffmpeg -version 2>&1 | head -1)"
else
    echo "❌ FFmpeg not found."
    echo "   Install: sudo apt install ffmpeg  (Ubuntu/Debian)"
    echo "            brew install ffmpeg       (macOS)"
fi

# yt-dlp (should be installed via requirements.txt)
if command -v yt-dlp &> /dev/null; then
    echo "✓ yt-dlp found: $(yt-dlp --version)"
else
    echo "⚠ yt-dlp not in PATH (installed in venv)"
fi

# --- Check GPU ---
echo ""
echo "Checking GPU availability..."
if command -v nvidia-smi &> /dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -1)
    echo "✓ GPU: $GPU_NAME ($GPU_MEM)"
    if [ "$CPU_ONLY" = true ]; then
        echo "  → CPU-only mode selected. To use GPU, re-run without --cpu"
        echo "    and set config.yaml: device: cuda, compute_type: float16"
    else
        echo "  → Recommended: device: cuda, compute_type: float16 in config.yaml"
    fi
else
    echo "⚠ No NVIDIA GPU detected. Using CPU for transcription."
    echo "  → Set config.yaml: device: cpu, compute_type: int8"
fi

# --- Check Ollama ---
echo ""
echo "Checking Ollama (for local LLM)..."
if command -v ollama &> /dev/null; then
    echo "✓ Ollama found"
    # List available models
    MODELS=$(ollama list 2>/dev/null | tail -n +2 | awk '{print $1}' | paste -sd', ')
    if [ -n "$MODELS" ]; then
        echo "  Available models: $MODELS"
    else
        echo "  No models found. Pull one:"
        echo "    ollama pull qwen3.5:9b"
    fi
else
    echo "⚠ Ollama not installed."
    echo "  Install: curl -fsSL https://ollama.com/install.sh | sh"
    echo "  Then:    ollama pull qwen3.5:9b"
fi

# --- CJK Font Check ---
echo ""
echo "Checking CJK fonts for video generation..."
FONT_FOUND=false
for font_path in \
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc" \
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc" \
    "/System/Library/Fonts/PingFang.ttc" \
    "C:/Windows/Fonts/msyh.ttc"; do
    if [ -f "$font_path" ]; then
        echo "✓ CJK font found: $font_path"
        FONT_FOUND=true
        break
    fi
done
if [ "$FONT_FOUND" = false ]; then
    echo "⚠ No CJK font found. Install:"
    echo "   sudo apt install fonts-noto-cjk  (Ubuntu/Debian)"
fi

# --- Create output directory ---
mkdir -p output

# --- Run tests ---
echo ""
echo "Running tests..."
if python -m pytest tests/ -v --tb=short 2>&1; then
    echo "✓ All tests passed"
else
    echo "⚠ Some tests failed (see above)"
fi

# --- Done ---
echo ""
echo "=========================================="
echo "  Setup Complete!"
echo "=========================================="
echo ""
echo "Quick Start:"
echo "  1. Start Ollama:     ollama serve"
echo "  2. Pull LLM model:   ollama pull qwen3.5:9b"
echo "  3. Run pipeline:     ./run.sh"
echo ""
echo "Run modes:"
echo "  ./run.sh                  # Full pipeline"
echo "  ./run.sh --fetch-only     # Only fetch & list today's videos"
echo "  ./run.sh --summary-only   # Generate summaries, skip video"
echo "  ./run.sh --dry-run        # Preview without executing"
echo "  ./run.sh --health-check   # Check all backend connectivity"
echo ""
echo "For YouTube upload, place client_secrets.json in this directory."
echo "Download from: Google Cloud Console > APIs & Services > Credentials"
