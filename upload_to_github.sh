#!/bin/bash
# ============================================================
# Upload project to GitHub
# Target: https://github.com/Gyyz/daily_financial_summary
# ============================================================
# Usage: chmod +x upload_to_github.sh && ./upload_to_github.sh

set -e

REPO_URL="https://github.com/Gyyz/daily_financial_summary.git"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=========================================="
echo "  Upload to GitHub"
echo "  → $REPO_URL"
echo "=========================================="

# --- Step 1: Check git config ---
if [ -z "$(git config --global user.name 2>/dev/null)" ]; then
    echo ""
    read -p "Enter your Git username: " GIT_NAME
    git config --global user.name "$GIT_NAME"
fi

if [ -z "$(git config --global user.email 2>/dev/null)" ]; then
    echo ""
    read -p "Enter your Git email: " GIT_EMAIL
    git config --global user.email "$GIT_EMAIL"
fi

echo "✓ Git user: $(git config --global user.name) <$(git config --global user.email)>"

# --- Step 2: Initialize git repo ---
if [ ! -d ".git" ]; then
    echo ""
    echo "Initializing git repository..."
    git init
    echo "✓ Git repo initialized"
else
    echo "✓ Git repo already exists"
fi

# --- Step 3: Verify .gitignore ---
if [ ! -f ".gitignore" ]; then
    echo "❌ .gitignore not found!"
    exit 1
fi
echo "✓ .gitignore exists"

# --- Step 4: Stage files ---
echo ""
echo "Staging files..."
git add -A
echo ""
echo "Files to be committed:"
git status --short
echo ""

# --- Step 5: Create initial commit ---
read -p "Proceed with commit and push? [y/N] " CONFIRM
if [[ ! "$CONFIRM" =~ ^[yY]$ ]]; then
    echo "Aborted."
    exit 0
fi

git commit -m "Initial commit: YouTube Finance Daily Summarizer

- Async pipeline: fetch → transcribe → summarize → TTS → video
- Multi-LLM backend with fallback (Ollama → Claude → OpenAI)
- GPU-accelerated whisper transcription (faster-whisper + CUDA)
- TTS support (GPT-SoVITS / edge-tts / CosyVoice)
- One-click setup (setup.sh) and run (run.sh)
- Full mock test suite (15 tests)"

echo "✓ Commit created"

# --- Step 6: Add remote and push ---
if git remote get-url origin &>/dev/null; then
    CURRENT_URL=$(git remote get-url origin)
    if [ "$CURRENT_URL" != "$REPO_URL" ]; then
        echo "Updating remote origin → $REPO_URL"
        git remote set-url origin "$REPO_URL"
    fi
else
    git remote add origin "$REPO_URL"
fi

echo ""
echo "Pushing to GitHub..."
git branch -M main
git push -u origin main

echo ""
echo "=========================================="
echo "  ✓ Done!"
echo "  https://github.com/Gyyz/daily_financial_summary"
echo "=========================================="
