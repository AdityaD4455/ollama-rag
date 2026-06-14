#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
# setup.sh — One-shot setup for the Ollama RAG Assistant
# Run once: chmod +x setup.sh && ./setup.sh
# ─────────────────────────────────────────────────────────────

set -e

echo ""
echo "╔══════════════════════════════════════════════╗"
echo "║        Ollama RAG Assistant — Setup          ║"
echo "╚══════════════════════════════════════════════╝"
echo ""

# Check Python
python_cmd=""
for cmd in python3 python; do
  if command -v "$cmd" &>/dev/null; then
    python_cmd="$cmd"
    break
  fi
done

if [ -z "$python_cmd" ]; then
  echo "❌ Python 3.9+ is required. Install from https://python.org"
  exit 1
fi

PY_VERSION=$($python_cmd -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "✅ Found Python $PY_VERSION"

# Check Ollama
if ! command -v ollama &>/dev/null; then
  echo ""
  echo "⚠️  Ollama not found. Install it from https://ollama.com/download"
  echo "   Then run: ollama serve"
  echo ""
else
  echo "✅ Ollama found"
fi

# Virtual environment
echo ""
echo "📦 Creating virtual environment…"
$python_cmd -m venv .venv

source .venv/bin/activate 2>/dev/null || source .venv/Scripts/activate 2>/dev/null

echo "📦 Installing dependencies…"
pip install --upgrade pip -q
pip install -r requirements.txt -q

echo ""
echo "✅ Dependencies installed"

# Pull recommended models
echo ""
echo "🤖 Pulling recommended Ollama models…"
echo "   (This may take a few minutes on first run)"
echo ""

ollama pull llama3.2 2>/dev/null && echo "   ✅ llama3.2 ready" || echo "   ⚠️  Could not pull llama3.2 (is Ollama running?)"
ollama pull nomic-embed-text 2>/dev/null && echo "   ✅ nomic-embed-text ready" || echo "   ⚠️  Could not pull nomic-embed-text"

# Create directories
mkdir -p data/uploads data/chroma_db config

echo ""
echo "╔══════════════════════════════════════════════╗"
echo "║           Setup Complete! 🎉                 ║"
echo "╚══════════════════════════════════════════════╝"
echo ""
echo "  To start the app:"
echo ""
echo "    1. Make sure Ollama is running: ollama serve"
echo "    2. Activate venv: source .venv/bin/activate"
echo "    3. Launch:        streamlit run app.py"
echo ""
echo "  Then open: http://localhost:8501"
echo ""
