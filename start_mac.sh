#!/bin/bash
set -e
cd "$(dirname "$0")"
if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
if ! command -v tesseract >/dev/null 2>&1; then
  echo "未检测到 Tesseract。请先执行：brew install tesseract tesseract-lang"
  exit 1
fi
streamlit run app.py
