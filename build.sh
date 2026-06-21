#!/usr/bin/env bash
# build.sh — Render build script
# Installs Tesseract OCR at the OS level, then installs Python dependencies

set -e  # Exit immediately if any command fails

echo ">>> Installing Tesseract OCR..."
apt-get update -qq
apt-get install -y -qq tesseract-ocr tesseract-ocr-hin

echo ">>> Tesseract version:"
tesseract --version

echo ">>> Installing Python dependencies..."
pip install -r requirements.txt

echo ">>> Build complete!"
