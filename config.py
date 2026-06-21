"""
config.py — Configuration and constants for the Image Analyzer.

Handles API key loading, Tesseract path detection, and default settings.
Compatible with Python 3.7+.
"""

import os
import sys

# ─── Load .env file manually (to avoid python-dotenv version issues) ────────
def load_env_file():
    """Load variables from .env file into environment."""
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.isfile(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, value = line.partition("=")
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")
                    if key and value:
                        os.environ.setdefault(key, value)

load_env_file()

# ─── Gemini API Key ─────────────────────────────────────────────────────────
# Priority: environment variable > .env file
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# ─── Gemini Model ───────────────────────────────────────────────────────────
# gemini-2.0-flash is free-tier and supports vision
GEMINI_MODEL = "gemini-2.5-flash"

# ─── Gemini API Base URL ───────────────────────────────────────────────────
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models"

# ─── Tesseract OCR Path ────────────────────────────────────────────────────
# Auto-detect common installation paths on Windows
TESSERACT_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    r"C:\Users\{}\AppData\Local\Tesseract-OCR\tesseract.exe".format(
        os.getenv("USERNAME", "")
    ),
]

def get_tesseract_path():
    """Find the Tesseract executable on the system."""
    # Check if user set a custom path via environment variable
    custom_path = os.getenv("TESSERACT_PATH", "")
    if custom_path and os.path.isfile(custom_path):
        return custom_path

    # Auto-detect from common install locations
    for path in TESSERACT_PATHS:
        if os.path.isfile(path):
            return path

    # On Linux/Mac, tesseract is usually in PATH
    if sys.platform != "win32":
        return "tesseract"

    return None

TESSERACT_CMD = get_tesseract_path()

# ─── EasyOCR Settings ──────────────────────────────────────────────────────
# Languages to support (English + Hindi by default)
EASYOCR_LANGUAGES = ["en", "hi"]

# Use GPU if available (set to False to force CPU)
EASYOCR_USE_GPU = True

# ─── Supported Image Formats ───────────────────────────────────────────────
SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp", ".gif"}

# ─── Output Settings ───────────────────────────────────────────────────────
JSON_INDENT = 2
