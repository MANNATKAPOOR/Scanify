"""
ocr_engine.py — Dual OCR engine using Tesseract + EasyOCR.

Combines two OCR engines for maximum text extraction accuracy:
  - Tesseract: Fast, great for clean printed text.
  - EasyOCR: Deep-learning based, better for handwritten/curved/noisy text.

The results from both engines are merged intelligently.
"""

import pytesseract
import easyocr
import numpy as np

from config import TESSERACT_CMD, EASYOCR_LANGUAGES, EASYOCR_USE_GPU
from image_utils import preprocess_for_ocr

# ─── Configure Tesseract path ──────────────────────────────────────────────
if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

# ─── Global EasyOCR reader (initialized lazily to save memory) ─────────────
_easyocr_reader = None


def _get_easyocr_reader():
    """
    Lazily initialize the EasyOCR reader.
    This is done once and reused — initialization downloads models on first run.
    """
    global _easyocr_reader
    if _easyocr_reader is None:
        print("  ⏳ Loading EasyOCR models (first run may download ~100MB)...")
        _easyocr_reader = easyocr.Reader(
            EASYOCR_LANGUAGES,
            gpu=EASYOCR_USE_GPU,
            verbose=False,
        )
    return _easyocr_reader


def extract_text_tesseract(image_path):
    """
    Extract text using Tesseract OCR.

    Uses preprocessed image for better accuracy.
    Config: OEM 3 (best available engine), PSM 6 (uniform block of text).

    Args:
        image_path (str): Path to the image file.

    Returns:
        dict: {
            "text": extracted text string,
            "confidence": average confidence score (0-100),
            "engine": "tesseract",
            "success": bool
        }
    """
    try:
        # Check if Tesseract is available
        if not TESSERACT_CMD:
            return {
                "text": "",
                "confidence": 0,
                "engine": "tesseract",
                "success": False,
                "error": "Tesseract not found. Install it or set TESSERACT_PATH.",
            }

        # Preprocess image for better OCR
        preprocessed = preprocess_for_ocr(image_path)

        # Tesseract config:
        #   --oem 3: Use the best OCR engine available (LSTM + Legacy)
        #   --psm 6: Assume a single uniform block of text
        custom_config = r"--oem 3 --psm 6"

        # Extract text
        text = pytesseract.image_to_string(preprocessed, config=custom_config)

        # Get detailed data for confidence scores
        data = pytesseract.image_to_data(
            preprocessed, config=custom_config, output_type=pytesseract.Output.DICT
        )

        # Calculate average confidence (ignore -1 which means no text detected)
        confidences = [int(c) for c in data["conf"] if int(c) > 0]
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0

        # Clean up the text
        cleaned_text = text.strip()

        return {
            "text": cleaned_text,
            "confidence": round(avg_confidence, 1),
            "engine": "tesseract",
            "success": True,
        }

    except Exception as e:
        return {
            "text": "",
            "confidence": 0,
            "engine": "tesseract",
            "success": False,
            "error": str(e),
        }


def extract_text_easyocr(image_path):
    """
    Extract text using EasyOCR.

    EasyOCR uses deep learning and is better at:
      - Handwritten text
      - Curved or rotated text
      - Text in noisy/complex backgrounds

    Args:
        image_path (str): Path to the image file.

    Returns:
        dict: {
            "text": extracted text string,
            "confidence": average confidence score (0-100),
            "engine": "easyocr",
            "success": bool,
            "details": list of (bbox, text, confidence) tuples
        }
    """
    try:
        reader = _get_easyocr_reader()

        # Run OCR — returns list of (bounding_box, text, confidence)
        results = reader.readtext(image_path)

        if not results:
            return {
                "text": "",
                "confidence": 0,
                "engine": "easyocr",
                "success": True,
                "details": [],
            }

        # Extract text and confidence
        texts = []
        confidences = []
        details = []

        for bbox, text, confidence in results:
            texts.append(text)
            confidences.append(confidence * 100)  # Convert to 0-100 scale
            details.append({
                "text": text,
                "confidence": round(confidence * 100, 1),
            })

        # Join all text pieces with newlines
        full_text = "\n".join(texts)
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0

        return {
            "text": full_text.strip(),
            "confidence": round(avg_confidence, 1),
            "engine": "easyocr",
            "success": True,
            "details": details,
        }

    except Exception as e:
        return {
            "text": "",
            "confidence": 0,
            "engine": "easyocr",
            "success": False,
            "error": str(e),
        }


def merge_ocr_results(tesseract_result, easyocr_result):
    """
    Intelligently merge results from both OCR engines.

    Strategy:
      - If only one engine succeeded, use that result.
      - If both succeeded, pick the one with higher confidence.
      - If confidence is similar, prefer the one with more text (likely captured more).
      - Always include both raw results for reference.

    Args:
        tesseract_result (dict): Result from Tesseract.
        easyocr_result (dict): Result from EasyOCR.

    Returns:
        dict: Merged OCR result with the best text and metadata from both.
    """
    tess_ok = tesseract_result.get("success", False) and tesseract_result.get("text", "")
    easy_ok = easyocr_result.get("success", False) and easyocr_result.get("text", "")

    # Determine the best result
    if tess_ok and easy_ok:
        tess_conf = tesseract_result["confidence"]
        easy_conf = easyocr_result["confidence"]
        tess_len = len(tesseract_result["text"])
        easy_len = len(easyocr_result["text"])

        # If confidence difference is significant (>10 points), use higher confidence
        if abs(tess_conf - easy_conf) > 10:
            best = tesseract_result if tess_conf > easy_conf else easyocr_result
        # If similar confidence, prefer longer text (captured more content)
        else:
            best = tesseract_result if tess_len >= easy_len else easyocr_result

        best_text = best["text"]
        best_engine = best["engine"]
        best_confidence = best["confidence"]

    elif tess_ok:
        best_text = tesseract_result["text"]
        best_engine = "tesseract"
        best_confidence = tesseract_result["confidence"]

    elif easy_ok:
        best_text = easyocr_result["text"]
        best_engine = "easyocr"
        best_confidence = easyocr_result["confidence"]

    else:
        best_text = ""
        best_engine = "none"
        best_confidence = 0

    return {
        "extracted_text": best_text,
        "best_engine": best_engine,
        "confidence": best_confidence,
        "tesseract_result": tesseract_result,
        "easyocr_result": easyocr_result,
        "text_found": bool(best_text),
    }


def run_ocr(image_path):
    """
    Run the full OCR pipeline: Tesseract + EasyOCR → merge results.

    This is the main function to call for text extraction.

    Args:
        image_path (str): Path to the image file.

    Returns:
        dict: Merged OCR results.
    """
    print("  🔍 Running Tesseract OCR...")
    tesseract_result = extract_text_tesseract(image_path)

    print("  🔍 Running EasyOCR...")
    easyocr_result = extract_text_easyocr(image_path)

    print("  🔗 Merging OCR results...")
    merged = merge_ocr_results(tesseract_result, easyocr_result)

    return merged
