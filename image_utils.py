"""
image_utils.py — Image loading, validation, and preprocessing.

Uses Pillow for loading and OpenCV for preprocessing to improve OCR accuracy.
"""

import os
import cv2
import numpy as np
from PIL import Image

from config import SUPPORTED_FORMATS


def validate_image_path(image_path):
    """
    Validate that the image path exists and is a supported format.

    Args:
        image_path (str): Path to the image file.

    Returns:
        str: Absolute path to the validated image.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file format is not supported.
    """
    # Convert to absolute path
    abs_path = os.path.abspath(image_path)

    # Check if file exists
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"Image not found: {abs_path}")

    # Check file extension
    _, ext = os.path.splitext(abs_path)
    if ext.lower() not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported image format: '{ext}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_FORMATS))}"
        )

    return abs_path


def load_image_pil(image_path):
    """
    Load an image using Pillow.

    Args:
        image_path (str): Path to the image file.

    Returns:
        PIL.Image.Image: The loaded image.
    """
    try:
        img = Image.open(image_path)
        img.verify()  # Verify it's a valid image
        img = Image.open(image_path)  # Re-open after verify (verify closes the file)
        return img
    except Exception as e:
        raise ValueError(f"Failed to load image: {e}")


def load_image_cv2(image_path):
    """
    Load an image using OpenCV.

    Args:
        image_path (str): Path to the image file.

    Returns:
        numpy.ndarray: The loaded image in BGR format.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"OpenCV failed to load image: {image_path}")
    return img


def preprocess_for_ocr(image_path):
    """
    Preprocess an image to improve OCR accuracy.

    Steps:
        1. Convert to grayscale
        2. Apply denoising
        3. Apply adaptive thresholding (binarization)
        4. Optional deskewing

    Args:
        image_path (str): Path to the image file.

    Returns:
        numpy.ndarray: Preprocessed image ready for OCR.
    """
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image for preprocessing: {image_path}")

    # Step 1: Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Step 2: Denoise — removes small noise while preserving edges
    denoised = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)

    # Step 3: Adaptive thresholding — handles uneven lighting
    # This converts the image to pure black & white, which OCR engines prefer
    binary = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=11,
        C=2,
    )

    return binary


def get_image_metadata(image_path):
    """
    Extract metadata from an image file.

    Args:
        image_path (str): Path to the image file.

    Returns:
        dict: Image metadata including size, format, dimensions.
    """
    abs_path = os.path.abspath(image_path)
    file_size = os.path.getsize(abs_path)

    with Image.open(abs_path) as img:
        width, height = img.size
        img_format = img.format or "Unknown"
        mode = img.mode  # RGB, RGBA, L (grayscale), etc.

    return {
        "file_path": abs_path,
        "file_name": os.path.basename(abs_path),
        "file_size_bytes": file_size,
        "file_size_mb": round(file_size / (1024 * 1024), 2),
        "format": img_format,
        "width": width,
        "height": height,
        "resolution": f"{width}x{height}",
        "color_mode": mode,
    }
