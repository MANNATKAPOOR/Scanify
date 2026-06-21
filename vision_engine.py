"""
vision_engine.py — AI-powered image analysis using Google Gemini Vision.

Uses the Gemini REST API directly (no SDK needed) — compatible with Python 3.7+.
Sends the image to Google's Gemini 2.0 Flash model (free tier) with a
structured prompt to get detailed analysis.
"""

import json
import re
import base64
import os

# Use requests for the REST API call (compatible with Python 3.7+)
import requests

from config import GEMINI_API_KEY, GEMINI_MODEL, GEMINI_API_URL


# ─── MIME type mapping ──────────────────────────────────────────────────────
MIME_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".bmp": "image/bmp",
    ".tiff": "image/tiff",
    ".tif": "image/tiff",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


# ─── The structured prompt we send to Gemini ────────────────────────────────
ANALYSIS_PROMPT = """You are an expert image analysis AI, similar to Google Lens.
Analyze the provided image thoroughly and return your analysis in the following JSON format.
Be detailed, accurate, and specific. Do NOT include markdown code fences in your response — return raw JSON only.

{
  "image_description": "A detailed 3-5 sentence description of what the image shows, including setting, context, and notable details.",

  "detected_objects": [
    {"name": "object name", "confidence": "high/medium/low"},
    ...
  ],

  "people_detected": {
    "count": 0,
    "details": "Description of people if any (age range, activity, etc.) or 'No people detected'"
  },

  "text_in_image": "Any text visible in the image (signs, labels, documents, etc.) or 'No text detected'",

  "keywords": ["keyword1", "keyword2", "keyword3", "...up to 10 relevant keywords"],

  "category": "The primary category: Document, Food, Vehicle, Nature, Technology, Medical, Architecture, Art, Sports, Fashion, Animal, Person/Portrait, Landscape, Shopping/Product, Education, Entertainment, Other",

  "subcategory": "A more specific subcategory (e.g., 'Italian Restaurant Menu' under Food)",

  "logos_and_brands": ["List of any visible logos, brand names, or products, or empty list if none"],

  "colors_dominant": ["List of 3-5 dominant colors in the image"],

  "context_and_purpose": "What is the likely purpose or context of this image? (e.g., 'This appears to be a photo taken for a restaurant review')",

  "landmarks": "Any recognizable landmarks, locations, or places visible, or 'None detected'",

  "mood_and_tone": "The overall mood/atmosphere of the image (e.g., 'warm and inviting', 'professional', 'casual')",

  "additional_observations": "Any other interesting or notable observations about the image"
}
"""


def _encode_image_base64(image_path):
    """
    Read an image file and return its base64-encoded content and MIME type.

    Args:
        image_path (str): Path to the image file.

    Returns:
        tuple: (base64_string, mime_type)
    """
    _, ext = os.path.splitext(image_path)
    mime_type = MIME_TYPES.get(ext.lower(), "image/jpeg")

    with open(image_path, "rb") as f:
        image_data = f.read()

    return base64.b64encode(image_data).decode("utf-8"), mime_type


def analyze_with_gemini(image_path):
    """
    Analyze an image using Google Gemini Vision API (REST).

    Sends the image as base64 along with a structured prompt to get
    comprehensive image analysis in JSON format.

    Args:
        image_path (str): Path to the image file.

    Returns:
        dict: Parsed analysis results, or error info if the call fails.
    """
    # ── Check API key ──────────────────────────────────────────────────
    if not GEMINI_API_KEY or GEMINI_API_KEY == "your_api_key_here":
        return {
            "success": False,
            "error": (
                "Gemini API key not configured. "
                "Get a free key at https://aistudio.google.com/apikey "
                "and set it in the .env file or GEMINI_API_KEY environment variable."
            ),
            "raw_response": None,
        }

    try:
        # ── Encode the image ───────────────────────────────────────────
        print("  📦 Encoding image...")
        image_b64, mime_type = _encode_image_base64(image_path)

        # ── Build the API request ──────────────────────────────────────
        url = "{}/{}:generateContent?key={}".format(
            GEMINI_API_URL, GEMINI_MODEL, GEMINI_API_KEY
        )

        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": ANALYSIS_PROMPT},
                        {
                            "inline_data": {
                                "mime_type": mime_type,
                                "data": image_b64,
                            }
                        },
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.2,
                "topP": 0.8,
                "maxOutputTokens": 4096,
            },
        }

        headers = {"Content-Type": "application/json"}

        # ── Send to Gemini ─────────────────────────────────────────────
        print("  🤖 Sending image to Gemini Vision AI...")
        response = requests.post(url, json=payload, headers=headers, timeout=60)

        # ── Handle HTTP errors ─────────────────────────────────────────
        if response.status_code != 200:
            error_body = response.text
            try:
                error_json = response.json()
                error_msg = error_json.get("error", {}).get("message", error_body)
            except Exception:
                error_msg = error_body

            if response.status_code == 400:
                error_msg = "Bad request: " + error_msg
            elif response.status_code == 401 or response.status_code == 403:
                error_msg = (
                    "Invalid or unauthorized API key. "
                    "Please check your key at https://aistudio.google.com/apikey"
                )
            elif response.status_code == 429:
                print("\n===== GEMINI ERROR =====")
                print(response.text)
                print("========================\n")

            return {
        "success": False,
        "error": response.text,
        "raw_response": response.text,
            }

        # ── Parse the response ─────────────────────────────────────────
        result = response.json()

        # Extract the text from Gemini's response
        candidates = result.get("candidates", [])
        if not candidates:
            return {
                "success": False,
                "error": "Gemini returned no candidates in the response.",
                "raw_response": json.dumps(result),
            }

        parts = candidates[0].get("content", {}).get("parts", [])
        raw_text = ""
        for part in parts:
            if "text" in part:
                raw_text += part["text"]

        raw_text = raw_text.strip()

        if not raw_text:
            return {
                "success": False,
                "error": "Gemini returned an empty response.",
                "raw_response": json.dumps(result),
            }

        # ── Parse JSON from Gemini's text ──────────────────────────────
        try:
            # Remove markdown code fences if Gemini adds them
            cleaned = raw_text
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```(?:json)?\s*\n?", "", cleaned)
                cleaned = re.sub(r"\n?```\s*$", "", cleaned)

            analysis = json.loads(cleaned)
            return {
                "success": True,
                "analysis": analysis,
                "raw_response": raw_text,
            }

        except json.JSONDecodeError:
            # If JSON parsing fails, wrap the raw text as a description
            return {
                "success": True,
                "analysis": {
                    "image_description": raw_text,
                    "detected_objects": [],
                    "keywords": [],
                    "category": "Unknown",
                    "note": "Response was not in JSON format, showing raw description.",
                },
                "raw_response": raw_text,
            }

    except requests.exceptions.Timeout:
        return {
            "success": False,
            "error": "Request timed out after 60 seconds. Please try again.",
            "raw_response": None,
        }

    except requests.exceptions.ConnectionError:
        return {
            "success": False,
            "error": (
                "Network error — could not connect to Gemini API. "
                "Please check your internet connection."
            ),
            "raw_response": None,
        }

    except Exception as e:
        return {
            "success": False,
            "error": "Unexpected error: {}".format(str(e)),
            "raw_response": None,
        }
