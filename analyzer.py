"""
analyzer.py — Main orchestrator that combines OCR + Vision AI.

The ImageAnalyzer class runs both engines, aggregates results,
and provides methods for displaying and exporting them.
"""

import json
import os
from datetime import datetime

from colorama import Fore, Style, init as colorama_init

from config import JSON_INDENT
from image_utils import validate_image_path, get_image_metadata
from ocr_engine import run_ocr
from vision_engine import analyze_with_gemini
from object_detector import LocalObjectDetector

# Initialize colorama for colored terminal output on Windows
colorama_init(autoreset=True)


class ImageAnalyzer:
    """
    Main image analyzer that orchestrates OCR, local object detection, and Gemini Vision.

    Usage:
        analyzer = ImageAnalyzer()
        results = analyzer.analyze("path/to/image.jpg")
        analyzer.display_results(results)
        analyzer.export_json(results, "output.json")
    """

    def __init__(self):
        self.local_detector = LocalObjectDetector()

    def analyze(self, image_path, skip_ocr=False, skip_vision=False):
        """
        Run the full analysis pipeline on an image.

        Args:
            image_path (str): Path to the image file.
            skip_ocr (bool): Skip OCR text extraction.
            skip_vision (bool): Skip Gemini Vision analysis.

        Returns:
            dict: Complete analysis results.
        """
        print(f"\n{'='*60}")
        print(f"  📷 Analyzing: {os.path.basename(image_path)}")
        print(f"{'='*60}\n")

        # ── Step 1: Validate the image ─────────────────────────────────
        print("📁 Step 1: Validating image...")
        try:
            abs_path = validate_image_path(image_path)
            metadata = get_image_metadata(abs_path)
            print(f"  ✅ Image valid: {metadata['resolution']}, {metadata['file_size_mb']} MB\n")
        except (FileNotFoundError, ValueError) as e:
            print(f"  ❌ {e}")
            return {"success": False, "error": str(e)}

        # ── Step 2: OCR Text Extraction ────────────────────────────────
        ocr_results = None
        if not skip_ocr:
            print("📝 Step 2: Extracting text (OCR)...")
            ocr_results = run_ocr(abs_path)
            if ocr_results["text_found"]:
                print(f"  ✅ Text found! (Best engine: {ocr_results['best_engine']}, "
                      f"Confidence: {ocr_results['confidence']}%)\n")
            else:
                print("  ℹ️  No text detected in the image.\n")
        else:
            print("📝 Step 2: OCR skipped (--no-ocr flag)\n")

        # ── Step 3: Local Object Detection ──────────────────────────────
        print("🎯 Step 3: Running local object detection...")
        local_objects = self.local_detector.detect(abs_path)
        print(f"  ✅ Detected {len(local_objects)} objects locally.\n")

        # ── Step 4: Vision AI Analysis (Gemini) ─────────────────────────
        vision_results = None
        if not skip_vision:
            print("🧠 Step 4: AI Vision Analysis (Gemini)...")
            vision_results = analyze_with_gemini(abs_path)
            if vision_results["success"]:
                print("  ✅ Vision analysis complete!\n")
            else:
                print(f"  ⚠️  Vision analysis failed: {vision_results.get('error', 'Unknown error')}\n")
        else:
            print("🧠 Step 4: Vision analysis skipped (--no-vision flag)\n")

        # ── Step 5: Aggregate results ──────────────────────────────────
        # Generate fallback descriptions and scene analysis if Gemini was skipped or failed
        if not vision_results or not vision_results.get("success"):
            # Construct a local fallback description and scene analysis
            if local_objects:
                object_names = [obj["name"].lower() for obj in local_objects]
                is_indoor = True
                room_type = "Unknown"
                
                # Check for common indoor indicators
                if any(x in object_names for x in ["chair", "couch", "bed", "dining table", "tv", "laptop", "keyboard", "mouse", "book", "sink", "refrigerator", "oven", "microwave"]):
                    is_indoor = True
                    if any(x in object_names for x in ["laptop", "keyboard", "mouse", "book"]):
                        room_type = "office or study"
                    elif any(x in object_names for x in ["bed"]):
                        room_type = "bedroom"
                    elif any(x in object_names for x in ["sink", "refrigerator", "oven", "microwave"]):
                        room_type = "kitchen"
                    else:
                        room_type = "living room / indoor area"
                # Check for common outdoor indicators
                elif any(x in object_names for x in ["car", "bus", "truck", "motorcycle", "bicycle", "traffic light"]):
                    is_indoor = False
                    room_type = "street / outdoor environment"
                
                env_str = "indoor" if is_indoor else "outdoor"
                objects_str = ", ".join([f"a {obj['name'].lower()}" for obj in local_objects[:4]])
                if len(local_objects) > 4:
                    objects_str += ", and other items"
                
                fallback_desc = f"An image containing {objects_str}. "
                if room_type != "Unknown":
                    fallback_desc += f"The scene appears to be an {env_str} {room_type} environment."
                else:
                    fallback_desc += f"The scene appears to be an {env_str} environment."
                    
                fallback_scene = (
                    f"Environment: {env_str.capitalize()}\n"
                    f"Setting/Room: {room_type.capitalize()}\n"
                    f"Details: Local offline detection identified {', '.join([o['name'].lower() for o in local_objects[:3]])}."
                )
            else:
                fallback_desc = "No objects detected. The image might contain text or represent a plain document/background."
                fallback_scene = "Environment: Unknown\nDetails: No prominent objects were recognized offline."
                
            fallback_analysis = {
                "image_description": fallback_desc,
                "detected_objects": local_objects,
                "category": "Document" if ocr_results and ocr_results.get("text_found") else "Other",
                "context_and_purpose": "Text document or plain image." if ocr_results and ocr_results.get("text_found") else "Unknown",
                "scene_analysis_text": fallback_scene
            }
            vision_results = {
                "success": False,
                "error": "Gemini Vision AI was skipped or not configured.",
                "analysis": fallback_analysis
            }
        else:
            # If Gemini succeeded, merge the objects lists to ensure maximum coverage
            gemini_analysis = vision_results.get("analysis", {})
            gemini_objects = gemini_analysis.get("detected_objects", [])
            
            merged_objects = {}
            for obj in gemini_objects:
                if isinstance(obj, dict):
                    name = obj.get("name", "").capitalize()
                    conf = obj.get("confidence", "High")
                    merged_objects[name.lower()] = {"name": name, "confidence": conf}
                else:
                    name = str(obj).capitalize()
                    merged_objects[name.lower()] = {"name": name, "confidence": "High"}
                    
            for obj in local_objects:
                name = obj["name"].capitalize()
                key = name.lower()
                if key not in merged_objects:
                    merged_objects[key] = {"name": name, "confidence": f"{obj['confidence']}%"}
                    
            gemini_analysis["detected_objects"] = list(merged_objects.values())
            
            # Construct formatted scene analysis text
            if "scene_analysis_text" not in gemini_analysis:
                category = gemini_analysis.get("category", "")
                subcategory = gemini_analysis.get("subcategory", "")
                context = gemini_analysis.get("context_and_purpose", "")
                mood = gemini_analysis.get("mood_and_tone", "")
                
                parts = []
                if category:
                    parts.append(f"Environment/Category: {category}" + (f" ({subcategory})" if subcategory else ""))
                if context:
                    parts.append(f"Context: {context}")
                if mood:
                    parts.append(f"Mood/Atmosphere: {mood}")
                
                gemini_analysis["scene_analysis_text"] = "\n".join(parts) if parts else "Scene analysis not available."

        results = {
            "success": True,
            "image": metadata,
            "timestamp": datetime.now().isoformat(),
            "ocr": ocr_results,
            "local_objects": local_objects,
            "vision": vision_results,
        }

        return results

    def display_results(self, results):
        """
        Display analysis results in the structured Google Lens style.
        """
        if not results.get("success"):
            print(f"\n{Fore.RED}❌ Analysis failed: {results.get('error', 'Unknown error')}{Style.RESET_ALL}")
            return

        print(f"\n{'='*60}")
        print(f"{Fore.CYAN}{Style.BRIGHT}  📊 IMAGE ANALYSIS REPORT (Google Lens Mode)")
        print(f"{'='*60}{Style.RESET_ALL}")

        # ── 1. Detected Objects ────────────────────────────────────────
        print(f"\n{Fore.MAGENTA}{Style.BRIGHT}Detected Objects:{Style.RESET_ALL}")
        vision = results.get("vision", {})
        analysis = vision.get("analysis", {}) if (vision and "analysis" in vision) else {}
        
        objects = analysis.get("detected_objects", [])
        if not objects and "local_objects" in results:
            objects = results["local_objects"]
            
        if objects:
            for obj in objects:
                if isinstance(obj, dict):
                    name = obj.get("name", "")
                    conf = obj.get("confidence", "")
                    conf_str = f" ({conf})" if conf else ""
                    print(f"  * {name}{conf_str}")
                else:
                    print(f"  * {obj}")
        else:
            print("  * No prominent objects detected.")

        # ── 2. Extracted Text ──────────────────────────────────────────
        print(f"\n{Fore.GREEN}{Style.BRIGHT}Extracted Text:{Style.RESET_ALL}")
        ocr = results.get("ocr")
        if ocr and ocr.get("text_found"):
            print(f"  {Fore.WHITE}{Style.DIM}[Best Engine: {ocr['best_engine']} | Confidence: {ocr['confidence']}%]{Style.RESET_ALL}")
            print(f"  {'─'*50}")
            for line in ocr["extracted_text"].split("\n"):
                if line.strip():
                    print(f"  {line}")
        else:
            print(f"  No text detected in this image.")

        # ── 3. Image Description ───────────────────────────────────────
        print(f"\n{Fore.BLUE}{Style.BRIGHT}Image Description:{Style.RESET_ALL}")
        desc = analysis.get("image_description", "")
        if desc:
            print(f"  {desc}")
        else:
            print("  No description available.")

        # ── 4. Scene Analysis ──────────────────────────────────────────
        print(f"\n{Fore.YELLOW}{Style.BRIGHT}Scene Analysis:{Style.RESET_ALL}")
        scene = analysis.get("scene_analysis_text", "")
        if not scene:
            category = analysis.get("category", "")
            context = analysis.get("context_and_purpose", "")
            parts = []
            if category: parts.append(f"Category: {category}")
            if context: parts.append(f"Context: {context}")
            scene = "\n".join(parts) if parts else "Scene/environment analysis not available."
            
        for line in scene.split("\n"):
            if line.strip():
                print(f"  • {line}")

        print(f"\n{'='*60}\n")

    def export_json(self, results, output_path):
        """
        Export analysis results to a JSON file.

        Args:
            results (dict): The analysis results.
            output_path (str): Path for the output JSON file.
        """
        try:
            # Create a clean copy for export (remove raw response to save space)
            export_data = json.loads(json.dumps(results, default=str))

            if "vision" in export_data and export_data["vision"]:
                export_data["vision"].pop("raw_response", None)

            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(export_data, f, indent=JSON_INDENT, ensure_ascii=False)

            print(f"{Fore.GREEN}✅ Results exported to: {output_path}{Style.RESET_ALL}")

        except Exception as e:
            print(f"{Fore.RED}❌ Failed to export JSON: {e}{Style.RESET_ALL}")
