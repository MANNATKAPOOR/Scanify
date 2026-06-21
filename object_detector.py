"""
object_detector.py — Offline object detection using a lightweight PyTorch/Torchvision model.

Loads the ssdlite320_mobilenet_v3_large model dynamically to detect 80+ common objects
locally without requiring internet or API keys.
"""

import os
import torch
import torchvision.transforms as T
from PIL import Image

# COCO dataset class labels (91 indices including N/A placeholders for unused IDs)
COCO_CLASSES = [
    "__background__", "person", "bicycle", "car", "motorcycle", "airplane", "bus",
    "train", "truck", "boat", "traffic light", "fire hydrant", "N/A", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "N/A", "backpack", "umbrella", "N/A", "N/A",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "N/A", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "N/A", "dining table",
    "N/A", "N/A", "toilet", "N/A", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "N/A", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]

class LocalObjectDetector:
    """Handles offline object detection using torchvision SSD-Lite MobileNet-V3."""
    
    def __init__(self):
        self.model = None

    def _get_model(self):
        """Lazily loads the PyTorch model on first run to optimize memory usage."""
        if self.model is None:
            print("  ⏳ Loading local Object Detection model (first run may download ~12MB)...")
            try:
                from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights
                self.model = ssdlite320_mobilenet_v3_large(weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT)
            except (ImportError, AttributeError, NameError):
                from torchvision.models.detection import ssdlite320_mobilenet_v3_large
                self.model = ssdlite320_mobilenet_v3_large(pretrained=True)
            # Set model to evaluation mode
            self.model.eval()
        return self.model

    def detect(self, image_path, confidence_threshold=0.3):
        """
        Detect objects in an image using the local SSD-Lite model.

        Args:
            image_path (str): Path to the image file.
            confidence_threshold (float): Filter out predictions below this confidence.

        Returns:
            list: List of dicts representing detected objects, e.g. [{"name": "car", "confidence": 85.2}, ...]
        """
        try:
            model = self._get_model()
            
            # Load and convert image to RGB
            img = Image.open(image_path).convert("RGB")
            
            # Transform PIL Image to PyTorch tensor
            transform = T.ToTensor()
            img_tensor = transform(img).unsqueeze(0)
            
            # Run inference
            with torch.no_grad():
                predictions = model(img_tensor)
                
            prediction = predictions[0]
            labels = prediction["labels"].tolist()
            scores = prediction["scores"].tolist()
            
            detected = []
            for label_idx, score in zip(labels, scores):
                if score >= confidence_threshold:
                    if label_idx < len(COCO_CLASSES):
                        name = COCO_CLASSES[label_idx]
                        # Ignore placeholder or background IDs
                        if name != "N/A" and name != "__background__":
                            detected.append({
                                "name": name.capitalize(),
                                "confidence": round(score * 100, 1)
                            })
                            
            # Sort by confidence descending
            detected.sort(key=lambda x: x["confidence"], reverse=True)
            return detected
            
        except Exception as e:
            print(f"  ⚠️  Local object detection failed: {e}")
            return []
