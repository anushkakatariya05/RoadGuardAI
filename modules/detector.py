from __future__ import annotations 
  
from pathlib import Path 
from typing import Any 
  
import cv2 
import numpy as np 
  
try: 
    from ultralytics import YOLO 
except ImportError as error:  # pragma: no cover 
    YOLO = None 
    ULTRALYTICS_IMPORT_ERROR = str(error) 
else: 
    ULTRALYTICS_IMPORT_ERROR = None 
  
from config import DEFAULT_MODEL_PATH 
from modules.risk_assessment import RiskAssessmentEngine 
  
  
class RoadDetector: 
    """Detection abstraction supporting YOLO and heuristic fallback.""" 
  
    def __init__(self, model_path: str | Path | None = None): 
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH 
        self.model = self._load_model(self.model_path) 
        self.model_loaded = self.model is not None 
  
    def _load_model(self, model_path: str | Path | None) -> Any: 
        if YOLO is None: 
            return None 
        candidate = Path(model_path) if model_path else DEFAULT_MODEL_PATH 
        if not candidate.exists(): 
            return None 
        return YOLO(str(candidate)) 
  
    def detect_image(self, image: np.ndarray, confidence_threshold: float = 0.35, use_yolo: bool = True) -> list[dict[str, 
Any]]: 
        detections: list[dict[str, Any]] = [] 
  
        if use_yolo and self.model_loaded and self.model is not None: 
            results = self.model(image, verbose=False, conf=confidence_threshold) 
            for result in results: 
                boxes = result.boxes 
                if boxes is None: 
                    continue 
                for box in boxes: 
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()] 
                    cls = int(box.cls[0]) 
                    conf = float(box.conf[0]) 
                    label = result.names.get(cls, "unknown") 
                    if conf < confidence_threshold: 
                        continue 
                    risk_info = RiskAssessmentEngine.assess_hazard(label, conf, "medium") 
                    if risk_info["category"] == "unknown": 
                        continue 
                    detections.append({ 
                        "bbox": [x1, y1, x2, y2], 
                        "class_name": risk_info["category"], 
                        "confidence": conf, 
                        "risk_level": risk_info["risk_level"], 
                        "risk_reason": risk_info["reason"], 
                    }) 
            return detections 
  
        detections = self._heuristic_image_detection(image, confidence_threshold) 
        return detections 
  
    def _heuristic_image_detection(self, image: np.ndarray, confidence_threshold: float = 0.35) -> list[dict[str, Any]]: 
        height, width = image.shape[:2] 
        if width == 0 or height == 0: 
            return [] 
  
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) 
        blur = cv2.GaussianBlur(gray, (5, 5), 0) 
        edges = cv2.Canny(blur, 50, 150) 
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE) 
  
        detections: list[dict[str, Any]] = [] 
        for contour in contours: 
            area = cv2.contourArea(contour) 
            if area < 250: 
                continue 
            x, y, w, h = cv2.boundingRect(contour) 
            ratio = w / max(1, h) 
            if ratio < 0.2 or ratio > 4: 
                continue 
            if area > (height * width * 0.4): 

                continue 
            confidence = min(0.96, max(0.42, area / max(1, height * width))) 
            if confidence < confidence_threshold: 
                continue 
            label = "road crack" if ratio > 1.3 else "pothole" 
            risk_info = RiskAssessmentEngine.assess_hazard(label, confidence, "medium") 
            detections.append({ 
                "bbox": [x, y, x + w, y + h], 
                "class_name": label, 
                "confidence": round(confidence, 3), 
                "risk_level": risk_info["risk_level"], 
                "risk_reason": risk_info["reason"], 
            }) 
  
        if not detections: 
            detections.append({ 
                "bbox": [0, 0, max(10, width - 1), max(10, height - 1)], 
                "class_name": "unknown", 
                "confidence": 0.1, 
                "risk_level": "UNKNOWN", 
                "risk_reason": "No clear hazard feature matched the image, so no confident road hazard was identified.", 
            }) 
        return detections 
  
    def detect_video_frames(self, frames: list[np.ndarray], confidence_threshold: float = 0.35) -> list[dict[str, Any]]: 
        all_detections: list[dict[str, Any]] = [] 
        for idx, frame in enumerate(frames): 
            detections = self.detect_image(frame, confidence_threshold=confidence_threshold) 
            for detection in detections: 
                detection["frame_index"] = idx 
                detection["source"] = "video" 
            all_detections.extend(detections) 
        return all_detections 
  
    def get_model_status(self) -> dict[str, Any]: 
        if self.model_loaded: 
            names = getattr(self.model, "names", {}) 
            classes = list(names.values()) if isinstance(names, dict) else list(names) 
            return { 
                "status": "loaded", 
                "model_path": str(self.model_path), 
                "mode": "YOLO", 
                "classes": classes, 
            } 
        if ULTRALYTICS_IMPORT_ERROR: 
            return { 
                "status": "missing", 
                "model_path": str(self.model_path), 
                "mode": "heuristic", 
                "error": f"Ultralytics import failed: {ULTRALYTICS_IMPORT_ERROR}", 
            } 
        return {"status": "missing", "model_path": str(self.model_path), "mode": "heuristic"} 
