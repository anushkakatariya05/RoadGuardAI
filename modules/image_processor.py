from __future__ import annotations 
  
from pathlib import Path 
from typing import Any 
  
import cv2 
import numpy as np 
  
from config import ALLOWED_IMAGE_EXTENSIONS 
  
  
def validate_image_file(file_path: str | Path) -> bool: 
    path = Path(file_path) 
    if not path.exists() or not path.is_file(): 
        return False 
    return path.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS 
  
  
def load_image(file_path: str | Path) -> np.ndarray: 
    path = Path(file_path) 
    image = cv2.imread(str(path)) 
    if image is None: 
        raise ValueError(f"Could not read image: {path}") 
    return image 
  
  
def draw_detections(image: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray: 
    annotated = image.copy() 
    for detection in detections: 
        x1, y1, x2, y2 = [int(value) for value in detection["bbox"]] 
        label = detection.get("class_name", "hazard") 
        confidence = detection.get("confidence", 0.0) 
        color = (0, 0, 255) if detection.get("risk_level") == "HIGH" else (0, 165, 255) 
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2) 
        cv2.putText( 
            annotated, 
            f"{label} {confidence:.2f}", 
            (x1, max(0, y1 - 10)), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.5, 
            color, 
            2, 
            cv2.LINE_AA, 
        ) 
    return annotated 
  
  
def save_image(image: np.ndarray, output_path: str | Path) -> str: 
    output = Path(output_path) 
    output.parent.mkdir(parents=True, exist_ok=True) 
    success = cv2.imwrite(str(output), image) 
    if not success: 
        raise IOError(f"Failed to save annotated image to {output}") 
    return str(output) 
