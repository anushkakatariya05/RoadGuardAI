from __future__ import annotations 
  
from typing import Any 
  
HAZARD_BASE_VALUES = { 
    "pothole": 0.82, 
    "road crack": 0.68, 
    "longitudinal crack": 0.68, 
    "transverse crack": 0.68, 
    "alligator crack": 0.78, 
    "road debris": 0.56, 
    "fallen object": 0.72, 
    "unknown": 0.0, 
} 
  
SIZE_WEIGHT = { 
    "tiny": 0.1, 
    "small": 0.25, 
    "medium": 0.5, 
    "large": 0.75, 
    "very large": 1.0, 
} 
  
VALID_RISK_LEVELS = {"HIGH", "MEDIUM", "LOW", "UNKNOWN"} 
  
  
class RiskAssessmentEngine: 
    """Reusable risk assessment engine for road hazards.""" 
  
    @staticmethod 
    def normalize_category(category: Any) -> str: 
        if category is None: 
            return "unknown" 
        normalized = str(category).strip().lower() 
        aliases = { 
            "potholes": "pothole", 
            "pot hole": "pothole", 
            "road crack": "road crack", 
            "crack": "road crack", 
            "d00": "longitudinal crack", 
            "d10": "transverse crack", 
            "d20": "alligator crack", 
            "d40": "pothole", 
            "longitudinal_crack": "longitudinal crack", 
            "transverse_crack": "transverse crack", 
            "alligator_crack": "alligator crack", 
            "road debris": "road debris", 
            "debris": "road debris", 
            "fallen object": "fallen object", 
            "object": "fallen object", 
            "obstacle": "fallen object", 
            "unknown": "unknown", 
        } 
        return aliases.get(normalized, normalized) 
  
    @staticmethod 
    def assess_hazard(category: Any, confidence: float = 0.0, hazard_size: Any = None, road_context: str = "") -> dict: 
        if not isinstance(confidence, (int, float)): 
            raise ValueError("Confidence must be numeric.") 
        if confidence < 0 or confidence > 1: 
            raise ValueError("Confidence must be between 0 and 1.") 
  
        normalized_category = RiskAssessmentEngine.normalize_category(category) 
        base_value = HAZARD_BASE_VALUES.get(normalized_category, 0.0) 
  
        if normalized_category == "unknown": 
            return { 
                "category": "unknown", 
                "confidence": float(confidence), 
                "risk_level": "UNKNOWN", 
                "risk_color": "#6b7280", 
                "reason": "Insufficient evidence to classify a road hazard confidently.", 
            } 
  
        size_value = 0.0 
        if hazard_size is not None: 
            size_key = str(hazard_size).strip().lower() 
            size_value = SIZE_WEIGHT.get(size_key, 0.0) 
  
        score = (base_value * 0.6) + (confidence * 0.5) + (size_value * 0.35) 
        score = min(score, 1.4) 
  
        if confidence < 0.2: 
            risk_level = "UNKNOWN" 
            reason = "Detection confidence is too low to support a meaningful risk estimate." 
        elif score >= 1.05 or (confidence >= 0.8 and size_value >= 0.5): 
            risk_level = "HIGH" 
            reason = f"{normalized_category.title()} is severe, with high confidence and a substantial hazard footprint." 

        elif score >= 0.75 or confidence >= 0.55: 
            risk_level = "MEDIUM" 
            reason = f"{normalized_category.title()} is noticeable and may require attention, but not an immediate severe risk."
        else: 
            risk_level = "LOW" 
            reason = f"{normalized_category.title()} is present with limited severity and moderate confidence." 
  
        if road_context and road_context.strip(): 
            reason = f"{reason} Road context: {road_context.strip()}." 
  
        return { 
            "category": normalized_category, 
            "confidence": float(confidence), 
            "risk_level": risk_level, 
            "risk_color": {"HIGH": "#d32f2f", "MEDIUM": "#f59e0b", "LOW": "#2e7d32", "UNKNOWN": "#6b7280"}[risk_level], 
            "reason": reason, 
        } 
  
  
def assess_hazard(category: Any, confidence: float = 0.0, hazard_size: Any = None, road_context: str = "") -> dict: 
    return RiskAssessmentEngine.assess_hazard(category, confidence, hazard_size, road_context) 
