import pytest 
  
from modules.risk_assessment import RiskAssessmentEngine 
  
  
def test_risk_level_classification_high(): 
    result = RiskAssessmentEngine.assess_hazard("pothole", 0.9, "large", "busy road") 
    assert result["risk_level"] == "HIGH" 
    assert "reason" in result 
  
  
def test_risk_level_classification_medium(): 
    result = RiskAssessmentEngine.assess_hazard("road crack", 0.6, "medium", "city road") 
    assert result["risk_level"] in {"MEDIUM", "LOW"} 
  
  
def test_invalid_confidence_raises_error(): 
    with pytest.raises(ValueError): 
        RiskAssessmentEngine.assess_hazard("pothole", -0.1) 
  
    with pytest.raises(ValueError): 
        RiskAssessmentEngine.assess_hazard("pothole", 1.1) 
  
  
def test_unknown_category_returns_unknown(): 
    result = RiskAssessmentEngine.assess_hazard("unknown", 0.1) 
    assert result["risk_level"] == "UNKNOWN" 
  
  
def test_rdd_damage_classes_map_to_supported_hazards(): 
    assert RiskAssessmentEngine.assess_hazard("D40", 0.8)["category"] == "pothole" 
    assert RiskAssessmentEngine.assess_hazard("D00", 0.8)["category"] == "longitudinal crack" 
    assert RiskAssessmentEngine.assess_hazard("alligator_crack", 0.8)["risk_level"] != "UNKNOWN" 
  
  
def test_missing_model_handling(): 
    from modules.detector import RoadDetector 
  
    detector = RoadDetector(model_path="missing_model.pt") 
    status = detector.get_model_status() 
    assert status["status"] == "missing" 
    assert status["mode"] == "heuristic" 
  
  
def test_loaded_model_with_no_boxes_does_not_fall_back_to_heuristic(monkeypatch, tmp_path): 
    from types import SimpleNamespace 
  
    import numpy as np 
  
    from modules.detector import RoadDetector 
  
    detector = RoadDetector(model_path=tmp_path / "model.pt") 
    detector.model_loaded = True 
    detector.model = lambda image, **kwargs: [SimpleNamespace(boxes=None)] 
  
    def fail_if_heuristic_called(*args, **kwargs): 
        raise AssertionError("heuristic was called") 
  
    monkeypatch.setattr(detector, "_heuristic_image_detection", fail_if_heuristic_called) 
  
    assert detector.detect_image(np.zeros((16, 16, 3), dtype=np.uint8)) == [] 
