from pathlib import Path 
  
import pandas as pd 
  
from modules.database import DetectionHistoryStore 
  
  
def test_history_store_appends_and_loads_records(tmp_path): 
    store = DetectionHistoryStore(tmp_path / "history.csv") 
    record = { 
        "detection_id": "T-001", 
        "timestamp": "2025-01-01 10:00:00", 
        "input_filename": "sample.jpg", 
        "hazard_category": "pothole", 
        "confidence": 0.92, 
        "risk_level": "HIGH", 
        "latitude": 19.08, 
        "longitude": 72.87, 
        "location_accuracy_meters": 12.5, 
        "detection_mode": "heuristic", 
        "status": "saved", 
        "location_note": "demo", 
    } 
    store.append_record(record) 
    rows = store.load_records() 
    assert len(rows) == 1 
    assert rows[0]["hazard_category"] == "pothole" 
    assert rows[0]["location_accuracy_meters"] == 12.5 
    assert pd.isna(rows[0]["reported_by"]) 
  
  
def test_history_store_saves_and_limits_reporter_name(tmp_path): 
    store = DetectionHistoryStore(tmp_path / "history.csv") 
    store.append_record({ 
        "detection_id": "T-USER", 
        "hazard_category": "pothole", 
        "reported_by": f"  {'A' * 70}  ", 
    }) 
  
    record = store.load_records()[0] 
  
    assert record["reported_by"] == "A" * 60 
  
  
def test_history_store_appends_reporter_to_existing_legacy_csv(tmp_path): 
    history_path = tmp_path / "history.csv" 
    history_path.write_text( 
        "detection_id,timestamp,input_filename,hazard_category,confidence,risk_level,latitude,longitude," 
        "location_accuracy_meters,detection_mode,status,location_note\n" 
        "OLD-1,2025-01-01 10:00:00,old.jpg,pothole,0.8,HIGH,19,74,,heuristic,saved,old report\n", 
        encoding="utf-8", 
    ) 
    store = DetectionHistoryStore(history_path) 
    store.append_record({ 
        "detection_id": "NEW-1", 
        "hazard_category": "road crack", 
        "reported_by": "Friend", 
    }) 
  
    records = store.load_records() 
  
    assert records[0]["detection_id"] == "OLD-1" 
    assert pd.isna(records[0]["reported_by"]) 
    assert records[1]["reported_by"] == "Friend" 
  
  
def test_history_store_exports_csv(tmp_path): 
    store = DetectionHistoryStore(tmp_path / "history.csv") 
    store.append_record({ 
        "detection_id": "EXPORT-1", 
        "input_filename": "img.png", 
        "hazard_category": "road crack", 
        "confidence": 0.7, 
        "risk_level": "MEDIUM", 
        "detection_mode": "heuristic", 
    }) 
    export_path = store.export_csv(tmp_path / "exported.csv") 
    assert Path(export_path).exists() 
  
  
def test_history_store_can_clear_history(tmp_path): 
    store = DetectionHistoryStore(tmp_path / "history.csv") 
    store.append_record({ 
        "detection_id": "DEL-1", 
        "hazard_category": "debris", 
        "risk_level": "LOW", 
    }) 
    store.clear_history() 
    assert store.load_records() == []


def test_history_store_csv_export_for_empty_history(tmp_path):
    store = DetectionHistoryStore(tmp_path / "history.csv")
    export_path = store.export_csv(tmp_path / "empty_export.csv")
    assert Path(export_path).exists()
