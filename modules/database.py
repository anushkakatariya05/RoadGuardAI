from __future__ import annotations 
  
import csv 
from datetime import datetime 
from pathlib import Path 
from typing import Any 
  
import pandas as pd 
  
from config import HISTORY_FILE 
  
  
class DetectionHistoryStore: 
    """Stores and reads detection records in CSV format.""" 
  
    def __init__(self, file_path: str | Path = HISTORY_FILE): 
        self.file_path = Path(file_path) 
        self.file_path.parent.mkdir(parents=True, exist_ok=True) 
        self._ensure_header() 
  
    def _ensure_header(self) -> None: 
        if not self.file_path.exists(): 
            fieldnames = [ 
                "detection_id", 
                "timestamp", 
                "input_filename", 
                "hazard_category", 
                "confidence", 
                "risk_level", 
                "latitude", 
                "longitude", 
                "location_accuracy_meters", 
                "detection_mode", 
                "status", 
                "location_note", 
                "reported_by", 
            ] 
            with self.file_path.open("w", newline="", encoding="utf-8") as csv_file: 
                writer = csv.DictWriter(csv_file, fieldnames=fieldnames) 
                writer.writeheader() 
  
    def append_record(self, record: dict[str, Any]) -> dict[str, Any]: 
        normalized = self._normalize_record(record) 
        if self.file_path.exists(): 
            df = pd.read_csv(self.file_path) 
            if df.empty: 
                df = pd.DataFrame([normalized]) 
            else: 
                df = pd.concat([df, pd.DataFrame([normalized])], ignore_index=True) 
            df.to_csv(self.file_path, index=False) 
        else: 
            self._ensure_header() 
            df = pd.DataFrame([normalized]) 
            df.to_csv(self.file_path, index=False) 
        return normalized 
  
    def _normalize_record(self, record: dict[str, Any]) -> dict[str, Any]: 
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S") 
        return { 
            "detection_id": record.get("detection_id") or f"RDG-{datetime.now().strftime('%Y%m%d%H%M%S')}", 
            "timestamp": record.get("timestamp") or now, 
            "input_filename": record.get("input_filename") or "unknown", 
            "hazard_category": str(record.get("hazard_category") or "unknown").strip(), 
            "confidence": record.get("confidence") if record.get("confidence") is not None else "", 
            "risk_level": str(record.get("risk_level") or "UNKNOWN").upper(), 
            "latitude": record.get("latitude") if record.get("latitude") is not None else "", 
            "longitude": record.get("longitude") if record.get("longitude") is not None else "", 
            "location_accuracy_meters": record.get("location_accuracy_meters") 
            if record.get("location_accuracy_meters") is not None 
            else "", 
            "detection_mode": str(record.get("detection_mode") or "heuristic").lower(), 
            "status": str(record.get("status") or "saved").lower(), 
            "location_note": str(record.get("location_note") or "unknown").strip(), 
            "reported_by": str(record.get("reported_by") or "").strip()[:60], 
        } 
  
    def load_records(self, hazard_type: str | None = None, risk_level: str | None = None) -> list[dict[str, Any]]: 
        if not self.file_path.exists(): 
            return [] 
        df = pd.read_csv(self.file_path) 
        if df.empty: 
            return [] 
        if hazard_type: 
            df = df[df["hazard_category"].astype(str).str.lower() == str(hazard_type).strip().lower()] 
        if risk_level: 
            df = df[df["risk_level"].astype(str).str.upper() == str(risk_level).strip().upper()] 
        return df.to_dict("records") 
  

    def export_csv(self, output_path: str | Path | None = None) -> str: 
        export_path = (
            Path(output_path)
            if output_path
            else self.file_path.parent
            / f"history_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        )
        if self.file_path.exists(): 
            df = pd.read_csv(self.file_path) 
            if not df.empty: 
                df.to_csv(export_path, index=False) 
                return str(export_path) 
        empty_df = pd.DataFrame(columns=[ 
            "detection_id", 
            "timestamp", 
            "input_filename", 
            "hazard_category", 
            "confidence", 
            "risk_level", 
            "latitude", 
            "longitude", 
            "location_accuracy_meters", 
            "detection_mode", 
            "status", 
            "location_note", 
            "reported_by", 
        ]) 
        empty_df.to_csv(export_path, index=False) 
        return str(export_path) 
  
    def clear_history(self) -> None: 
        if self.file_path.exists(): 
            self.file_path.unlink() 
        self._ensure_header() 
