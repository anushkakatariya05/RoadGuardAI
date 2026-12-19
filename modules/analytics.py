from __future__ import annotations 
  
from typing import Any 
  
import pandas as pd 
  
  
def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]: 
    if not records: 
        return { 
            "hazard_distribution": {}, 
            "risk_distribution": {}, 
            "time_series": {}, 
            "recent_detections": [], 
            "summary": {"total": 0, "high": 0, "medium": 0, "low": 0, "unknown": 0}, 
        } 
  
    df = pd.DataFrame(records) 
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce") 
    df = df.dropna(subset=["timestamp"]) 
  
    hazard_distribution = df["hazard_category"].fillna("unknown").astype(str).str.lower().value_counts().to_dict() 
    risk_distribution = df["risk_level"].fillna("UNKNOWN").astype(str).str.upper().value_counts().to_dict() 
    time_series = df.groupby(df["timestamp"].dt.strftime("%Y-%m-%d")).size().to_dict() 
    recent_detections = df.sort_values("timestamp", ascending=False).head(10).to_dict("records") 
  
    summary = { 
        "total": int(len(df)), 
        "high": int((df["risk_level"].astype(str).str.upper() == "HIGH").sum()), 
        "medium": int((df["risk_level"].astype(str).str.upper() == "MEDIUM").sum()), 
        "low": int((df["risk_level"].astype(str).str.upper() == "LOW").sum()), 
        "unknown": int((df["risk_level"].astype(str).str.upper() == "UNKNOWN").sum()), 
    } 
  
    return { 
        "hazard_distribution": hazard_distribution, 
        "risk_distribution": risk_distribution, 
        "time_series": time_series, 
        "recent_detections": recent_detections, 
        "summary": summary, 
    } 
