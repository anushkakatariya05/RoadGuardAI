from __future__ import annotations 
  
import math 
import json 
from pathlib import Path 
from typing import Any 
  
import numpy as np 
import pandas as pd 
  
from modules.geolocation import normalize_coordinates 
  
GPS_COLUMNS = {"video_seconds", "latitude", "longitude"} 
  
  
def load_gps_track(csv_path: str | Path) -> pd.DataFrame: 
    track = pd.read_csv(csv_path) 
    missing = GPS_COLUMNS - set(track.columns) 
    if missing: 
        raise ValueError(f"GPS CSV is missing required columns: {', '.join(sorted(missing))}.") 
  
    track = track[["video_seconds", "latitude", "longitude"]].copy() 
    for column in GPS_COLUMNS: 
        track[column] = pd.to_numeric(track[column], errors="coerce") 
    track = track.dropna(subset=list(GPS_COLUMNS)) 
    if len(track) < 2: 
        raise ValueError("GPS track must contain at least two valid coordinate samples.") 
  
    coordinates = [ 
        normalize_coordinates(row.latitude, row.longitude) 
        for row in track.itertuples(index=False) 
    ] 
    if any(coordinate is None for coordinate in coordinates): 
        raise ValueError("GPS track contains coordinates outside valid latitude/longitude ranges.") 
  
    track = track.sort_values("video_seconds").drop_duplicates("video_seconds").reset_index(drop=True) 
    if len(track) < 2: 
        raise ValueError("GPS track needs at least two unique video_seconds samples.") 
    if track["video_seconds"].iloc[0] < 0: 
        raise ValueError("video_seconds values must be zero or greater.") 
    return track 
  
  
def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float: 
    earth_radius_m = 6_371_000 
    lat1_rad, lat2_rad = math.radians(lat1), math.radians(lat2) 
    delta_lat = math.radians(lat2 - lat1) 
    delta_lon = math.radians(lon2 - lon1) 
    term = math.sin(delta_lat / 2) ** 2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(delta_lon / 2) ** 2 
    return 2 * earth_radius_m * math.asin(math.sqrt(min(1.0, term))) 
  
  
def analyze_route_survey( 
    track: pd.DataFrame, 
    frame_times: list[float], 
    frame_detections: list[list[dict[str, Any]]], 
    segment_size_m: float = 100.0, 
) -> dict[str, Any]: 
    if not math.isfinite(segment_size_m) or segment_size_m <= 0: 
        raise ValueError("Segment size must be greater than zero.") 
    if len(frame_times) != len(frame_detections): 
        raise ValueError("Each analyzed video frame must have a matching timestamp and detection list.") 
    if len(track) < 2: 
        raise ValueError("GPS track must contain at least two samples.") 
  
    gps_times = track["video_seconds"].to_numpy(dtype=float) 
    latitudes = track["latitude"].to_numpy(dtype=float) 
    longitudes = track["longitude"].to_numpy(dtype=float) 
    segment_distances = np.array( 
        [ 
            haversine_meters(latitudes[i], longitudes[i], latitudes[i + 1], longitudes[i + 1]) 
            for i in range(len(track) - 1) 
        ], 
        dtype=float, 
    ) 
    cumulative_distance = np.concatenate(([0.0], np.cumsum(segment_distances))) 
    route_distance_m = float(cumulative_distance[-1]) 
  
    if route_distance_m <= 0: 
        raise ValueError("GPS samples do not describe a route with measurable distance.") 
  
    bins: dict[int, dict[str, Any]] = {} 
    frame_points = [] 
    matched_frames = 0 
  
    for frame_time, detections in zip(frame_times, frame_detections): 
        if not math.isfinite(frame_time): 
            continue 

        if frame_time < gps_times[0] or frame_time > gps_times[-1]: 
            continue 
  
        latitude = float(np.interp(frame_time, gps_times, latitudes)) 
        longitude = float(np.interp(frame_time, gps_times, longitudes)) 
        distance_m = float(np.interp(frame_time, gps_times, cumulative_distance)) 
        segment_index = min(int(distance_m // segment_size_m), max(0, math.ceil(route_distance_m / segment_size_m) - 1)) 
        segment = bins.setdefault( 
            segment_index, 
            { 
                "segment_index": segment_index, 
                "start_distance_m": segment_index * segment_size_m, 
                "end_distance_m": min((segment_index + 1) * segment_size_m, route_distance_m), 
                "latitude": latitude, 
                "longitude": longitude, 
                "frames_analyzed": 0, 
                "hazard_detections": 0, 
                "hazard_categories": set(), 
                "max_confidence": None, 
            }, 
        ) 
        segment["frames_analyzed"] += 1 
        matched_frames += 1 
        hazards = [ 
            item for item in detections 
            if str(item.get("class_name", "")).strip().lower() not in {"unknown", ""} 
        ] 
        segment["hazard_detections"] += len(hazards) 
        for hazard in hazards: 
            segment["hazard_categories"].add(str(hazard["class_name"])) 
            confidence = hazard.get("confidence") 
            if confidence is not None: 
                segment["max_confidence"] = max( 
                    float(confidence), 
                    segment["max_confidence"] if segment["max_confidence"] is not None else 0.0, 
                ) 
        frame_points.append({ 
            "latitude": latitude, 
            "longitude": longitude, 
            "video_seconds": frame_time, 
            "hazard_detections": len(hazards), 
            "risk_level": max( 
                (str(item.get("risk_level", "UNKNOWN")).upper() for item in hazards), 
                key=lambda level: {"HIGH": 4, "MEDIUM": 3, "LOW": 2, "UNKNOWN": 1}.get(level, 0), 
                default="UNKNOWN", 
            ), 
        }) 
  
    if not bins: 
        raise ValueError("No analyzed video frames overlap the GPS track. Check the video_seconds alignment.") 
  
    segments = [] 
    for segment in sorted(bins.values(), key=lambda item: item["segment_index"]): 
        segment["hazard_categories"] = sorted(segment["hazard_categories"]) 
        segment["is_flagged"] = segment["hazard_detections"] > 0 
        segments.append(segment) 
  
    flagged_segments = sum(segment["is_flagged"] for segment in segments) 
    surveyed_distance_m = sum( 
        segment["end_distance_m"] - segment["start_distance_m"] 
        for segment in segments 
    ) 
    flagged_share_percent = flagged_segments / len(segments) * 100 
    route_coverage_percent = min(100.0, surveyed_distance_m / route_distance_m * 100) 
  
    return { 
        "route_distance_km": route_distance_m / 1000, 
        "surveyed_distance_km": surveyed_distance_m / 1000, 
        "route_coverage_percent": route_coverage_percent, 
        "analyzed_frames": matched_frames, 
        "surveyed_segments": len(segments), 
        "flagged_segments": flagged_segments, 
        "flagged_share_percent": flagged_share_percent, 
        "segment_size_m": segment_size_m, 
        "segments": segments, 
        "frame_points": frame_points, 
    } 
  
  
def save_route_survey(report: dict[str, Any], output_path: str | Path) -> str: 
    output = Path(output_path) 
    output.parent.mkdir(parents=True, exist_ok=True) 
    serializable = { 
        key: value 
        for key, value in report.items() 
        if key not in {"segments", "frame_points"} 
    } 
    serializable["segments"] = report["segments"] 
    serializable["saved_at"] = pd.Timestamp.now().isoformat(timespec="seconds") 
    output.write_text(json.dumps(serializable, indent=2), encoding="utf-8") 
    return str(output) 
  
  
def load_latest_route_survey(path: str | Path) -> dict[str, Any] | None: 
    report_path = Path(path)
    if not report_path.is_file():
        return None
    content = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise ValueError(f"Route report must contain a JSON object: {report_path}")
    return content

