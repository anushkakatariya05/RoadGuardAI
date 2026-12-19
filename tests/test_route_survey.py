import pandas as pd 
import pytest 
  
from modules.route_survey import ( 
    analyze_route_survey, 
    load_gps_track, 
    load_latest_route_survey, 
    save_route_survey, 
) 
  
  
def test_load_gps_track_validates_required_columns(tmp_path): 
    path = tmp_path / "gps.csv" 
    pd.DataFrame({"video_seconds": [0, 10], "latitude": [19.0, 19.001], "longitude": [74.0, 74.001]}).to_csv(path, 
index=False) 
    track = load_gps_track(path) 
    assert len(track) == 2 
  
  
def test_load_gps_track_rejects_invalid_coordinates(tmp_path): 
    path = tmp_path / "gps.csv" 
    pd.DataFrame({"video_seconds": [0, 10], "latitude": [91, 19], "longitude": [74, 74.001]}).to_csv(path, index=False) 
    with pytest.raises(ValueError, match="outside valid"): 
        load_gps_track(path) 
  
  
def test_route_damage_share_is_based_on_surveyed_segments_not_road_area(): 
    track = pd.DataFrame( 
        { 
            "video_seconds": [0.0, 10.0, 20.0], 
            "latitude": [0.0, 0.0, 0.0], 
            "longitude": [0.0, 0.001, 0.002], 
        } 
    ) 
    result = analyze_route_survey( 
        track, 
        [5.0, 15.0], 
        [[], [{"class_name": "pothole", "confidence": 0.85, "risk_level": "HIGH"}]], 
        segment_size_m=100, 
    ) 
  
    assert result["surveyed_segments"] == 2 
    assert result["flagged_segments"] == 1 
    assert result["flagged_share_percent"] == 50 
    assert 0 < result["route_coverage_percent"] <= 100 
  
  
def test_route_survey_rejects_unmatched_video_and_gps_times(): 
    track = pd.DataFrame( 
        { 
            "video_seconds": [5.0, 10.0], 
            "latitude": [19.0, 19.001], 
            "longitude": [74.0, 74.001], 
        } 
    ) 
    with pytest.raises(ValueError, match="overlap"): 
        analyze_route_survey(track, [0.0], [[]]) 
  
  
def test_route_survey_report_persists_without_frame_points(tmp_path): 
    report = { 
        "route_name": "Sangamner - Loni", 
        "route_distance_km": 10.0, 
        "surveyed_distance_km": 8.0, 
        "route_coverage_percent": 80.0, 
        "flagged_share_percent": 12.5, 
        "flagged_segments": 1, 
        "surveyed_segments": 8, 
        "segment_size_m": 100.0, 
        "gps_points": [[19.0, 74.0], [19.001, 74.001]], 
        "segments": [], 
        "frame_points": [{"latitude": 19.0, "longitude": 74.0}], 
    } 
    path = tmp_path / "latest.json" 
    save_route_survey(report, path) 
    loaded = load_latest_route_survey(path) 
  
    assert loaded["route_name"] == report["route_name"] 
    assert "frame_points" not in loaded 
    assert loaded["gps_points"] == report["gps_points"] 
    assert loaded["saved_at"]
