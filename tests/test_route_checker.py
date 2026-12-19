import pytest 
  
from modules.mapping import build_route_check_map 
from modules.route_checker import ( 
    build_route_profile, 
    interpolate_route_position, 
    route_interval_points, 
    summarize_route_interval, 
) 
  
  
@pytest.fixture 
def gps_points(): 
    return [(0.0, 0.0), (0.0, 0.001), (0.0, 0.002)] 
  
  
@pytest.fixture 
def survey(): 
    return { 
        "segment_size_m": 100.0, 
        "segments": [ 
            { 
                "segment_index": 0, 
                "frames_analyzed": 2, 
                "hazard_categories": ["pothole"], 
                "is_flagged": True, 
                "latitude": 0.0, 
                "longitude": 0.0005, 
            }, 
            { 
                "segment_index": 1, 
                "frames_analyzed": 1, 
                "hazard_categories": [], 
                "is_flagged": False, 
                "latitude": 0.0, 
                "longitude": 0.0014, 
            }, 
        ], 
    } 
  
  
def test_route_profile_interpolates_coordinates(gps_points): 
    profile = build_route_profile(gps_points) 
    midpoint = interpolate_route_position(profile, profile["route_distance_m"] / 2) 
  
    assert midpoint[0] == pytest.approx(0.0) 
    assert midpoint[1] == pytest.approx(0.001) 
    assert profile["route_distance_m"] == pytest.approx(222.39, rel=0.01) 
  
  
def test_route_interval_reports_flagged_clear_and_unsampled_segments(gps_points, survey): 
    profile = build_route_profile(gps_points) 
    result = summarize_route_interval(survey, profile, 50.0, 210.0) 
  
    assert [segment["segment_index"] for segment in result["selected_segments"]] == [0, 1, 2] 
    assert result["flagged_segments"] == 1 
    assert result["sampled_segments"] == 2 
    assert result["unsampled_segments"] == 1 
  
  
def test_route_interval_requires_increasing_endpoints(gps_points, survey): 
    profile = build_route_profile(gps_points) 
  
    with pytest.raises(ValueError, match="positive distance"): 
        summarize_route_interval(survey, profile, 100.0, 100.0) 
  
  
def test_route_interval_path_and_map_show_selected_route(gps_points, survey): 
    profile = build_route_profile(gps_points) 
    summary = summarize_route_interval(survey, profile, 50.0, 210.0) 
    selected_points = route_interval_points(profile, 50.0, 210.0) 
    map_html = build_route_check_map(gps_points, selected_points, summary).get_root().render() 
  
    assert len(selected_points) == 3 
    assert "Selected start-to-destination section" in map_html 
    assert "pothole" in map_html 
    assert "Destination" in map_html 
