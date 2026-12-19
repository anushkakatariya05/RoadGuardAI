import pytest 
  
from modules import route_planner 
from modules.mapping import build_city_route_map 
from modules.route_planner import ( 
    RouteServiceError, 
    find_route_hazards, 
    get_driving_route, 
    search_indian_cities, 
) 
  
  
def test_search_indian_cities_restricts_results_and_normalizes_places(monkeypatch): 
    search_indian_cities.cache_clear() 
    monkeypatch.setattr( 
        route_planner, 
        "_request_json", 
        lambda url: [ 
            { 
                "lat": "19.57", 
                "lon": "74.21", 
                "name": "Sangamner", 
                "display_name": "Sangamner, Maharashtra, India", 
                "address": { 
                    "town": "Sangamner", 
                    "county": "Ahilyanagar", 
                    "state": "Maharashtra", 
                }, 
            }, 
            { 
                "lat": "19.571", 
                "lon": "74.211", 
                "name": "Sangamner", 
                "display_name": "Sangamner, Maharashtra, India", 
                "address": { 
                    "town": "Sangamner", 
                    "county": "Ahilyanagar", 
                    "state": "Maharashtra", 
                }, 
            }, 
            {"lat": "invalid", "lon": "74", "display_name": "Invalid"}, 
        ], 
    ) 
  
    results = search_indian_cities("Sangamner") 
  
    assert len(results) == 2 
    assert results[0] == { 
        "name": "Sangamner", 
        "display_name": "Sangamner, Ahilyanagar, Maharashtra · 19.5700, 74.2100", 
        "latitude": 19.57, 
        "longitude": 74.21, 
    } 
    assert results[0]["display_name"] != results[1]["display_name"] 
    search_indian_cities.cache_clear() 
  
  
def test_city_search_rejects_empty_query(): 
    with pytest.raises(ValueError, match="Enter a city"): 
        search_indian_cities(" ") 
  
  
def test_get_driving_route_parses_geojson_and_distance(monkeypatch): 
    monkeypatch.setattr( 
        route_planner, 
        "_request_json", 
        lambda url: { 
            "code": "Ok", 
            "routes": [{ 
                "distance": 1234.5, 
                "duration": 456.0, 
                "geometry": {"coordinates": [[74.0, 19.0], [74.01, 19.01]]}, 
            }], 
        }, 
    ) 
  
    result = get_driving_route((19.0, 74.0), (19.01, 74.01)) 
  
    assert result["points"] == [(19.0, 74.0), (19.01, 74.01)] 
    assert result["distance_m"] == 1234.5 
    assert result["duration_seconds"] == 456.0 
  
  
def test_get_driving_route_surfaces_service_failure(monkeypatch): 
    monkeypatch.setattr(route_planner, "_request_json", lambda url: {"code": "NoRoute", "routes": []}) 
  
    with pytest.raises(RouteServiceError, match="No driving route"): 
        get_driving_route((19.0, 74.0), (19.01, 74.01)) 

def test_find_route_hazards_matches_nearby_reports_and_ignores_demo_data(): 
    route = [(19.0, 74.0), (19.0, 74.02)] 
    records = [ 
        { 
            "detection_id": "POT-1", 
            "latitude": 19.0001, 
            "longitude": 74.01, 
            "hazard_category": "pothole", 
            "risk_level": "HIGH", 
        }, 
        { 
            "detection_id": "SIM-001", 
            "latitude": 19.0, 
            "longitude": 74.01, 
            "hazard_category": "pothole", 
        }, 
        { 
            "detection_id": "FAR-1", 
            "latitude": 19.01, 
            "longitude": 74.01, 
            "hazard_category": "road crack", 
        }, 
    ] 
  
    matches = find_route_hazards(route, records, proximity_m=100) 
  
    assert len(matches) == 1 
    assert matches[0]["detection_id"] == "POT-1" 
    assert matches[0]["distance_from_route_m"] == pytest.approx(11.12, rel=0.02) 
    assert matches[0]["route_distance_m"] > 1000 
  
  
def test_city_route_map_contains_selected_route_and_nearby_report(): 
    route = { 
        "points": [(19.0, 74.0), (19.01, 74.01)], 
        "start_name": "Sangamner", 
        "destination_name": "Loni", 
    } 
    reports = [{ 
        "latitude": 19.005, 
        "longitude": 74.005, 
        "hazard_category": "<pothole>", 
        "risk_level": "HIGH", 
        "reported_by": "<friend>", 
        "timestamp": "2026-10-29", 
        "distance_from_route_m": 12, 
        "route_distance_m": 700, 
    }] 
  
    html = build_city_route_map(route, reports).get_root().render() 
  
    assert "Sangamner to Loni" in html 
    assert "&lt;pothole&gt;" in html 
    assert "&lt;friend&gt;" in html 
    assert "Existing app report; not a new inspection." in html 
