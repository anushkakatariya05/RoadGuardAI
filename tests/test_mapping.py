from modules.mapping import build_map 
  
  
def test_current_location_preview_is_distinguished_from_hazards(): 
    map_html = build_map( 
        [ 
            { 
                "record_kind": "current_location", 
                "latitude": 19.076, 
                "longitude": 72.8777, 
                "location_accuracy_meters": 15, 
            } 
        ], 
        center=(19.076, 72.8777), 
    ).get_root().render() 
  
    assert "Current device location" in map_html 
    assert "Not saved as a hazard marker." in map_html 
