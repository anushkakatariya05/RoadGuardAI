from modules.geolocation import normalize_coordinates 


def test_normalize_coordinates_accepts_valid_numeric_values(): 
    assert normalize_coordinates("19.076", "72.8777") == (19.076, 72.8777)


def test_normalize_coordinates_rejects_missing_or_non_numeric_values(): 
    assert normalize_coordinates(None, 72.8) is None
    assert normalize_coordinates("not-a-number", 72.8) is None


def test_normalize_coordinates_rejects_out_of_range_values(): 
    assert normalize_coordinates(91, 0) is None
    assert normalize_coordinates(0, 181) is None


def test_normalize_coordinates_rejects_infinite_values(): 
    assert normalize_coordinates(float("inf"), 0) is None

