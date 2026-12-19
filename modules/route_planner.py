from __future__ import annotations 
  
import json 
import math 
import threading 
import time 
from functools import lru_cache 
from typing import Any 
from urllib.error import HTTPError, URLError 
from urllib.parse import urlencode 
from urllib.request import Request, urlopen 
  
from modules.geolocation import normalize_coordinates 
from modules.route_survey import haversine_meters 
  
NOMINATIM_SEARCH_URL = "https://nominatim.openstreetmap.org/search" 
OSRM_ROUTE_URL = "https://router.project-osrm.org/route/v1/driving" 
REQUEST_TIMEOUT_SECONDS = 20 
MAX_RESPONSE_BYTES = 10 * 1024 * 1024 
GEOCODER_REQUEST_INTERVAL_SECONDS = 1.1 
ROUTE_REPORT_PROXIMITY_M = 100.0 
_geocoder_lock = threading.Lock() 
_last_geocoder_request = 0.0 
  
  
class RouteServiceError(ValueError): 
    """Raised when an external geocoding or road-routing service fails.""" 
  
  
def _request_json(url: str) -> Any: 
    request = Request( 
        url, 
        headers={ 
            "Accept": "application/json", 
            "User-Agent": "RoadGuardAI/1.0 (local road safety dashboard)", 
        }, 
    ) 
    try: 
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response: 
            body = response.read(MAX_RESPONSE_BYTES + 1) 
    except HTTPError as error: 
        raise RouteServiceError(f"Location service returned HTTP {error.code}.") from error 
    except (URLError, TimeoutError, OSError) as error: 
        raise RouteServiceError(f"Could not reach the location service: {error.reason if isinstance(error, URLError) else 
error}") from error 
  
    if len(body) > MAX_RESPONSE_BYTES: 
        raise RouteServiceError("Location service response exceeded the size limit.") 
    try: 
        return json.loads(body) 
    except (UnicodeDecodeError, json.JSONDecodeError) as error: 
        raise RouteServiceError("Location service returned invalid JSON.") from error 
  
  
@lru_cache(maxsize=256) 
def search_indian_cities(query: str) -> tuple[dict[str, Any], ...]: 
    cleaned_query = query.strip() 
    if not cleaned_query: 
        raise ValueError("Enter a city or place name to search.") 
    if len(cleaned_query) > 120: 
        raise ValueError("City search must be 120 characters or fewer.") 
  
    params = urlencode({ 
        "q": cleaned_query, 
        "format": "jsonv2", 
        "countrycodes": "in", 
        "limit": 5, 
        "addressdetails": 1, 
        "accept-language": "en", 
    }) 
    global _last_geocoder_request 
    with _geocoder_lock: 
        elapsed = time.monotonic() - _last_geocoder_request 
        if elapsed < GEOCODER_REQUEST_INTERVAL_SECONDS: 
            time.sleep(GEOCODER_REQUEST_INTERVAL_SECONDS - elapsed) 
        _last_geocoder_request = time.monotonic() 
        results = _request_json(f"{NOMINATIM_SEARCH_URL}?{params}") 
  
    if not isinstance(results, list): 
        raise RouteServiceError("City search returned an unexpected response.") 
  
    cities = [] 
    for item in results: 
        if not isinstance(item, dict): 
            continue 
        coordinates = normalize_coordinates(item.get("lat"), item.get("lon")) 
        if coordinates is None: 
            continue 

        address = item.get("address") 
        if not isinstance(address, dict): 
            address = {} 
        city_name = ( 
            address.get("city") 
            or address.get("town") 
            or address.get("village") 
            or address.get("municipality") 
            or item.get("name") 
            or cleaned_query 
        ) 
        district = address.get("state_district") or address.get("county") 
        state = address.get("state") 
        display_parts = [str(city_name)] 
        if district and str(district).lower() != str(city_name).lower(): 
            display_parts.append(str(district)) 
        if state and str(state).lower() not in {part.lower() for part in display_parts}: 
            display_parts.append(str(state)) 
        display_name = ", ".join(display_parts) 
        cities.append({ 
            "name": str(city_name), 
            "display_name": str(display_name), 
            "latitude": coordinates[0], 
            "longitude": coordinates[1], 
        }) 
  
    if not cities: 
        return () 
  
    label_counts: dict[str, int] = {} 
    for city in cities: 
        label_counts[city["display_name"]] = label_counts.get(city["display_name"], 0) + 1 
    for city in cities: 
        if label_counts[city["display_name"]] > 1: 
            city["display_name"] = ( 
                f"{city['display_name']} · " 
                f"{city['latitude']:.4f}, {city['longitude']:.4f}" 
            ) 
    return tuple(cities) 
  
  
def get_driving_route( 
    start: tuple[float, float], 
    destination: tuple[float, float], 
) -> dict[str, Any]: 
    start_coordinates = normalize_coordinates(*start) 
    destination_coordinates = normalize_coordinates(*destination) 
    if start_coordinates is None or destination_coordinates is None: 
        raise ValueError("Start and destination must be valid latitude/longitude coordinates.") 
    if start_coordinates == destination_coordinates: 
        raise ValueError("Choose different start and destination locations.") 
  
    start_latitude, start_longitude = start_coordinates 
    destination_latitude, destination_longitude = destination_coordinates 
    coordinates = ( 
        f"{start_longitude:.6f},{start_latitude:.6f};" 
        f"{destination_longitude:.6f},{destination_latitude:.6f}" 
    ) 
    params = urlencode({"overview": "full", "geometries": "geojson", "steps": "false"}) 
    response = _request_json(f"{OSRM_ROUTE_URL}/{coordinates}?{params}") 
    if not isinstance(response, dict) or response.get("code") != "Ok": 
        code = response.get("code", "unknown") if isinstance(response, dict) else "unknown" 
        raise RouteServiceError(f"No driving route was found ({code}).") 
  
    routes = response.get("routes") 
    if not isinstance(routes, list) or not routes or not isinstance(routes[0], dict): 
        raise RouteServiceError("The routing service returned no road route.") 
    route = routes[0] 
    geometry = route.get("geometry") 
    coordinates_list = geometry.get("coordinates") if isinstance(geometry, dict) else None 
    if not isinstance(coordinates_list, list) or len(coordinates_list) < 2: 
        raise RouteServiceError("The routing service returned an invalid road geometry.") 
  
    points = [] 
    for coordinate in coordinates_list: 
        if not isinstance(coordinate, list) or len(coordinate) < 2: 
            continue 
        normalized = normalize_coordinates(coordinate[1], coordinate[0]) 
        if normalized is not None: 
            points.append(normalized) 
    if len(points) < 2: 
        raise RouteServiceError("The routing service returned no usable road geometry.") 
  
    distance_m = route.get("distance") 
    duration_seconds = route.get("duration") 
    if ( 
        not isinstance(distance_m, (int, float)) 
        or not math.isfinite(distance_m) 
        or distance_m <= 0 
        or not isinstance(duration_seconds, (int, float)) 
        or not math.isfinite(duration_seconds) 
        or duration_seconds < 0 
    ): 
        raise RouteServiceError("The routing service returned invalid distance or duration.") 

    return { 
        "points": points, 
        "distance_m": float(distance_m), 
        "duration_seconds": float(duration_seconds), 
    } 
  
  
def _point_to_segment_distance_m( 
    point: tuple[float, float], 
    start: tuple[float, float], 
    end: tuple[float, float], 
) -> tuple[float, float]: 
    latitude, longitude = point 
    reference_latitude = math.radians(latitude) 
    start_x = math.radians(start[1] - longitude) * 6_371_000 * math.cos(reference_latitude) 
    start_y = math.radians(start[0] - latitude) * 6_371_000 
    end_x = math.radians(end[1] - longitude) * 6_371_000 * math.cos(reference_latitude) 
    end_y = math.radians(end[0] - latitude) * 6_371_000 
    delta_x = end_x - start_x 
    delta_y = end_y - start_y 
    length_squared = delta_x * delta_x + delta_y * delta_y 
    fraction = ( 
        max(0.0, min(1.0, -(start_x * delta_x + start_y * delta_y) / length_squared)) 
        if length_squared 
        else 0.0 
    ) 
    closest_x = start_x + fraction * delta_x 
    closest_y = start_y + fraction * delta_y 
    distance_m = math.hypot(closest_x, closest_y) 
    segment_length = haversine_meters(*start, *end) 
    return distance_m, fraction * segment_length 
  
  
def find_route_hazards( 
    route_points: list[tuple[float, float]], 
    records: list[dict[str, Any]], 
    proximity_m: float = ROUTE_REPORT_PROXIMITY_M, 
) -> list[dict[str, Any]]: 
    if len(route_points) < 2: 
        raise ValueError("A route needs at least two points to check saved reports.") 
    if not math.isfinite(proximity_m) or proximity_m < 0: 
        raise ValueError("Route report search distance cannot be negative.") 
    if any(normalize_coordinates(*point) is None for point in route_points): 
        raise ValueError("The route contains invalid coordinates.") 
  
    route_distance_m = 0.0 
    route_segments = [] 
    for start, end in zip(route_points, route_points[1:]): 
        length_m = haversine_meters(*start, *end) 
        route_segments.append((route_distance_m, start, end, length_m)) 
        route_distance_m += length_m 
  
    matches = [] 
    for record in records: 
        if str(record.get("detection_id", "")).startswith("SIM-"): 
            continue 
        if record.get("record_kind") == "current_location": 
            continue 
        if "synthetic demo" in str(record.get("location_note", "")).lower(): 
            continue 
        if str(record.get("hazard_category", "")).strip().lower() in {"", "unknown"}: 
            continue 
        coordinates = normalize_coordinates(record.get("latitude"), record.get("longitude")) 
        if coordinates is None: 
            continue 
  
        nearest = None 
        for segment_start_distance, start, end, _ in route_segments: 
            distance_m, along_segment_m = _point_to_segment_distance_m(coordinates, start, end) 
            if nearest is None or distance_m < nearest["distance_from_route_m"]: 
                nearest = { 
                    "distance_from_route_m": distance_m, 
                    "route_distance_m": segment_start_distance + along_segment_m, 
                } 
        if nearest and nearest["distance_from_route_m"] <= proximity_m: 
            matches.append({ 
                **record, 
                "latitude": coordinates[0], 
                "longitude": coordinates[1], 
                **nearest, 
            }) 
  
    return sorted(matches, key=lambda match: match["route_distance_m"]) 
