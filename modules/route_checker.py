from __future__ import annotations 
  
import math 
from typing import Any 
  
from modules.geolocation import normalize_coordinates 
from modules.route_survey import haversine_meters 
  
  
def build_route_profile(gps_points: list[tuple[float, float]]) -> dict[str, Any]: 
    if len(gps_points) < 2: 
        raise ValueError("The saved route needs at least two GPS points.") 
  
    points = [normalize_coordinates(*point) for point in gps_points] 
    if any(point is None for point in points): 
        raise ValueError("The saved route contains invalid GPS coordinates.") 
    valid_points = [point for point in points if point is not None] 
    cumulative_distances = [0.0] 
    for first, second in zip(valid_points, valid_points[1:]): 
        cumulative_distances.append( 
            cumulative_distances[-1] + haversine_meters(*first, *second) 
        ) 
  
    route_distance_m = cumulative_distances[-1] 
    if not math.isfinite(route_distance_m) or route_distance_m <= 0: 
        raise ValueError("The saved GPS points do not describe a measurable route.") 
  
    return { 
        "points": valid_points, 
        "cumulative_distances_m": cumulative_distances, 
        "route_distance_m": route_distance_m, 
    } 
  
  
def interpolate_route_position(profile: dict[str, Any], distance_m: float) -> tuple[float, float]: 
    route_distance_m = profile["route_distance_m"] 
    if not math.isfinite(distance_m) or not 0 <= distance_m <= route_distance_m: 
        raise ValueError("Selected position must lie within the saved GPS route.") 
  
    distances = profile["cumulative_distances_m"] 
    points = profile["points"] 
    for index in range(len(distances) - 1): 
        if distance_m <= distances[index + 1]: 
            segment_length = distances[index + 1] - distances[index] 
            fraction = (distance_m - distances[index]) / segment_length if segment_length else 0.0 
            latitude = points[index][0] + fraction * (points[index + 1][0] - points[index][0]) 
            longitude = points[index][1] + fraction * (points[index + 1][1] - points[index][1]) 
            return latitude, longitude 
    return points[-1] 
  
  
def summarize_route_interval( 
    survey: dict[str, Any], 
    profile: dict[str, Any], 
    start_distance_m: float, 
    end_distance_m: float, 
) -> dict[str, Any]: 
    route_distance_m = profile["route_distance_m"] 
    if ( 
        not math.isfinite(start_distance_m) 
        or not math.isfinite(end_distance_m) 
        or start_distance_m < 0 
        or end_distance_m > route_distance_m 
        or start_distance_m >= end_distance_m 
    ): 
        raise ValueError("Choose a start and destination with a positive distance on the surveyed route.") 
  
    segment_size_m = float(survey["segment_size_m"]) 
    if not math.isfinite(segment_size_m) or segment_size_m <= 0: 
        raise ValueError("The saved survey has an invalid segment size.") 
  
    surveyed_by_index = { 
        int(segment["segment_index"]): segment 
        for segment in survey.get("segments", []) 
    } 
    segment_count = math.ceil(route_distance_m / segment_size_m) 
    selected_segments = [] 
    for index in range(segment_count): 
        segment_start = index * segment_size_m 
        segment_end = min((index + 1) * segment_size_m, route_distance_m) 
        if segment_end <= start_distance_m or segment_start >= end_distance_m: 
            continue 
        surveyed = surveyed_by_index.get(index) 
        selected_segments.append({ 
            "segment_index": index, 
            "start_distance_m": segment_start, 
            "end_distance_m": segment_end, 
            "frames_analyzed": int(surveyed["frames_analyzed"]) if surveyed else 0, 

            "hazard_categories": list(surveyed.get("hazard_categories", [])) if surveyed else [], 
            "is_flagged": bool(surveyed and surveyed.get("is_flagged")), 
            "is_sampled": surveyed is not None, 
            "latitude": surveyed.get("latitude") if surveyed else None, 
            "longitude": surveyed.get("longitude") if surveyed else None, 
        }) 
  
    sampled_segments = sum(segment["is_sampled"] for segment in selected_segments) 
    flagged_segments = sum(segment["is_flagged"] for segment in selected_segments) 
    return { 
        "start_distance_m": start_distance_m, 
        "end_distance_m": end_distance_m, 
        "distance_km": (end_distance_m - start_distance_m) / 1000, 
        "selected_segments": selected_segments, 
        "sampled_segments": sampled_segments, 
        "unsampled_segments": len(selected_segments) - sampled_segments, 
        "flagged_segments": flagged_segments, 
        "surveyed_segments": len(selected_segments), 
    } 
  
  
def route_interval_points( 
    profile: dict[str, Any], 
    start_distance_m: float, 
    end_distance_m: float, 
) -> list[tuple[float, float]]: 
    start_point = interpolate_route_position(profile, start_distance_m) 
    end_point = interpolate_route_position(profile, end_distance_m) 
    interior = [ 
        point 
        for point, distance in zip(profile["points"], profile["cumulative_distances_m"]) 
        if start_distance_m < distance < end_distance_m 
    ] 
    return [start_point, *interior, end_point] 
