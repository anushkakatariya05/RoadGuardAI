from __future__ import annotations 
  
import math 
from typing import Any 
  
  
def normalize_coordinates(latitude: Any, longitude: Any) -> tuple[float, float] | None: 
    """Return valid WGS84 coordinates, or None when input is incomplete/invalid.""" 
    try: 
        lat = float(latitude) 
        lon = float(longitude) 
    except (TypeError, ValueError): 
        return None 
  
    if not math.isfinite(lat) or not math.isfinite(lon): 
        return None 
    if not -90 <= lat <= 90 or not -180 <= lon <= 180: 
        return None 
    return lat, lon 
