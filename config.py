from pathlib import Path 
PROJECT_ROOT = Path(__file__).resolve().parent 
DATA_DIR = PROJECT_ROOT / "data" 
MODELS_DIR = PROJECT_ROOT / "models" 
ASSETS_DIR = PROJECT_ROOT / "assets" 
HISTORY_FILE = DATA_DIR / "detection_history.csv" 
LATEST_ROUTE_SURVEY_FILE = DATA_DIR / "latest_route_survey.json" 
DEFAULT_MODEL_PATH = MODELS_DIR / "best.pt" 
REPORTS_DIR = DATA_DIR / "reports" 
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"} 
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"} 
HAZARD_LABELS = [ 
"pothole", 
"road crack", 
"road debris", 
"fallen object", 
"unknown", 
] 
RISK_COLORS = { 
"HIGH": "#d32f2f", 
"MEDIUM": "#f59e0b", 
"LOW": "#2e7d32", 
"UNKNOWN": "#6b7280", 
} 

