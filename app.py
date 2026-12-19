from __future__ import annotations 
  
from datetime import datetime 
from html import escape 
from pathlib import Path 
from uuid import uuid4 
  
import pandas as pd 
import plotly.express as px 
import streamlit as st 
from streamlit_folium import st_folium 
from streamlit.components.v1 import declare_component 
  
from config import DATA_DIR, HISTORY_FILE, LATEST_ROUTE_SURVEY_FILE, MODELS_DIR 
from modules.analytics import summarize_records 
from modules.database import DetectionHistoryStore 
from modules.detector import RoadDetector 
from modules.geolocation import normalize_coordinates 
from modules.image_processor import draw_detections, load_image, save_image, validate_image_file 
from modules.mapping import ( 
    build_city_route_map, 
    build_map, 
    build_route_check_map, 
    build_route_map, 
) 
from modules.report_generator import generate_pdf_report 
from modules.risk_assessment import RiskAssessmentEngine, assess_hazard 
from modules.route_planner import ( 
    ROUTE_REPORT_PROXIMITY_M, 
    RouteServiceError, 
    find_route_hazards, 
    get_driving_route, 
    search_indian_cities, 
) 
from modules.route_survey import analyze_route_survey, load_gps_track, load_latest_route_survey, save_route_survey 
from modules.video_processor import (
    build_processed_video,
    sample_frames,
    sample_frames_with_times,
    unique_hazard_summary,
    validate_video_file,
)
  
st.set_page_config(page_title="RoadGuard AI · Sangamner–Loni", page_icon="             ", layout="wide") 
  
ROUTE_NAME = "Sangamner - Loni" 
  
GEOLOCATION_COMPONENT_DIR = Path(__file__).parent.resolve() / "components" / "geolocation"
browser_geolocation = declare_component( 
    "roadguard_browser_geolocation", 
    path=GEOLOCATION_COMPONENT_DIR,
) 
  
st.markdown( 
    """ 
    <style> 
        .stApp { 
            background: linear-gradient(135deg, #07111d 0%, #0d1724 45%, #111827 100%); 
            color: #e5eefb; 
        } 
        [data-testid="stAppViewContainer"] { 
            background: 
                radial-gradient(ellipse at 82% 4%, rgba(14, 165, 233, 0.19), transparent 34%), 
                radial-gradient(ellipse at 8% 38%, rgba(124, 58, 237, 0.11), transparent 38%), 
                linear-gradient(135deg, #07111d 0%, #0d1724 48%, #111827 100%); 
        } 
        [data-testid="stHeader"] { 
            background: rgba(7, 17, 29, 0.75); 
        } 
        .stSidebar > div:first-child { 
            background: rgba(15, 23, 42, 0.95); 
            border-right: 1px solid rgba(148, 163, 184, 0.2); 
        } 
        .block-container { 
            padding-top: 2rem; 
            padding-bottom: 2rem; 
        } 
        h1, h2, h3, h4 { 
            color: #f8fafc; 
        } 
        .stMetric { 
            background: linear-gradient(145deg, rgba(24, 42, 67, 0.94), rgba(15, 23, 42, 0.84)); 
            border: 1px solid rgba(125, 211, 252, 0.2); 
            border-radius: 18px; 
            padding: 0.9rem 1rem; 
            box-shadow: 0 14px 34px rgba(0, 0, 0, 0.2); 
            transition: transform 160ms ease, border-color 160ms ease; 
        } 
        .stMetric:hover { 
            transform: translateY(-2px); 
            border-color: rgba(56, 189, 248, 0.48); 
        } 
        .route-hero { 
            position: relative; 

            display: flex; 
            align-items: center; 
            justify-content: space-between; 
            gap: 1rem; 
            overflow: hidden; 
            min-height: 250px; 
            padding: 1.8rem 2rem; 
            margin: 0.2rem 0 1.6rem; 
            border: 1px solid rgba(125, 211, 252, 0.28); 
            border-radius: 26px; 
            background: 
                radial-gradient(ellipse at 76% 50%, rgba(14, 165, 233, 0.2), transparent 42%), 
                linear-gradient(120deg, rgba(30, 58, 100, 0.96), rgba(18, 33, 56, 0.94) 56%, rgba(15, 23, 42, 0.98)); 
            box-shadow: 0 24px 70px rgba(2, 8, 23, 0.34), inset 0 1px rgba(255,255,255,0.06); 
        } 
        .route-hero::before { 
            position: absolute; 
            inset: 0; 
            content: ""; 
            pointer-events: none; 
            opacity: 0.18; 
            background-image: radial-gradient(rgba(186, 230, 253, 0.7) 0.7px, transparent 0.7px); 
            background-size: 19px 19px; 
            mask-image: linear-gradient(90deg, transparent, black); 
        } 
        .route-hero-copy { 
            position: relative; 
            z-index: 1; 
            flex: 0 0 40%; 
        } 
        .route-hero-kicker { 
            color: #7dd3fc; 
            font-size: 0.74rem; 
            font-weight: 800; 
            letter-spacing: 0.2em; 
        } 
        .route-hero-title { 
            margin: 0.55rem 0 0.45rem; 
            color: #f8fafc; 
            font-size: clamp(2rem, 4vw, 3.25rem); 
            font-weight: 850; 
            letter-spacing: -0.045em; 
            line-height: 1.04; 
        } 
        .route-hero-subtitle { 
            max-width: 430px; 
            color: #cbd5e1; 
            font-size: 0.98rem; 
            line-height: 1.6; 
        } 
        .route-hero-art { 
            position: relative; 
            z-index: 1; 
            flex: 1 1 58%; 
            min-width: 0; 
            filter: drop-shadow(0 10px 24px rgba(34, 211, 238, 0.15)); 
        } 
        .route-hero-art svg { 
            display: block; 
            width: 100%; 
            height: auto; 
        } 
        .city-route-card { 
            position: relative; 
            overflow: hidden; 
            padding: 1.1rem 1.35rem; 
            margin: 0.6rem 0 1.25rem; 
            border: 1px solid rgba(103, 232, 249, 0.2); 
            border-radius: 18px; 
            background: linear-gradient(110deg, rgba(14, 116, 144, 0.23), rgba(30, 41, 59, 0.68) 58%, rgba(91, 33, 182, 
0.18)); 
            box-shadow: inset 0 1px rgba(255,255,255,0.04); 
        } 
        .city-route-card-label { 
            color: #67e8f9; 
            font-size: 0.7rem; 
            font-weight: 800; 
            letter-spacing: 0.18em; 
        } 
        .city-route-card-title { 
            margin-top: 0.32rem; 
            color: #f8fafc; 
            font-size: 1.2rem; 
            font-weight: 750; 
        } 
        .city-route-card-detail { 
            margin-top: 0.28rem; 
            color: #cbd5e1; 
            font-size: 0.88rem; 
        } 
        @media (max-width: 700px) { 
            .route-hero { 
                align-items: flex-start; 
                flex-direction: column; 

                padding: 1.4rem; 
            } 
            .route-hero-copy, .route-hero-art { 
                flex-basis: auto; 
                width: 100%; 
            } 
        } 
        [data-testid="stMetricLabel"] { 
            color: #a9bdd4; 
        } 
        [data-testid="stMetricValue"] { 
            color: #f8fafc; 
        } 
        .stButton > button { 
            border-radius: 11px; 
            background: linear-gradient(90deg, #2563eb, #06b6d4); 
            color: white; 
            border: none; 
            font-weight: 600; 
            transition: transform 120ms ease, box-shadow 120ms ease; 
            box-shadow: 0 6px 18px rgba(37, 99, 235, 0.18); 
        } 
        .stButton > button:hover { 
            transform: translateY(-1px); 
            box-shadow: 0 10px 24px rgba(37, 99, 235, 0.3); 
        } 
        .stDataFrame, .stTable { 
            background: rgba(15, 23, 42, 0.72); 
            color: #e2e8f0; 
        } 
        [data-testid="stVerticalBlockBorderWrapper"] { 
            border-color: rgba(148, 163, 184, 0.18); 
            border-radius: 16px; 
            background: rgba(15, 23, 42, 0.38); 
        } 
        div[data-testid="stPlotlyChart"] { 
            border: 1px solid rgba(148, 163, 184, 0.14); 
            border-radius: 16px; 
            padding: 0.5rem; 
            background: rgba(15, 23, 42, 0.5); 
        } 
        .stTabs [role="tablist"] > button { 
            color: #cbd5e1; 
        } 
        .stTabs [role="tablist"] > button[aria-selected="true"] { 
            background: rgba(37, 99, 235, 0.18); 
            color: white; 
            border-bottom: 2px solid #60a5fa; 
        } 
    </style> 
    """, 
    unsafe_allow_html=True, 
) 
  
  
@st.cache_resource 
def load_detector() -> RoadDetector: 
    return RoadDetector(model_path=MODELS_DIR / "best.pt") 
  
  
store = DetectionHistoryStore(HISTORY_FILE) 
  
  
def current_reporter_name() -> str: 
    return str(st.session_state.get("reporter_name", "")).strip()[:60] or "Guest" 
  
  
def save_detection_record(record: dict) -> dict: 
    return store.append_record({ 
        **record, 
        "reported_by": current_reporter_name(), 
    }) 
  
  
def layout_sidebar(): 
    with st.sidebar: 
        st.title("              RoadGuard AI") 
        st.caption("Intelligent road hazard detection and risk mapping") 
        st.session_state.setdefault("reporter_name", "Guest") 
        st.text_input( 
            "Your name", 
            key="reporter_name", 
            max_chars=60, 
            help="Added to hazard reports you save. This is a display name, not a login.", 
        ) 
        st.caption(f"Welcome, {current_reporter_name()}") 
        st.caption("Your name labels reports; it does not create an account or protect access.") 
        nav = st.radio( 
            "Navigation", 
            ["Dashboard", "Route Survey", "Route Checker", "Image Detection", "Video Analysis", "Risk Map", "History", 
"Analytics", "Reports", "About & Help"], 
            index=0, 
        ) 

        st.divider() 
        st.markdown("### Model status")
        model_status = load_detector().get_model_status() 
        if model_status["status"] == "loaded": 
            st.success("Custom model available") 
        else: 
            st.warning("No trained model found; image/video heuristics available.")
        st.markdown("CPU-friendly and local only.") 
        return nav 
  
  
def render_dashboard(): 
    st.markdown( 
        """ 
        <section class="route-hero"> 
            <div class="route-hero-copy"> 
                <div class="route-hero-kicker">ROAD SAFETY · FIELD INTELLIGENCE</div> 
                <div class="route-hero-title">RoadGuard AI</div> 
                <div style="font-size:1.12rem;font-weight:700;color:#e0f2fe;">Sangamner <span 
style="color:#22d3ee;">to</span> Loni</div> 
                <div class="route-hero-subtitle">A focused road-condition dashboard for one corridor. Turn local video and 
GPS tracks into clear, mapped screening results.</div> 
            </div> 
            <div class="route-hero-art"> 
                <svg viewBox="0 0 680 250" role="img" aria-label="Illustrated road connecting Sangamner to Loni"> 
                    <defs> 
                        <linearGradient id="routeGlow" x1="0" x2="1"> 
                            <stop offset="0" stop-color="#38bdf8"/> 
                            <stop offset="0.55" stop-color="#22d3ee"/> 
                            <stop offset="1" stop-color="#a78bfa"/> 
                        </linearGradient> 
                        <linearGradient id="roadSurface" x1="0" x2="0" y1="0" y2="1"> 
                            <stop offset="0" stop-color="#334155"/> 
                            <stop offset="1" stop-color="#172033"/> 
                        </linearGradient> 
                        <filter id="pinGlow" x="-100%" y="-100%" width="300%" height="300%"> 
                            <feGaussianBlur stdDeviation="7" result="blur"/> 
                            <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge> 
                        </filter> 
                    </defs> 
                    <path d="M22 182 C105 130 153 145 220 107 S333 56 396 107 S490 193 551 127 S612 64 662 73" fill="none" 
stroke="#38bdf8" stroke-opacity=".12" stroke-width="46" stroke-linecap="round"/> 
                    <path d="M22 182 C105 130 153 145 220 107 S333 56 396 107 S490 193 551 127 S612 64 662 73" fill="none" 
stroke="url(#roadGlow)" stroke-opacity=".35" stroke-width="30" stroke-linecap="round"/> 
                    <path d="M22 182 C105 130 153 145 220 107 S333 56 396 107 S490 193 551 127 S612 64 662 73" fill="none" 
stroke="url(#roadSurface)" stroke-width="23" stroke-linecap="round"/> 
                    <path d="M22 182 C105 130 153 145 220 107 S333 56 396 107 S490 193 551 127 S612 64 662 73" fill="none" 
stroke="#e0f2fe" stroke-opacity=".86" stroke-width="2.4" stroke-dasharray="9 12" stroke-linecap="round"/> 
                    <circle cx="22" cy="182" r="13" fill="#38bdf8" fill-opacity=".2" filter="url(#pinGlow)"/> 
                    <circle cx="22" cy="182" r="7" fill="#7dd3fc" stroke="#e0f2fe" stroke-width="2"/> 
                    <circle cx="662" cy="73" r="13" fill="#a78bfa" fill-opacity=".22" filter="url(#pinGlow)"/> 
                    <circle cx="662" cy="73" r="7" fill="#c4b5fd" stroke="#f5f3ff" stroke-width="2"/> 
                    <g fill="#e0f2fe" font-family="sans-serif" font-size="15" font-weight="700"> 
                        <text x="12" y="221">SANGAMNER</text> 
                        <text x="565" y="42">LONI</text> 
                    </g> 
                    <g fill="#7dd3fc" opacity=".8"> 
                        <circle cx="139" cy="52" r="2"/><circle cx="164" cy="72" r="2"/> 
                        <circle cx="495" cy="45" r="2"/><circle cx="527" cy="218" r="2"/> 
                        <circle cx="304" cy="208" r="2"/><circle cx="355" cy="34" r="2"/> 
                    </g> 
                    <path d="M116 222h60M484 19h48" stroke="#7dd3fc" stroke-opacity=".3" stroke-width="1"/> 
                </svg> 
            </div> 
        </div> 
        """, 
        unsafe_allow_html=True, 
    ) 
    records = store.load_records() 
    summary = summarize_records(records) 
    metrics = summary.get("summary", {}) 
    route_survey = load_latest_route_survey(LATEST_ROUTE_SURVEY_FILE) 
    model_status = load_detector().get_model_status() 
    high = metrics.get("high", 0) 
    medium = metrics.get("medium", 0) 
    low = metrics.get("low", 0) 
    located_reports = sum( 
        1 for record in records 
        if normalize_coordinates(record.get("latitude"), record.get("longitude")) is not None 
    ) 
  
    status_left, status_right = st.columns([2, 1]) 
    with status_left: 
        st.markdown("#### Dedicated study route") 
        st.markdown( 
            '<div style="font-size:1.55rem;font-weight:750;color:#f8fafc;">Sangamner <span style="color:#38bdf8;">→</span> Loni</div>',
            unsafe_allow_html=True, 
        ) 
        st.caption("This project is focused on the Sangamner–Loni road. Survey results use the GPS track uploaded with each video.")
    with status_right: 
        if model_status["status"] == "loaded": 
            st.success(f"Road model ready · {len(model_status.get('classes', []))} classes") 

        else: 
            st.warning("Trained road model not installed") 
            st.caption("Train and place your custom model at models/best.pt.") 
  
    st.divider() 
    st.subheader("Latest Sangamner–Loni survey") 
    if route_survey and route_survey.get("route_name") == ROUTE_NAME: 
        k1, k2, k3, k4 = st.columns(4) 
        k1.metric("GPS route length", f"{route_survey['route_distance_km']:.1f} km") 
        k2.metric( 
            "Sampled segment coverage", 
            f"{route_survey['route_coverage_percent']:.1f}%", 
            help="Share of GPS route length represented by segments containing at least one analyzed frame; not continuous video coverage.", 
        ) 
        k3.metric( 
            "Hazard-flagged segments", 
            f"{route_survey['flagged_share_percent']:.1f}%", 
            help="Share of surveyed 100 m route segments with at least one model detection; not damaged pavement area or accident probability.", 
        ) 
        k4.metric("Flagged segments", f"{route_survey['flagged_segments']} / {route_survey['surveyed_segments']}") 
        st.caption( 
            f"Last survey: {route_survey.get('saved_at', 'time unavailable')} · " 
            f"segment size: {route_survey['segment_size_m']:.0f} m · " 
            "coverage counts GPS segments with at least one analyzed frame (not continuous visual coverage); flagged means the model found a hazard in sampled footage." 
        ) 
    else: 
        st.info("No Sangamner–Loni survey has been saved yet. Run Route Survey with a trained model and aligned GPS track to populate this panel.") 
  
    planned_route = st.session_state.get("last_city_route_summary") 
    if planned_route: 
        route_title = ( 
            f"{escape(planned_route['start_name'])} " 
            f"<span style='color:#67e8f9;'>→</span> " 
            f"{escape(planned_route['destination_name'])}" 
        ) 
        route_detail = ( 
            f"{planned_route['distance_km']:.1f} km · " 
            f"{planned_route['reported_hazards']} saved geotagged report(s) near this route" 
        ) 
        route_label = "LAST CITY ROUTE CHECK" 
    else: 
        route_title = "Pick any two cities in India" 
        route_detail = "Plan a road route and check nearby saved hazard reports from Route Checker." 
        route_label = "CITY-TO-CITY ROUTE INTELLIGENCE" 
    st.markdown( 
        f""" 
        <div class="city-route-card"> 
            <div class="city-route-card-label">{route_label}</div> 
            <div class="city-route-card-title">{route_title}</div> 
            <div class="city-route-card-detail">{route_detail}</div> 
        </div> 
        """, 
        unsafe_allow_html=True, 
    ) 
  
    st.subheader("RoadGuard activity") 
    st.caption("These counts include all image/video reports saved in this app; they are not corridor-only statistics.") 
    c1, c2, c3, c4 = st.columns(4) 
    c1.metric("Recorded detections", metrics.get("total", 0)) 
    c2.metric("High risk", high) 
    c3.metric("Medium risk", medium) 
    c4.metric("Located reports", located_reports) 
  
    chart_col, latest_col = st.columns([1.2, 0.8]) 
    with chart_col: 
        st.markdown("#### Road findings by category") 
        hazard_dist = pd.DataFrame( 
            list(summary.get("hazard_distribution", {}).items()), 
            columns=["Hazard", "Count"], 
        ) 
        if not hazard_dist.empty: 
            fig = px.bar( 
                hazard_dist, 
                x="Hazard", 
                y="Count", 
                color="Hazard", 
                color_discrete_sequence=["#ef4444", "#f97316", "#eab308", "#22c55e", "#38bdf8"], 
                template="plotly_dark", 
            ) 
            fig.update_layout( 
                paper_bgcolor="rgba(0,0,0,0)", 
                plot_bgcolor="rgba(0,0,0,0)", 
                margin=dict(l=12, r=12, t=12, b=12), 
                showlegend=False, 
            ) 
            st.plotly_chart(fig, use_container_width=True) 
        else: 
            st.caption("Charts will populate from real detections and saved reports.") 
  
    with latest_col: 

        st.markdown("#### Risk profile") 
        risk_dist = pd.DataFrame( 
            list(summary.get("risk_distribution", {}).items()), 
            columns=["Risk", "Count"], 
        ) 
        if not risk_dist.empty: 
            fig = px.pie( 
                risk_dist, 
                names="Risk", 
                values="Count", 
                hole=0.64, 
                color="Risk", 
                color_discrete_map={ 
                    "HIGH": "#ef4444", 
                    "MEDIUM": "#f59e0b", 
                    "LOW": "#22c55e", 
                    "UNKNOWN": "#6b7280", 
                }, 
                template="plotly_dark", 
            ) 
            fig.update_layout( 
                paper_bgcolor="rgba(0,0,0,0)", 
                plot_bgcolor="rgba(0,0,0,0)", 
                margin=dict(l=8, r=8, t=8, b=8), 
                legend=dict(orientation="h", y=-0.08), 
            ) 
            st.plotly_chart(fig, use_container_width=True) 
        else: 
            st.caption("Risk distribution appears after detections are recorded.") 
  
    st.markdown("#### Recent app reports") 
    if records: 
        recent_df = pd.DataFrame(summary["recent_detections"]) 
        visible_columns = [ 
            column for column in 
            ["timestamp", "reported_by", "input_filename", "hazard_category", "risk_level", "confidence", "latitude", 
"longitude"] 
            if column in recent_df.columns 
        ] 
        st.dataframe(recent_df[visible_columns], use_container_width=True, hide_index=True) 
    else: 
        st.caption("No field reports yet. Begin with a trained-model survey or an image/video analysis.") 
  
  
def render_route_survey(): 
    st.title("Sangamner–Loni Road Survey") 
    st.markdown(
        "Measure road-condition **screening results** for the Sangamner–Loni study route using a trained road-damage model, "
        "video, and a time-aligned GPS CSV." 
    ) 
    st.warning( 
        "This page reports the share of GPS route segments containing analyzed frames where the model flagged a hazard. " 
        "It does not measure damaged pavement area, certify road safety, or predict accident probability." 
    ) 
  
    detector = load_detector() 
    model_status = detector.get_model_status() 
    if model_status["status"] != "loaded": 
        st.error( 
            "Route surveys require a trained road-damage model. Heuristic mode is intentionally disabled "
            "for corridor percentages."
        ) 
        st.code( 
            "python train_model.py --data path\\to\\dataset.yaml " 
            "--model path\\to\\local_weights.pt --epochs 50 --device cpu", 
            language="powershell", 
        ) 
        st.caption( 
            "No dataset or model weights were found in this project, so no real Sangamner–Loni " 
            "condition percentage can be calculated yet." 
        ) 
        return 
  
    model_classes = model_status.get("classes", []) 
    supported_classes = [ 
        name for name in model_classes 
        if RiskAssessmentEngine.normalize_category(name) != "unknown" 
    ] 
    if not supported_classes: 
        st.error( 
            "The installed model does not expose supported road-damage classes. " 
            "Train it with crack or pothole labels, then replace models/best.pt." 
        ) 
        st.caption(f"Model classes: {', '.join(model_classes) or 'none reported'}") 
        return 
  
    st.success(f"Road-damage model loaded · supported classes: {', '.join(supported_classes)}") 
    st.caption( 
        "For a regional model, combine a suitably licensed road-damage dataset with locally captured, " 
        "labeled road images from the Sangamner–Loni road. Social-media scraping is not used." 
    ) 
    st.info("This app does not verify that uploaded GPS coordinates lie on the Sangamner–Loni road. Check that the track matches the route before analyzing it.")

    with st.expander("How to prepare route footage and GPS data"): 
        st.markdown( 
            """ 
            1. Record a forward-facing road video and a GPS log during the same trip. 
            2. Export GPS data to CSV with exactly these columns: `video_seconds`, `latitude`, `longitude`. 
            3. `video_seconds` starts at 0 at the beginning of the uploaded video and increases in seconds. 
            4. Keep GPS/video timing aligned. The app interpolates between GPS points for sampled frames. 
            5. Coverage counts route segments containing at least one analyzed frame; flagged share is the fraction of 
those segments with one or more model detections. 
            """ 
        ) 
        template_path = Path(__file__).resolve().parent / "assets" / "route_gps_template.csv" 
        if template_path.exists(): 
            st.download_button( 
                "Download GPS CSV template", 
                data=template_path.read_bytes(), 
                file_name="route_gps_template.csv", 
                mime="text/csv", 
            ) 
  
    video_file = st.file_uploader( 
        "Upload Sangamner–Loni road video", 
        type=["mp4", "avi", "mov"], 
        key="route_survey_video", 
    ) 
    gps_file = st.file_uploader( 
        "Upload time-aligned GPS CSV", 
        type=["csv"], 
        key="route_survey_gps", 
    ) 
    st.text_input("Study route", value=ROUTE_NAME, disabled=True) 
  
    settings_left, settings_middle, settings_right = st.columns(3) 
    sample_interval = settings_left.slider( 
        "Sample one frame every (seconds)", 
        min_value=0.5, 
        max_value=10.0, 
        value=2.0, 
        step=0.5, 
    ) 
    max_frames = settings_middle.slider( 
        "Maximum frames to analyze", 
        min_value=20, 
        max_value=300, 
        value=120, 
        step=20, 
    ) 
    segment_size = settings_right.selectbox( 
        "Route segment size", 
        options=[50, 100, 200], 
        index=1, 
        format_func=lambda value: f"{value} m", 
    ) 
    confidence_threshold = st.slider( 
        "Minimum model confidence", 
        min_value=0.10, 
        max_value=0.90, 
        value=0.35, 
        step=0.05, 
        key="route_survey_confidence", 
    ) 
  
    if st.button( 
        "Analyze Sangamner–Loni road video", 
        type="primary", 
        disabled=video_file is None or gps_file is None, 
    ): 
        DATA_DIR.mkdir(parents=True, exist_ok=True) 
        video_suffix = Path(video_file.name).suffix.lower() 
        video_path = DATA_DIR / f"route_survey_{uuid4().hex}{video_suffix}" 
        try: 
            gps_track = load_gps_track(gps_file) 
            video_path.write_bytes(video_file.getvalue()) 
            if not validate_video_file(video_path): 
                raise ValueError("The uploaded corridor video could not be validated.") 
  
            frames, frame_times, duration = sample_frames_with_times( 
                video_path, 
                sample_interval_seconds=sample_interval, 
                max_frames=max_frames, 
            ) 
            if not frames: 
                raise ValueError("No readable frames were found in the uploaded video.") 
  
            detection_by_frame = [] 
            progress = st.progress(0, text="Analyzing sampled road frames…") 
            for index, frame in enumerate(frames): 
                detections = detector.detect_image(frame, confidence_threshold=confidence_threshold) 
                detection_by_frame.append(detections) 
                progress.progress( 
                    (index + 1) / len(frames), 
                    text=f"Analyzed frame {index + 1} of {len(frames)}", 
                ) 

            progress.empty() 
  
            survey = analyze_route_survey( 
                gps_track, 
                frame_times, 
                detection_by_frame, 
                segment_size_m=float(segment_size), 
            ) 
            survey.update({ 
                "route_name": ROUTE_NAME, 
                "video_filename": Path(video_file.name).name, 
                "gps_filename": Path(gps_file.name).name, 
                "model_path": model_status["model_path"], 
                "video_duration_seconds": duration, 
                "confidence_threshold": confidence_threshold, 
            }) 
            survey["gps_points"] = list(zip( 
                gps_track["latitude"].astype(float).tolist(), 
                gps_track["longitude"].astype(float).tolist(), 
            )) 
            st.session_state["route_survey_result"] = survey 
            st.session_state["route_survey_saved"] = False 
        except (ValueError, OSError) as error: 
            st.error(f"Could not analyze this route: {error}") 
        finally: 
            video_path.unlink(missing_ok=True) 
  
    survey = st.session_state.get("route_survey_result") 
    if not survey: 
        st.info("Upload matching video and GPS CSV to begin the corridor scan.") 
        return 
  
    st.divider() 
    st.subheader(survey["route_name"]) 
    m1, m2, m3, m4 = st.columns(4) 
    m1.metric("Recorded route", f"{survey['route_distance_km']:.2f} km") 
    m2.metric( 
        "GPS length in sampled segments", 
        f"{survey['route_coverage_percent']:.1f}%", 
        help="Share of GPS route length represented by segments containing analyzed frames; not continuous video coverage.", 
    ) 
    m3.metric( 
        "Hazard-flagged surveyed segments", 
        f"{survey['flagged_share_percent']:.1f}%", 
        help="Percentage of GPS segments containing analyzed frames where the trained model detected at least one hazard.", 
    ) 
    m4.metric("Segments flagged", f"{survey['flagged_segments']} / {survey['surveyed_segments']}") 
    st.caption( 
        f"Analyzed {survey['analyzed_frames']} sampled frames · " 
        f"{survey['surveyed_segments']} GPS segments contained one or more analyzed frames · " 
        f"model threshold {survey['confidence_threshold']:.2f}." 
    ) 
  
    map_column, segment_column = st.columns([1.2, 0.8]) 
    with map_column: 
        st.markdown("#### Survey route and flagged segments") 
        route_map = build_route_map(survey, survey["gps_points"]) 
        st_folium(route_map, height=480, use_container_width=True, returned_objects=[]) 
    with segment_column: 
        st.markdown("#### Segment findings") 
        segment_data = [] 
        for segment in survey["segments"]: 
            segment_data.append({ 
                "Segment": segment["segment_index"] + 1, 
                "Length (m)": round(segment["end_distance_m"] - segment["start_distance_m"]), 
                "Model flags": ", ".join(segment["hazard_categories"]) or "None in samples", 
                "Frames": segment["frames_analyzed"], 
                "Flagged": "Yes" if segment["is_flagged"] else "No", 
            }) 
        st.dataframe(pd.DataFrame(segment_data), use_container_width=True, hide_index=True) 
  
    if not st.session_state.get("route_survey_saved", False): 
        if st.button("Save route report and flagged segments"): 
            save_route_survey(survey, LATEST_ROUTE_SURVEY_FILE) 
            saved_count = 0 
            for segment in survey["segments"]: 
                if not segment["is_flagged"]: 
                    continue 
                category = ", ".join(segment["hazard_categories"]) 
                confidence = segment["max_confidence"] or 0.0 
                category_risks = [ 
                    assess_hazard(item, confidence) 
                    for item in segment["hazard_categories"] 
                ] 
                risk = max( 
                    category_risks, 
                    key=lambda result: { 
                        "HIGH": 3, 
                        "MEDIUM": 2, 
                        "LOW": 1, 
                        "UNKNOWN": 0, 
                    }.get(result["risk_level"], 0), 

                    default=assess_hazard("unknown", 0.0), 
                ) 
                save_detection_record({ 
                    "detection_id": f"ROUTE-{uuid4().hex[:12].upper()}", 
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), 
                    "input_filename": f"{survey['video_filename']} · segment {segment['segment_index'] + 1}", 
                    "hazard_category": category, 
                    "confidence": confidence, 
                    "risk_level": risk["risk_level"], 
                    "latitude": segment["latitude"], 
                    "longitude": segment["longitude"], 
                    "detection_mode": "YOLO-route-survey", 
                    "status": "route_segment_flagged", 
                    "location_note": f"{survey['route_name']}; {survey['segment_size_m']:.0f} m survey segment", 
                }) 
                saved_count += 1 
            st.session_state["route_survey_saved"] = True 
            st.success(f"Saved the route report and {saved_count} hazard-flagged segments.") 
            st.rerun() 
    else: 
        st.success(f"Route report saved to {LATEST_ROUTE_SURVEY_FILE.name}.") 
  
  
def render_route_checker(): 
    st.title("Plan a City-to-City Route") 
    st.markdown( 
        "Search for any two cities in India, select the matching places, and see saved hazard reports near the driving route."
    ) 
    st.caption( 
        "City search is limited to India. Road directions are provided by OpenStreetMap-based public services; " 
        "only saved, geotagged reports from this app are checked for nearby hazards." 
    ) 
    with st.form("city_route_search"): 
        start_query = st.text_input("Starting city", placeholder="For example: Sangamner") 
        destination_query = st.text_input("Destination city", placeholder="For example: Loni") 
        search_cities = st.form_submit_button("Search city options", type="primary") 
  
    if search_cities: 
        old_candidates = st.session_state.get("city_route_candidates") 
        if old_candidates: 
            st.session_state.pop( 
                f"city_route_start_{hash(old_candidates['start_query'].lower())}", 
                None, 
            ) 
            st.session_state.pop( 
                f"city_route_destination_{hash(old_candidates['destination_query'].lower())}", 
                None, 
            ) 
        st.session_state.pop("city_route", None) 
        st.session_state.pop("last_city_route_summary", None) 
        st.session_state["city_route_candidates"] = None 
        if not start_query.strip() or not destination_query.strip(): 
            st.error("Enter both a starting city and a destination.") 
        else: 
            try: 
                with st.spinner("Looking up matching Indian cities…"): 
                    start_options = search_indian_cities(start_query) 
                    destination_options = search_indian_cities(destination_query) 
                st.session_state["city_route_candidates"] = { 
                    "start": start_options, 
                    "destination": destination_options, 
                    "start_query": start_query.strip(), 
                    "destination_query": destination_query.strip(), 
                } 
            except (RouteServiceError, ValueError) as error: 
                st.error(f"Could not search those cities: {error}") 
  
    candidates = st.session_state.get("city_route_candidates") 
    if not candidates: 
        st.info("Enter a starting city and destination above to find matching locations.") 
        return 
    if not candidates["start"]: 
        st.warning(f"No Indian city matches “{candidates['start_query']}”. Try a nearby city or a more specific name.") 
        return 
    if not candidates["destination"]: 
        st.warning( 
            f"No Indian city matches “{candidates['destination_query']}”. " 
            "Try a nearby city or a more specific name." 
        ) 
        return 
  
    start_key = f"city_route_start_{hash(candidates['start_query'].lower())}" 
    destination_key = f"city_route_destination_{hash(candidates['destination_query'].lower())}" 
    with st.form("city_route_select"): 
        start_city = st.selectbox( 
            "Choose starting city", 
            options=candidates["start"], 
            format_func=lambda city: city["display_name"], 
            key=start_key, 
        ) 
        destination_city = st.selectbox( 
            "Choose destination city", 
            options=candidates["destination"], 

            format_func=lambda city: city["display_name"], 
            key=destination_key, 
        ) 
        plan_route = st.form_submit_button("Show road route and check reports", type="primary") 
  
    if plan_route: 
        if (start_city["latitude"], start_city["longitude"]) == ( 
            destination_city["latitude"], 
            destination_city["longitude"], 
        ): 
            st.error("Choose different starting and destination locations.") 
            st.session_state.pop("city_route", None) 
        else: 
            try: 
                with st.spinner("Finding a driving route and checking saved reports…"): 
                    route = get_driving_route( 
                        (start_city["latitude"], start_city["longitude"]), 
                        (destination_city["latitude"], destination_city["longitude"]), 
                    ) 
                    route.update({ 
                        "start_name": start_city["display_name"], 
                        "destination_name": destination_city["display_name"], 
                    }) 
                    hazards = find_route_hazards(route["points"], store.load_records()) 
                route["hazards"] = hazards 
                st.session_state["city_route"] = route 
                st.session_state["last_city_route_summary"] = { 
                    "start_name": route["start_name"], 
                    "destination_name": route["destination_name"], 
                    "distance_km": route["distance_m"] / 1000, 
                    "reported_hazards": len(hazards), 
                } 
            except (RouteServiceError, ValueError) as error: 
                st.error(f"Could not plan this route: {error}") 
                st.session_state.pop("city_route", None) 
                st.session_state.pop("last_city_route_summary", None) 
  
    route = st.session_state.get("city_route") 
    if not route: 
        return 
    if ( 
        route["start_name"] != start_city["display_name"] 
        or route["destination_name"] != destination_city["display_name"] 
    ): 
        st.info("Select the route endpoints and press “Show road route and check reports” to refresh the map.") 
        return 
  
    estimated_minutes = round(route["duration_seconds"] / 60) 
    estimated_duration = ( 
        f"{estimated_minutes // 60} h {estimated_minutes % 60:02d} min" 
        if estimated_minutes >= 60 
        else f"{estimated_minutes} min" 
    ) 
    st.markdown( 
        f""" 
        <div class="city-route-card"> 
            <div class="city-route-card-label">DRIVING ROUTE</div> 
            <div class="city-route-card-title"> 
                {escape(route['start_name'])} 
                <span style="color:#67e8f9;">→</span> 
                {escape(route['destination_name'])} 
            </div> 
            <div class="city-route-card-detail">Road distance · {route['distance_m'] / 1000:.1f} km · Estimated drive · 
{estimated_duration}</div> 
        </div> 
        """, 
        unsafe_allow_html=True, 
    ) 
  
    hazards = route["hazards"] 
    high_risk_count = sum(str(item.get("risk_level", "")).upper() == "HIGH" for item in hazards) 
    route_column, time_column, hazards_column, high_column = st.columns(4) 
    route_column.metric("Driving distance", f"{route['distance_m'] / 1000:.1f} km") 
    time_column.metric( 
        "Estimated driving time", 
        estimated_duration, 
        help="Road-routing estimate; does not include live traffic or stops.", 
    ) 
    hazards_column.metric("Saved reports nearby", len(hazards)) 
    high_column.metric("Marked high risk", high_risk_count) 
  
    if hazards: 
        st.warning( 
            f"Found {len(hazards)} saved geotagged report(s) within " 
            f"{ROUTE_REPORT_PROXIMITY_M:.0f} m of this route. " 
            "These are reports already in this app—not a fresh inspection." 
        ) 
    else: 
        st.info( 
            "No saved geotagged hazard reports were found within 100 m of this route. " 
            "The road has not been inspected by this check, so this does not mean it is damage-free." 
        ) 
  
    map_column, findings_column = st.columns([1.25, 0.75]) 

    with map_column: 
        st.markdown("#### Route and nearby reports") 
        route_map = build_city_route_map(route, hazards) 
        st_folium(route_map, height=520, use_container_width=True, returned_objects=[]) 
    with findings_column: 
        st.markdown("#### Nearby saved reports") 
        if hazards: 
            report_rows = [{ 
                "Hazard": item.get("hazard_category", "Unknown"), 
                "Risk": str(item.get("risk_level", "UNKNOWN")).upper(), 
                "Along route (km)": round(item["route_distance_m"] / 1000, 2), 
                "Offset (m)": round(item["distance_from_route_m"]), 
                "Reported": item.get("timestamp", "Unknown"), 
            } for item in hazards] 
            st.dataframe(pd.DataFrame(report_rows), use_container_width=True, hide_index=True) 
        else: 
            st.caption("No matching geotagged reports in app history.") 
        st.caption("A report’s risk rating describes the saved report; it is not a road-condition score.") 
  
  
def render_image_detection(): 
    st.title("Image-based Hazard Detection") 
    st.caption("Upload a real road image. Results come from the loaded model or local heuristic analysis.")

    uploaded_file = st.file_uploader("Upload a road image", type=["jpg", "jpeg", "png", "webp"]) 
  
    if uploaded_file is not None: 
        file_bytes = uploaded_file.read() 
        temp_path = Path("data") / uploaded_file.name 
        temp_path.parent.mkdir(parents=True, exist_ok=True) 
        temp_path.write_bytes(file_bytes) 
  
        if validate_image_file(temp_path): 
            st.image(temp_path, caption="Original uploaded image", use_container_width=True) 
            detector = load_detector() 
            image = load_image(temp_path) 
            detections = detector.detect_image(image) 
            annotated = draw_detections(image, detections) 
            output_path = Path("data") / f"annotated_{uploaded_file.name}" 
            save_image(annotated, output_path) 
            st.image(output_path, caption="Annotated output", use_container_width=True) 
  
            st.subheader("Detection summary") 
            for item in detections: 
                risk = assess_hazard(item["class_name"], item["confidence"], "medium") 
                st.write(f"- {item['class_name']} | confidence: {item['confidence']:.2f} | risk: {risk['risk_level']} | reason: {risk['reason']}")
  
            st.download_button("Download annotated image", data=output_path.read_bytes(), file_name=output_path.name, mime="image/png")
  
            record = { 
                "detection_id": f"IMG-{datetime.now().strftime('%Y%m%d%H%M%S')}", 
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), 

                "input_filename": uploaded_file.name, 
                "hazard_category": detections[0]["class_name"] if detections else "unknown", 
                "confidence": detections[0]["confidence"] if detections else 0.0, 
                "risk_level": detections[0]["risk_level"] if detections else "UNKNOWN", 
                "latitude": "", 
                "longitude": "", 
                "detection_mode": detector.get_model_status()["mode"], 
                "status": "saved", 
                "location_note": "manual location required", 
            } 
            save_detection_record(record) 
        else: 
            st.error("Unsupported file type. Please upload JPG, JPEG, PNG, or WEBP image.") 
  
  
def render_video_analysis(): 
    st.title("Video Analysis") 
    st.caption("Upload real road footage. Processing uses the loaded model or local heuristic analysis.")

    uploaded_video = st.file_uploader("Upload road video", type=["mp4", "avi", "mov"]) 
  
    if uploaded_video is not None: 
        temp_path = Path("data") / uploaded_video.name 
        temp_path.write_bytes(uploaded_video.read()) 
  
        if validate_video_file(temp_path): 
            frame_interval = st.slider("Frame sampling interval", 1, 30, 10, key="upload_video_interval") 
            max_frames = st.slider("Maximum sampled frames", 5, 50, 20, key="upload_video_samples") 
            detector = load_detector() 
            with st.spinner("Processing video frames..."): 
                frames, total_read = sample_frames(temp_path, frame_interval=frame_interval, max_frames=max_frames) 
                detections = detector.detect_video_frames(frames) 
                unique_summary = unique_hazard_summary(detections) 
                st.info(f"Processed {len(frames)} sampled frames out of {total_read} frames.") 
                st.write("Unique hazards detected:", unique_summary) 
  
                if frames: 
                    processed_frames = [] 
                    for frame in frames: 
                        frame_detections = detector.detect_image(frame) 
                        marked = draw_detections(frame, frame_detections) 
                        processed_frames.append(marked) 
                    output_path = Path("data") / f"processed_{uploaded_video.name.rsplit('.', 1)[0]}.mp4" 
                    build_processed_video(temp_path, output_path, processed_frames, fps=10.0) 
                    st.video(str(output_path)) 
                    st.download_button("Download processed video", data=output_path.read_bytes(), 
file_name=output_path.name, mime="video/mp4") 
  
                for category, count in unique_summary.items(): 
                    record = { 
                        "detection_id": f"VID-{datetime.now().strftime('%Y%m%d%H%M%S')}", 
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), 

                        "input_filename": uploaded_video.name, 
                        "hazard_category": category, 
                        "confidence": 0.75, 
                        "risk_level": assess_hazard(category, 0.75)["risk_level"], 
                        "latitude": "", 
                        "longitude": "", 
                        "detection_mode": detector.get_model_status()["mode"], 
                        "status": "saved", 
                        "location_note": "manual location required", 
                    } 
                    save_detection_record(record) 
        else: 
            st.error("Unsupported video format. Please upload MP4, AVI, or MOV.") 
  
  
def render_risk_map(): 
    st.title("Road Hazard Risk Map") 
    st.caption("Capture your browser/device location and associate it with a hazard report. Location permission is requested only when you press the button.")
    st.info( 
        "Location comes from your device/browser GPS or network location service—not from an AI model. " 
        "For a hazard report, use this only when you are at or near the reported location." 
    ) 
  
    location_result = browser_geolocation(key="roadguard_browser_location", default=None) 
    if isinstance(location_result, dict): 
        if location_result.get("error"): 
            st.session_state.pop("browser_location", None) 
            st.session_state["browser_location_error"] = str(location_result["error"]) 
        else: 
            coordinates = normalize_coordinates( 
                location_result.get("latitude"), 
                location_result.get("longitude"), 
            ) 
            if coordinates is not None: 
                st.session_state["browser_location"] = { 
                    "latitude": coordinates[0], 
                    "longitude": coordinates[1], 
                    "accuracy_meters": location_result.get("accuracy_meters"), 
                    "captured_at": location_result.get("captured_at"), 
                } 
                st.session_state.pop("browser_location_error", None) 
            elif "latitude" in location_result or "longitude" in location_result: 
                st.session_state.pop("browser_location", None) 
                st.session_state["browser_location_error"] = "The browser returned invalid coordinates. Please try again." 
  
    current_location = st.session_state.get("browser_location") 
    if st.session_state.get("browser_location_error"): 
        st.warning(st.session_state["browser_location_error"]) 
    if current_location: 
        accuracy = current_location.get("accuracy_meters") 
        accuracy_text = f" (accuracy ±{float(accuracy):.0f} m)" if accuracy is not None else "" 
        st.success( 
            f"Current device location captured: " 
            f"{current_location['latitude']:.6f}, {current_location['longitude']:.6f}{accuracy_text}" 
        ) 
    else: 
        st.warning("No current location is available yet. Use the location button above and allow browser permission.") 
  
    with st.container(border=True): 
        st.subheader("Report a hazard at your location") 
        hazard_category = st.selectbox( 
            "Hazard category", 
            ["pothole", "road crack", "road debris", "fallen object", "unknown"], 
        ) 
        confidence = st.slider( 
            "Report confidence", 
            0.0, 
            1.0, 
            0.7, 
            step=0.01, 
            help="A user-provided estimate for this map report; it is not an AI model confidence score.", 
        ) 
        risk = assess_hazard(hazard_category, confidence) 
        st.markdown(f"**Estimated risk: {risk['risk_level']}** — {risk['reason']}") 
        confirm_location = st.checkbox("I am at or near the hazard and want to save this device location with the report.")
  
        if st.button("Save hazard at my current location", disabled=current_location is None): 
            if not confirm_location: 
                st.error("Confirm that this current location belongs to the reported hazard before saving.") 
            elif current_location is not None: 
                location_accuracy = current_location.get("accuracy_meters") 
                location_note = "live browser/device location" 
                if location_accuracy is not None: 
                    location_note += f" (accuracy ±{float(location_accuracy):.0f} m)" 
                record = { 
                    "detection_id": f"MAP-{datetime.now().strftime('%Y%m%d%H%M%S')}", 
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), 
                    "input_filename": "user-location-report", 
                    "hazard_category": hazard_category, 
                    "confidence": confidence, 
                    "risk_level": risk["risk_level"], 
                    "latitude": current_location["latitude"], 

                    "longitude": current_location["longitude"], 
                    "location_accuracy_meters": location_accuracy, 
                    "detection_mode": "live-location", 
                    "status": "saved", 
                    "location_note": location_note, 
                } 
                save_detection_record(record) 
                st.success("Hazard report and device location saved to detection history.") 
                st.rerun() 
  
    stored_records = store.load_records() 
    map_records = [] 
    for saved_record in stored_records: 
        coordinates = normalize_coordinates( 
            saved_record.get("latitude"), 
            saved_record.get("longitude"), 
        ) 
        if coordinates is not None: 
            map_records.append({**saved_record, "latitude": coordinates[0], "longitude": coordinates[1]}) 
  
    if current_location: 
        map_records.append({ 
            "record_kind": "current_location", 
            "hazard_category": "Current device location", 
            "latitude": current_location["latitude"], 
            "longitude": current_location["longitude"], 
            "location_accuracy_meters": current_location.get("accuracy_meters"), 
            "location_note": "Current location preview; not saved as a hazard", 
        }) 
  
    if map_records: 
        center = ( 
            (current_location["latitude"], current_location["longitude"]) 
            if current_location 
            else (map_records[0]["latitude"], map_records[0]["longitude"]) 
        ) 
        map_obj = build_map(map_records, center=center, zoom_start=14) 
        st_folium(map_obj, height=560, use_container_width=True, returned_objects=[]) 
        st.caption("The blue pin is a temporary current-location preview. Other markers are saved hazard reports.")
    else: 
        st.info("No located reports to show yet. Capture and save a location at or near a real hazard.")
  
  
def render_history(): 
    st.title("Detection History") 
    hazard_filter = st.selectbox("Filter by hazard type", ["All", "pothole", "road crack", "road debris", "fallen object", 
"unknown"]) 
    risk_filter = st.selectbox("Filter by risk", ["All", "HIGH", "MEDIUM", "LOW", "UNKNOWN"]) 
  
    records = store.load_records( 
        hazard_type=None if hazard_filter == "All" else hazard_filter, 
        risk_level=None if risk_filter == "All" else risk_filter, 
    ) 
    df = pd.DataFrame(records) 
    if not df.empty: 
        st.dataframe(df, use_container_width=True) 
        if st.button("Export history as CSV"): 
            export_path = store.export_csv() 
            st.success(f"Exported to {export_path}") 
        if st.button("Clear history"): 
            if st.checkbox("Confirm clear history"): 
                store.clear_history() 
                st.success("History cleared.") 
                st.rerun() 
    else: 
        st.info("No detections are available yet.") 
  
  
def render_analytics(): 
    st.title("Analytics and Reports") 
    records = store.load_records() 
    summary = summarize_records(records) 
  
    st.subheader("Summary statistics") 
    col1, col2, col3, col4 = st.columns(4) 
    col1.metric("Total", summary["summary"].get("total", 0)) 
    col2.metric("High", summary["summary"].get("high", 0)) 
    col3.metric("Medium", summary["summary"].get("medium", 0)) 
    col4.metric("Low", summary["summary"].get("low", 0)) 
  
    if records: 
        st.subheader("Hazard category summary") 
        hazard_df = pd.DataFrame(list(summary["hazard_distribution"].items()), columns=["Category", "Count"]) 
        fig = px.bar(hazard_df, x="Category", y="Count", color="Category") 
        st.plotly_chart(fig, use_container_width=True) 
  
        st.subheader("Risk-level distribution") 
        risk_df = pd.DataFrame(list(summary["risk_distribution"].items()), columns=["Risk", "Count"]) 

        fig2 = px.pie(risk_df, names="Risk", values="Count", color="Risk", color_discrete_map={"HIGH": "#ef4444", 
"MEDIUM": "#f59e0b", "LOW": "#22c55e", "UNKNOWN": "#6b7280"}) 
        st.plotly_chart(fig2, use_container_width=True) 
  
        if summary["time_series"]: 
            st.subheader("Detections over time") 
            time_df = pd.DataFrame(list(summary["time_series"].items()), columns=["Date", "Count"]) 
            st.line_chart(time_df.set_index("Date")) 
  
        st.subheader("Recent detections table") 
        recent_df = pd.DataFrame(summary["recent_detections"]) 
        report_columns = [ 
            column for column in 
            ["timestamp", "reported_by", "hazard_category", "risk_level", "confidence"] 
            if column in recent_df.columns 
        ] 
        st.dataframe(recent_df[report_columns], use_container_width=True) 
  
    st.subheader("Export report") 
    report_title = st.text_input("Report title", value="RoadGuard AI Analysis Report") 
    if st.button("Generate PDF report"): 
        pdf_path = Path("data") / "report.pdf" 
        generate_pdf_report(pdf_path, report_title, summary["summary"], records, None) 
        st.success(f"Report saved to {pdf_path}") 
        st.download_button("Download PDF report", data=pdf_path.read_bytes(), file_name="report.pdf", mime="application/pdf")
  
  
def render_reports(): 
    st.title("Reports") 
    records = store.load_records() 
    st.write("Export actual recorded detections as CSV or generate a PDF summary.") 
    if st.button("Export all history to CSV"): 
        export_path = store.export_csv(Path("data") / "history_export.csv") 
        st.success(f"CSV exported to {export_path}") 
    if st.button("Generate summary PDF"): 
        summary = summarize_records(records) 
        pdf_path = Path("data") / "summary_report.pdf" 
        generate_pdf_report(pdf_path, "RoadGuard AI Summary Report", summary["summary"], records) 
        st.success(f"Summary PDF generated at {pdf_path}") 
        st.download_button("Download summary PDF", data=pdf_path.read_bytes(), file_name="summary_report.pdf", 
mime="application/pdf") 
  
  
def render_about(): 
    st.title("About and Help") 
    st.markdown( 
        """ 
        ## Project overview 
        RoadGuard AI is a local, CPU-friendly road hazard detection system designed for student demonstration and 
educational use. 
  
        ## Problem statement 
        Roads often contain potholes, cracks, debris, and other hazards that are hard to detect visually in real time. 
  
        ## Objectives 
        - Detect road hazards from images and videos 
        - Estimate risk using transparent rules 
        - Visualize hazard locations on an interactive map 
        - Store and analyze historical detections 
        - Screen a GPS-aligned route video for model-flagged 100 m segments 
        - Plan city-to-city drives in India and find existing nearby hazard reports 
  
        ## Technologies used 
        Python, OpenCV, Streamlit, Ultralytics YOLO, Folium, Plotly, Pillow, Pandas, ReportLab 
  
        ## System limitations 
        - The sidebar name is a contributor label only, not an account or access control. 
        - Generic pretrained models may not detect all road hazards reliably. 
        - Heuristic detection is a demonstration fallback when a trained model is absent. 
        - Device location is captured by the browser's GPS/network location service after permission; it is not inferred 
by the hazard AI model. 
        - A report should only be saved at the current location when you are at or near the reported hazard. 
        - GPS metadata is never invented for uploaded images or videos. 
        - A corridor percentage is only a sampled model screening statistic, not road-area damage percentage; no local 
corridor data/model is bundled. 
        - City route checks use external OpenStreetMap-based lookup and routing services plus saved app reports; no saved 
report means unknown road condition, not a clear road. 
        - Public route and geocoding services may be rate-limited and are not for production navigation. 
        - The app does not scrape social media. Use authorized datasets and consented field recordings. 
  
        ## How to run 
        python -m streamlit run app.py 
  
        ## Train a custom model 
        Prepare a licensed YOLO-format road-damage dataset and run `python train_model.py --data path\\to\\dataset.yaml --model path\\to\\local_weights.pt --device cpu`. The best weights are written to models/best.pt. No weights are downloaded automatically.
        """ 
    ) 
  
  
def main(): 
    nav = layout_sidebar() 

    pages = { 
        "Dashboard": render_dashboard, 
        "Route Survey": render_route_survey, 
        "Route Checker": render_route_checker, 
        "Image Detection": render_image_detection, 
        "Video Analysis": render_video_analysis, 
        "Risk Map": render_risk_map, 
        "History": render_history, 
        "Analytics": render_analytics, 
        "Reports": render_reports, 
        "About & Help": render_about, 
    } 
    pages.get(nav, render_dashboard)() 
  
  
if __name__ == "__main__": 
    main()
