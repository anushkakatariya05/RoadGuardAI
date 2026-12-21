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

st.set_page_config(page_title="RoadGuard AI | India-wide Road Safety", page_icon="             ", layout="wide")

ROUTE_NAME = "India-wide road network"

GEOLOCATION_COMPONENT_DIR = Path(__file__).parent.resolve() / "components" / "geolocation"
browser_geolocation = declare_component(
    "roadguard_browser_geolocation",
    path=GEOLOCATION_COMPONENT_DIR,
)

st.markdown(
    """
    <style>
    :root {
        --asphalt: #30363B;
        --page: #F5F6F4;
        --yellow: #F5C542;
        --red: #D94B45;
        --amber: #E9A23B;
        --green: #39966B;
        --muted: #687078;
        --border: #E1E5E2;
    }

    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background: var(--page);
        color: var(--asphalt);
    }

    [data-testid="stHeader"] {
        background: var(--page);
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1450px;
    }

    h1, h2, h3, h4 {
        color: var(--asphalt) !important;
        font-weight: 700;
    }

    p, label, .stMarkdown, [data-testid="stCaptionContainer"] {
        color: var(--asphalt);
    }

    [data-testid="stSidebar"] > div:first-child {
        background: var(--asphalt);
    }

    [data-testid="stSidebar"] {
        color: #FFFFFF;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] span {
        color: #FFFFFF;
    }

    [data-testid="stSidebar"] input {
        color: var(--asphalt) !important;
        background: #FFFFFF !important;
    }

    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 18px;
        box-shadow: 0 2px 8px rgba(48, 54, 59, 0.05);
    }

    [data-testid="stMetricLabel"] {
        color: var(--muted) !important;
    }

    [data-testid="stMetricValue"] {
        color: var(--asphalt) !important;
        font-weight: 700;
    }

    .stButton > button,
    .stDownloadButton > button {
        background: var(--yellow);
        color: var(--asphalt);
        border: 1px solid #E0B32F;
        border-radius: 8px;
        font-weight: 700;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background: #E8B72F;
        color: var(--asphalt);
        border-color: var(--asphalt);
    }

    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        background: #FFFFFF;
        border-radius: 10px;
    }

    [data-testid="stPlotlyChart"] {
        background: #FFFFFF;
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 8px;
    }

    [data-testid="stExpander"] {
        background: #FFFFFF;
        border: 1px solid var(--border);
        border-radius: 10px;
    }

    [data-baseweb="tab-list"] {
        gap: 8px;
    }

    [data-baseweb="tab"][aria-selected="true"] {
        background: var(--yellow);
        color: var(--asphalt);
        border-radius: 7px;
    }

    .route-hero,
    .city-route-card {
        background: #FFFFFF;
        color: var(--asphalt);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 20px;
    }

    [data-testid="stAlert"] {
        border-radius: 10px;
    }

    [data-testid="stSidebar"] [data-testid="stAlert"] {
        background: #3B444A !important;
        border: 1px solid #69737A !important;
        color: #FFFFFF !important;
    }

    [data-testid="stSidebar"] [data-testid="stAlert"] * {
        color: #FFFFFF !important;
    }

    hr {
        border-color: var(--border);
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
        st.title("RoadGuard AI")
        st.caption("AI-powered road safety platform")

        st.session_state.setdefault("reporter_name", "Guest")
        st.text_input(
            "Your name",
            key="reporter_name",
            max_chars=60,
            help="Your name labels reports. It is not a login.",
        )

        nav = st.radio(
            "MENU",
            [
                "Home",
                "Inspect Road",
                "Report a Road Issue",
                "Road Map & Routes",
                "Records & Reports",
                "About & Help",
            ],
            index=0,
        )

        st.divider()
        return nav

def render_dashboard():
    records = store.load_records()
    summary = summarize_records(records)
    metrics = summary.get("summary", {})
    model_status = load_detector().get_model_status()

    high = metrics.get("high", 0)
    medium = metrics.get("medium", 0)
    low = metrics.get("low", 0)

    located_reports = sum(
        1 for record in records
        if normalize_coordinates(
            record.get("latitude"),
            record.get("longitude")
        ) is not None
    )

    st.title("India Road Safety Dashboard")
    st.caption(
        "AI-powered road damage detection, location-based reporting "
        "and road condition monitoring across India."
    )

    if model_status["status"] == "loaded":
        st.success(
            f"AI detection model ready · "
            f"{len(model_status.get('classes', []))} hazard classes available"
        )
    else:
        st.warning("Trained road detection model is not installed.")

    st.divider()

    st.subheader("RoadGuard activity")
    st.caption(
        "Statistics below are calculated from actual reports saved in this application."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Recorded detections", metrics.get("total", 0))
    c2.metric("High risk", high)
    c3.metric("Medium risk", medium)
    c4.metric("GPS-located reports", located_reports)

    st.divider()

    chart_col, risk_col = st.columns([1.2, 0.8])

    with chart_col:
        st.markdown("#### Road damage by category")

        hazard_names = {
            "d00-longitudinalcrack": "Longitudinal crack",
            "d10-transversecrack": "Transverse crack",
            "d20-alligatorcrack": "Alligator cracking",
            "d40-pothole": "Pothole",
            "unknown": "Unknown",
        }

        def readable_hazard(value):
            key = str(value).strip().lower().replace("_", "-")
            return hazard_names.get(key, str(value).replace("-", " ").title())

        hazard_dist = pd.DataFrame(
            [
                (readable_hazard(name), count)
                for name, count in summary.get("hazard_distribution", {}).items()
            ],
            columns=["Hazard", "Count"],
        )

        if not hazard_dist.empty:
            fig = px.bar(
                hazard_dist,
                x="Hazard",
                y="Count",
                color="Hazard",
                color_discrete_sequence=[
                    "#D94B45",
                    "#E9A23B",
                    "#F5C542",
                    "#39966B",
                    "#647D91",
                ],
                template="plotly_white",
            )
            fig.update_layout(
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                font_color="#30363B",
                margin=dict(l=12, r=12, t=12, b=12),
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info(
                "No road damage detections recorded yet. "
                "Start with Image Detection or Video Analysis."
            )

    with risk_col:
        st.markdown("#### Risk distribution")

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
                    "HIGH": "#D94B45",
                    "MEDIUM": "#E9A23B",
                    "LOW": "#39966B",
                    "UNKNOWN": "#687078",
                },
                template="plotly_white",
            )
            fig.update_layout(
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                font_color="#30363B",
                margin=dict(l=8, r=8, t=12, b=12),
                legend=dict(orientation="h", y=-0.08),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Risk distribution will appear after reports are recorded.")

    st.divider()
    st.subheader("Recent road reports")

    if records:
        recent_df = pd.DataFrame(summary["recent_detections"])

        visible_columns = [
            column for column in [
                "timestamp",
                "reported_by",
                "input_filename",
                "hazard_category",
                "risk_level",
                "confidence",
                "latitude",
                "longitude",
            ]
            if column in recent_df.columns
        ]

        display_df = recent_df[visible_columns].copy()

        display_df = display_df.rename(columns={
            "timestamp": "Date & Time",
            "reported_by": "Reported By",
            "input_filename": "Evidence File",
            "hazard_category": "Road Damage",
            "risk_level": "Risk Level",
            "confidence": "Detection Confidence",
            "latitude": "Latitude",
            "longitude": "Longitude",
        })

        if "Road Damage" in display_df.columns:
            display_df["Road Damage"] = display_df["Road Damage"].apply(readable_hazard)

        if "Risk Level" in display_df.columns:
            display_df["Risk Level"] = display_df["Risk Level"].apply(
                lambda value: str(value).title()
            )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info(
            "No reports recorded yet. Start a road inspection "
            "or analyze an image or video."
        )



def render_route_survey():
    st.title("India-wide Road Survey")
    st.markdown(
        "Measure road-condition **screening results** for any road in India using a trained road-damage model, "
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
            "No trained road-damage model is available, so a reliable road-condition "
            "survey cannot be calculated yet."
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
        "labeled road images from the roads being surveyed. Social-media scraping is not used."
    )
    st.info("Check that your uploaded GPS track matches the road video. The app analyzes the supplied GPS route; it does not independently verify road ownership or boundaries.")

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
        "Upload road survey video",
        type=["mp4", "avi", "mov"],
        key="route_survey_video",
    )
    gps_file = st.file_uploader(
        "Upload time-aligned GPS CSV",
        type=["csv"],
        key="route_survey_gps",
    )
    route_name = st.text_input("Road / route name", placeholder="For example: Pune–Nashik Highway")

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
        "Analyze road video",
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
                "route_name": route_name.strip() or "Unnamed road route",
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
        st.info("Enter a road name and upload its matching video and GPS CSV to begin the survey.")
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
        start_query = st.text_input("Starting city", placeholder="For example: Pune")
        destination_query = st.text_input("Destination city", placeholder="For example: Nashik")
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
    st.title("Inspect Road")
    st.caption("Upload a road image or take a photo to detect cracks and potholes.")

    uploaded_file = st.file_uploader(
        "Upload a road image",
        type=["jpg", "jpeg", "png", "webp"],
        key="road_issue_image",
    )
    camera_photo = st.camera_input("Take a road photo", key="road_issue_camera")

    selected_image = uploaded_file if uploaded_file is not None else camera_photo

    if selected_image is None:
        st.info("Upload a road image or take a photo to get started.")
        return

    file_bytes = selected_image.getvalue()
    safe_name = Path(selected_image.name).name
    temp_path = Path("data") / safe_name
    temp_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path.write_bytes(file_bytes)

    if not validate_image_file(temp_path):
        st.error("Unsupported image. Please upload JPG, JPEG, PNG, or WEBP.")
        return

    st.image(file_bytes, caption="Image ready for inspection", use_container_width=True)

    if st.button("Detect Road Damage", type="primary", use_container_width=True):
        with st.spinner("Analyzing image for road damage..."):
            detector = load_detector()
            image = load_image(temp_path)
            detections = detector.detect_image(image)
            annotated = draw_detections(image, detections)

            output_path = Path("data") / f"annotated_{safe_name}"
            save_image(annotated, output_path)

            st.session_state["road_issue_result"] = {
                "filename": safe_name,
                "output_path": str(output_path),
                "detections": detections,
                "mode": detector.get_model_status()["mode"],
            }

            record = {
                "detection_id": f"IMG-{datetime.now().strftime('%Y%m%d%H%M%S')}",
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "input_filename": safe_name,
                "hazard_category": detections[0]["class_name"] if detections else "unknown",
                "confidence": detections[0]["confidence"] if detections else 0.0,
                "risk_level": detections[0].get("risk_level", "UNKNOWN") if detections else "UNKNOWN",
                "latitude": "",
                "longitude": "",
                "detection_mode": detector.get_model_status()["mode"],
                "status": "saved",
                "location_note": "manual location required",
            }
            save_detection_record(record)

    result = st.session_state.get("road_issue_result")

    if result and result["filename"] == safe_name:
        st.subheader("Detection Results")

        output_path = Path(result["output_path"])
        if output_path.exists():
            st.image(output_path, caption="Road damage detection result", use_container_width=True)

        detections = result["detections"]

        if detections:
            st.success(f"Detection complete: {len(detections)} hazard(s) detected.")

            for item in detections:
                risk = assess_hazard(item["class_name"], item["confidence"], "medium")
                st.write(
                    f"- **{item['class_name']}** | "
                    f"Confidence: {item['confidence']:.2f} | "
                    f"Risk: {risk['risk_level']}"
                )
        else:
            st.info("No road damage was detected in this image.")

        if output_path.exists():
            st.download_button(
                "Download annotated image",
                data=output_path.read_bytes(),
                file_name=output_path.name,
                mime="image/png",
            )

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


def render_hazard_report():
    st.title("Report a Road Issue")
    st.caption("Capture your browser/device location and associate it with a hazard report. Location permission is requested only when you press the button.")
    st.info(
        "Location comes from your device/browser GPS or network location service—not from an AI model. "
        "For a hazard report, use this only when you are at or near the reported location."
    )

    location_result = browser_geolocation(key="roadguard_browser_location", default=None, height=110)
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

def render_risk_map():
    st.title("Road Hazard Map")
    st.caption("Explore saved road hazard reports across India.")

    stored_records = store.load_records()
    map_records = []

    for saved_record in stored_records:
        coordinates = normalize_coordinates(
            saved_record.get("latitude"),
            saved_record.get("longitude"),
        )
        if coordinates is not None:
            map_records.append({
                **saved_record,
                "latitude": coordinates[0],
                "longitude": coordinates[1],
            })

    if map_records:
        center = (
            map_records[0]["latitude"],
            map_records[0]["longitude"],
        )
        map_obj = build_map(map_records, center=center, zoom_start=6)
        st_folium(map_obj, height=560, use_container_width=True, returned_objects=[])
        st.caption("Map markers represent saved hazard reports with valid coordinates.")
    else:
        st.info("No located hazard reports are available yet. Submit a report with a verified location to see it here.")



def render_history():
    st.title("Detection History")
    st.caption("Review previously detected road hazards and saved reports.")

    all_records = store.load_records()

    if not all_records:
        st.info("No detection records available yet.")
        return

    categories = sorted({
        str(record.get("hazard_category", "unknown")).strip()
        for record in all_records
    })

    hazard_options = ["All"] + categories
    hazard_filter = st.selectbox("Filter by hazard type", hazard_options)
    risk_filter = st.selectbox(
        "Filter by risk level",
        ["All", "HIGH", "MEDIUM", "LOW", "UNKNOWN"],
    )

    records = [
        record for record in all_records
        if (hazard_filter == "All" or
            str(record.get("hazard_category", "")).lower() == hazard_filter.lower())
        and (risk_filter == "All" or
             str(record.get("risk_level", "UNKNOWN")).upper() == risk_filter)
    ]

    def readable_hazard(value):
        name = str(value or "unknown").strip().lower()
        labels = {
            "d00-longitudinalcrack": "Longitudinal Crack",
            "d10-transversecrack": "Transverse Crack",
            "d20-alligatorcrack": "Alligator Crack",
            "d40-pothole": "Pothole",
            "unknown": "No Hazard Classified",
        }
        return labels.get(name, name.replace("-", " ").replace("_", " ").title())

    display_rows = []
    for record in records:
        confidence = pd.to_numeric(record.get("confidence"), errors="coerce")
        display_rows.append({
            "Date & Time": record.get("timestamp", "Unknown"),
            "Reported by": record.get("reported_by") or "Guest",
            "Image / File": record.get("input_filename", "Unknown"),
            "Detected Hazard": readable_hazard(record.get("hazard_category")),
            "Risk Level": str(record.get("risk_level", "UNKNOWN")).upper(),
            "Confidence": f"{confidence * 100:.1f}%" if pd.notna(confidence) else "N/A",
        })

    if display_rows:
        st.caption(f"Showing {len(display_rows)} of {len(all_records)} saved records.")
        st.dataframe(
            pd.DataFrame(display_rows),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No records match the selected filters.")

    if st.button("Export history as CSV"):
        export_path = store.export_csv()
        st.success(f"History exported to {export_path}")

    if st.button("Clear history"):
        if st.checkbox("I understand that this permanently clears all detection history"):
            store.clear_history()
            st.success("History cleared.")
            st.rerun()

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
    st.title("About RoadGuard AI")
    st.caption("Smarter road inspection. Better hazard awareness. Safer journeys.")

    st.markdown("""
    ## About the application

    **RoadGuard AI** is an AI-powered road safety application designed to
    identify, assess, record and visualize potential road hazards across India.

    It helps users inspect road images and videos, report hazards with location
    information, examine route conditions and maintain a record of detected
    road issues.

    ## What you can do

    ### 1. Inspect a road
    Upload a road image or video to identify potential potholes and road cracks
    using the available detection model.

    ### 2. Report a road issue
    Submit a hazard report with your current device location when you are
    physically at or near the reported hazard.

    ### 3. Explore road maps and routes
    View saved hazard locations, inspect GPS-aligned road video surveys and
    check city-to-city routes for available hazard reports.

    ### 4. Manage records and reports
    Review saved detections, examine statistics and download available reports.

    ## How to use RoadGuard AI

    1. Select a feature from the left navigation menu.
    2. Upload an image or video, or choose a location-based feature.
    3. Follow the instructions displayed on the page.
    4. Review the detection or report results.
    5. Save or download results where the option is available.

    """)

    with st.expander("Understanding AI detection and risk levels"):
        st.markdown("""
        - AI detection identifies possible road damage in the supplied media.
        - Confidence indicates the model's confidence in a detection.
        - Risk levels are indicative estimates based on the application's
          assessment rules.
        - Results are not certified engineering inspections or official
          road-condition assessments.
        - Detection quality depends on image quality, lighting, camera angle
          and the model used.
        """)

    with st.expander("Location, maps and route surveys"):
        st.markdown("""
        - Device location is requested through your browser only when using
          the location feature.
        - Confirm that you are at or near a hazard before saving your current
          location with a report.
        - Uploaded images and videos are not automatically assigned GPS
          coordinates.
        - Route surveys use GPS data matched with sampled video frames.
        - A route segment without a detected hazard is not guaranteed to be
          damage-free.
        - City route information uses external OpenStreetMap-based services
          and reports already saved in this application.
        """)

    with st.expander("Data and privacy information"):
        st.markdown("""
        - The current application stores detection history and reports locally
          in its project data files.
        - The sidebar name is a display label, not a user account or login.
        - Location access requires browser permission.
        - City route lookup and routing may use external services.
        - Do not upload private, confidential or sensitive information.
        """)

    with st.expander("Important limitations"):
        st.markdown("""
        - AI results can contain missed detections or incorrect predictions.
        - Risk levels are indicative and should not replace professional
          road inspections.
        - External map and routing services may be unavailable or rate-limited.
        - Missing hazard reports mean that road conditions are unknown,
          not necessarily safe.
        - Contractor assignment, automatic contractor notifications and
          repair verification are not currently available.
        - This application is not an emergency response service.
        """)

    st.divider()
    st.caption(
        "RoadGuard AI | AI-assisted road hazard detection and reporting"
    )

def main():
    nav = layout_sidebar()

    if nav == "Home":
        render_dashboard()

    elif nav == "Inspect Road":
        mode = st.radio(
            "Choose inspection type",
            ["Image Detection", "Video Analysis"],
            horizontal=True,
            key="inspection_mode",
        )
        if mode == "Image Detection":
            render_image_detection()
        else:
            render_video_analysis()

    elif nav == "Report a Road Issue":
        render_hazard_report()

    elif nav == "Road Map & Routes":
        section = st.radio(
            "Choose a map or route tool",
            ["Road Risk Map", "Route Survey", "Route Checker"],
            horizontal=True,
            key="road_map_section",
        )
        if section == "Road Risk Map":
            render_risk_map()
        elif section == "Route Survey":
            render_route_survey()
        else:
            render_route_checker()

    elif nav == "Records & Reports":
        section = st.radio(
            "Choose records section",
            ["Detection History", "Analytics", "Reports & Downloads"],
            horizontal=True,
            key="records_section",
        )
        if section == "Detection History":
            render_history()
        elif section == "Analytics":
            render_analytics()
        else:
            render_reports()

    elif nav == "About & Help":
        render_about()




if __name__ == "__main__":
    main()
