from __future__ import annotations

from html import escape
from typing import Any

import folium
from folium.plugins import MarkerCluster

RISK_MARKER_COLORS = {
    "HIGH": "red",
    "MEDIUM": "orange",
    "LOW": "green",
    "UNKNOWN": "gray",
}


def build_map(records: list[dict[str, Any]] | None = None, center: tuple[float, float] = (19.0760, 72.8777), zoom_start:
int = 13) -> folium.Map:
    map_obj = folium.Map(location=[center[0], center[1]], zoom_start=zoom_start)
    hazard_records = [] if records is None else records
    cluster_icon_function = """
    function(cluster) {
        var markers = cluster.getAllChildMarkers();
        var high = false, medium = false, low = false;
        markers.forEach(function(marker) {
            var risk = (marker.options.riskLevel || "UNKNOWN").toUpperCase();
            if (risk === "HIGH") high = true;
            else if (risk === "MEDIUM") medium = true;
            else if (risk === "LOW") low = true;
        });
        var color = high ? "#dc2626" : medium ? "#f59e0b" : low ? "#16a34a" : "#6b7280";
        return L.divIcon({
            html: '<div style="background:' + color + ';width:40px;height:40px;border-radius:50%;display:flex;align-items:center;justify-content:center;color:white;font-weight:bold;border:3px solid white;">' + cluster.getChildCount() + '</div>',
            className: "risk-cluster-icon",
            iconSize: new L.Point(46, 46)
        });
    }
    """
    hazard_cluster = MarkerCluster(
        name="Saved hazard reports",
        icon_create_function=cluster_icon_function
    ).add_to(map_obj)

    for record in hazard_records:
        lat = record.get("latitude")
        lon = record.get("longitude")
        if lat is None or lon is None:
            continue
        if record.get("record_kind") == "current_location":
            accuracy = record.get("location_accuracy_meters")
            accuracy_text = (
                f"Accuracy: about ±{float(accuracy):.0f} m<br>"
                if accuracy not in (None, "")
                else ""
            )
            popup_html = (
                "<b>Current device location</b><br>"
                f"{accuracy_text}"
                "Not saved as a hazard marker."
            )
            folium.Marker(
                [float(lat), float(lon)],
                popup=folium.Popup(popup_html, max_width=300),
                icon=folium.Icon(color="blue", icon="info-sign"),
            ).add_to(map_obj)
            continue

        risk_level = str(record.get("risk_level") or "UNKNOWN").upper()
        color = RISK_MARKER_COLORS.get(risk_level, "gray")
        accuracy = record.get("location_accuracy_meters")
        accuracy_row = (
            f"<b>Location accuracy:</b> ±{float(accuracy):.0f} m<br>"

            if accuracy not in (None, "")
            else ""
        )
        popup_html = (
            f"<b>Hazard:</b> {record.get('hazard_category', 'unknown')}<br>"
            f"<b>Risk:</b> {risk_level}<br>"
            f"<b>Reported by:</b> {escape(str(record.get('reported_by') or 'Unknown user'))}<br>"
            f"<b>Confidence:</b> {record.get('confidence', 'n/a')}<br>"
            f"{accuracy_row}"
            f"<b>Time:</b> {record.get('timestamp', 'n/a')}<br>"
            f"<b>Note:</b> {record.get('location_note', 'unknown')}"
        )
        folium.Marker(
            [float(lat), float(lon)],
            popup=folium.Popup(popup_html, max_width=300),
            icon=folium.Icon(color=color, icon="info-sign"),
            riskLevel=risk_level,
            options={"riskLevel": risk_level},
        ).add_to(hazard_cluster)

    return map_obj


def build_route_map(survey: dict[str, Any], gps_points: list[tuple[float, float]]) -> folium.Map:
    if not gps_points:
        raise ValueError("A route map needs at least one valid GPS point.")
    map_obj = build_map([], center=gps_points[0], zoom_start=13)
    folium.PolyLine(gps_points, color="#38bdf8", weight=5, opacity=0.8, tooltip="Recorded survey route").add_to(map_obj)

    for segment in survey["segments"]:
        color = "#ef4444" if segment["is_flagged"] else "#94a3b8"
        categories = ", ".join(segment["hazard_categories"]) or "No hazard detected in sampled frame(s)"
        popup = (
            f"<b>Route segment:</b> {segment['segment_index'] + 1}<br>"
            f"<b>Model findings:</b> {categories}<br>"
            f"<b>Frames sampled:</b> {segment['frames_analyzed']}<br>"
            f"<b>Length:</b> {segment['end_distance_m'] - segment['start_distance_m']:.0f} m"
        )
        folium.CircleMarker(
            (segment["latitude"], segment["longitude"]),
            radius=7,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.85,
            popup=folium.Popup(popup, max_width=300),
        ).add_to(map_obj)

    return map_obj


def build_route_check_map(
    gps_points: list[tuple[float, float]],
    selected_points: list[tuple[float, float]],
    summary: dict[str, Any],
) -> folium.Map:
    if len(gps_points) < 2 or len(selected_points) < 2:
        raise ValueError("Route check map needs a GPS route and a selected route section.")

    map_obj = build_map([], center=selected_points[0], zoom_start=13)
    display_points = gps_points[::max(1, (len(gps_points) + 1499) // 1500)]
    if display_points[-1] != gps_points[-1]:
        display_points.append(gps_points[-1])

    folium.PolyLine(
        display_points,
        color="#64748b",
        weight=4,
        opacity=0.65,
        tooltip="Full uploaded GPS survey",
    ).add_to(map_obj)
    folium.PolyLine(
        selected_points,
        color="#38bdf8",
        weight=7,
        opacity=0.95,
        tooltip="Selected start-to-destination section",
    ).add_to(map_obj)

    for segment in summary["selected_segments"]:
        if not segment["is_sampled"] or segment["latitude"] is None or segment["longitude"] is None:
            continue
        color = "#ef4444" if segment["is_flagged"] else "#22c55e"
        result = (
            ", ".join(segment["hazard_categories"])
            if segment["is_flagged"]
            else "No hazard detected in sampled frame(s)"
        )
        popup = (
            f"<b>GPS segment:</b> {segment['segment_index'] + 1}<br>"
            f"<b>Model result:</b> {result}<br>"
            f"<b>Frames sampled:</b> {segment['frames_analyzed']}"
        )
        folium.CircleMarker(
            (segment["latitude"], segment["longitude"]),
            radius=8,

            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.9,
            popup=folium.Popup(popup, max_width=300),
        ).add_to(map_obj)

    for point, label, color in (
        (selected_points[0], "Start", "green"),
        (selected_points[-1], "Destination", "purple"),
    ):
        folium.Marker(
            point,
            tooltip=label,
            popup=label,
            icon=folium.Icon(color=color, icon="flag"),
        ).add_to(map_obj)

    map_obj.fit_bounds(selected_points)
    return map_obj


def build_city_route_map(
    route: dict[str, Any],
    hazard_records: list[dict[str, Any]],
) -> folium.Map:
    points = route.get("points", [])
    if len(points) < 2:
        raise ValueError("A city route map needs at least two road points.")

    midpoint = points[len(points) // 2]
    map_obj = build_map([], center=midpoint, zoom_start=8)
    display_points = points[::max(1, (len(points) + 1999) // 2000)]
    if display_points[-1] != points[-1]:
        display_points.append(points[-1])

    start_name = escape(str(route.get("start_name", "Start")))
    destination_name = escape(str(route.get("destination_name", "Destination")))
    folium.PolyLine(
        display_points,
        color="#0ea5e9",
        weight=6,
        opacity=0.9,
        tooltip=f"{start_name} to {destination_name}",
    ).add_to(map_obj)

    for point, label, color in (
        (points[0], start_name, "green"),
        (points[-1], destination_name, "purple"),
    ):
        folium.Marker(
            point,
            tooltip=label,
            popup=label,
            icon=folium.Icon(color=color, icon="flag"),
        ).add_to(map_obj)

    for record in hazard_records:
        risk = escape(str(record.get("risk_level") or "UNKNOWN").upper())
        category = escape(str(record.get("hazard_category") or "Unknown hazard"))
        timestamp = escape(str(record.get("timestamp") or "Unknown time"))
        reported_by = escape(str(record.get("reported_by") or "Unknown user"))
        distance = float(record["distance_from_route_m"])
        along_route = float(record["route_distance_m"]) / 1000
        popup = (
            f"<b>Saved report:</b> {category}<br>"
            f"<b>Risk:</b> {risk}<br>"
            f"<b>Reported by:</b> {reported_by}<br>"
            f"<b>Along route:</b> {along_route:.2f} km<br>"
            f"<b>Distance from road:</b> {distance:.0f} m<br>"
            f"<b>Reported:</b> {timestamp}<br>"
            "<i>Existing app report; not a new inspection.</i>"
        )
        risk_color = RISK_MARKER_COLORS.get(risk, "gray")
        folium.CircleMarker(
            (float(record["latitude"]), float(record["longitude"])),
            radius=8,
            color=risk_color,
            fill=True,
            fill_color=risk_color,
            fill_opacity=0.9,
            popup=folium.Popup(popup, max_width=320),
        ).add_to(map_obj)

    map_obj.fit_bounds(display_points)
    return map_obj
