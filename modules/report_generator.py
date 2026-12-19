from __future__ import annotations 
  
from datetime import datetime 
from pathlib import Path 
from typing import Any 
  
from reportlab.lib import colors 
from reportlab.lib.pagesizes import A4 
from reportlab.lib.styles import getSampleStyleSheet 
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle 
  
  
def generate_pdf_report(output_path: str | Path, title: str, summary: dict[str, Any], detections: list[dict[str, Any]], 
image_path: str | Path | None = None) -> str: 
    output = Path(output_path) 
    output.parent.mkdir(parents=True, exist_ok=True) 
  
    doc = SimpleDocTemplate(str(output), pagesize=A4) 
    styles = getSampleStyleSheet() 
    story = [] 
  
    story.append(Paragraph(title, styles["Title"])) 
    story.append(Spacer(1, 18)) 
    story.append(Paragraph(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles["Normal"])) 
    story.append(Spacer(1, 12)) 
  
    summary_rows = [ 
        ["Metric", "Value"], 
        ["Total detections", summary.get("total", 0)], 
        ["High risk", summary.get("high", 0)], 
        ["Medium risk", summary.get("medium", 0)], 
        ["Low risk", summary.get("low", 0)], 
        ["Unknown risk", summary.get("unknown", 0)], 
    ] 
    summary_table = Table(summary_rows) 
    summary_table.setStyle(TableStyle([ 
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")), 
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), 
        ("GRID", (0, 0), (-1, -1), 1, colors.grey), 
        ("ALIGN", (1, 1), (-1, -1), "CENTER"), 
    ])) 
    story.append(summary_table) 
    story.append(Spacer(1, 18)) 
  
    if detections: 
        table_rows = [["Detection ID", "Category", "Risk", "Confidence"]] 
        for detection in detections[:10]: 
            table_rows.append([ 
                detection.get("detection_id", "N/A"), 
                detection.get("hazard_category", "unknown"), 
                detection.get("risk_level", "UNKNOWN"), 
                str(detection.get("confidence", "N/A")), 
            ]) 
        detection_table = Table(table_rows) 
        detection_table.setStyle(TableStyle([ 
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#d32f2f")), 
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), 
            ("GRID", (0, 0), (-1, -1), 1, colors.grey), 
            ("ALIGN", (1, 1), (-1, -1), "CENTER"), 
        ])) 
        story.append(Paragraph("Recent detections", styles["Heading2"])) 
        story.append(detection_table) 
  
    if image_path: 
        story.append(Spacer(1, 18)) 
        story.append(Paragraph("Annotated Image", styles["Heading2"])) 
        from reportlab.platypus import Image 
        story.append(Image(str(image_path), width=220, height=160)) 
  
    doc.build(story) 
    return str(output) 
