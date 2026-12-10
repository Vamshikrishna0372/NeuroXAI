"""Single-page clinical diagnostic PDF report generator using ReportLab."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

from app.config import get_settings

PAGE_WIDTH, PAGE_HEIGHT = A4  # 595.27 x 841.89 pt

_DARK_NAVY = colors.HexColor("#0F172A")
_TEAL_ACCENT = colors.HexColor("#0D9488")
_SLATE_BORDER = colors.HexColor("#CBD5E1")
_SLATE_BG = colors.HexColor("#F8FAFC")
_SLATE_TEXT = colors.HexColor("#334155")
_MUTED_TEXT = colors.HexColor("#64748B")
_HIGHLIGHT_BG = colors.HexColor("#F0FDFA")


def _resolve_panel_path(
    explicit_path: Optional[str | Path],
    url_or_rel: Optional[str],
    uploads_dir: Path,
) -> Optional[Path]:
    """Resolve an MRI panel path from an explicit filesystem path or /uploads URL."""
    if explicit_path is not None:
        p = Path(explicit_path)
        if p.is_file():
            return p

    if url_or_rel:
        cleaned = url_or_rel.strip().lstrip("/")
        if cleaned.startswith("uploads/"):
            cleaned = cleaned[len("uploads/") :]
        candidate = (uploads_dir / cleaned).resolve()
        try:
            candidate.relative_to(uploads_dir.resolve())
            if candidate.is_file():
                return candidate
        except ValueError:
            return None
    return None


def _draw_image_panel(
    pdf: canvas.Canvas,
    x: float,
    y: float,
    width: float,
    height: float,
    title: str,
    image_path: Optional[Path],
) -> None:
    """Draw a framed MRI visual panel with title caption."""
    pdf.setStrokeColor(_SLATE_BORDER)
    pdf.setFillColor(_SLATE_BG)
    pdf.roundRect(x, y, width, height, radius=4, stroke=1, fill=1)

    # Caption bar at top of frame
    caption_h = 18.0
    pdf.setFillColor(_DARK_NAVY)
    pdf.rect(x, y + height - caption_h, width, caption_h, stroke=0, fill=1)
    pdf.setFillColor(colors.white)
    pdf.setFont("Helvetica-Bold", 8.5)
    pdf.drawCentredString(x + width / 2.0, y + height - 12.5, title)

    img_pad = 6.0
    img_x = x + img_pad
    img_y = y + img_pad
    img_w = width - 2 * img_pad
    img_h = height - caption_h - 2 * img_pad

    if image_path is not None and image_path.is_file():
        reader = ImageReader(str(image_path))
        pdf.drawImage(
            reader,
            img_x,
            img_y,
            width=img_w,
            height=img_h,
            preserveAspectRatio=True,
            anchor="c",
        )
    else:
        pdf.setFillColor(_MUTED_TEXT)
        pdf.setFont("Helvetica-Oblique", 8)
        pdf.drawCentredString(x + width / 2.0, y + (height - caption_h) / 2.0, "Image unavailable")


def _format_timestamp(timestamp: Optional[str | datetime]) -> str:
    if isinstance(timestamp, datetime):
        dt = timestamp if timestamp.tzinfo else timestamp.replace(tzinfo=timezone.utc)
        return dt.strftime("%Y-%m-%d %H:%M UTC")
    if isinstance(timestamp, str) and timestamp.strip():
        return timestamp.strip()
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def generate_scan_report_pdf(
    scan_data: Mapping[str, Any],
    uploads_dir: Optional[str | Path] = None,
) -> bytes:
    """Generate a single-page clinical diagnostic PDF report and return raw PDF bytes.

    Expected ``scan_data`` keys (missing optional fields handled gracefully):
      - ``scan_id`` (or ``id``)
      - ``patient_label``
      - ``mri_field_strength`` (e.g. ``"1.5T"`` / ``"3.0T"``)
      - ``doctor_name`` (or ``uploaded_by_name`` / ``doctor_email``)
      - ``created_at``
      - ``predicted_class``
      - ``confidence`` (0-100 float)
      - ``selected_features`` (int) and ``total_features`` (int, default 512)
      - ``probabilities`` (dict mapping class name -> probability in [0, 1] or [0, 100])
      - ``clinical_notes`` (or ``notes``)
      - ``raw_path`` / ``raw_url``, ``clahe_path`` / ``clahe_url``, ``gradcam_path`` / ``gradcam_url``
    """
    resolved_uploads = (
        Path(uploads_dir).resolve() if uploads_dir else get_settings().UPLOADS_DIR.resolve()
    )

    scan_id = str(scan_data.get("scan_id") or scan_data.get("id") or "N/A")
    patient_label = str(scan_data.get("patient_label") or "Anonymous Patient")
    field_strength = str(
        scan_data.get("tesla_strength") or scan_data.get("mri_field_strength") or "3.0T"
    )
    doctor_name = str(
        scan_data.get("doctor_name")
        or scan_data.get("uploaded_by_name")
        or scan_data.get("doctor_email")
        or "Attending Radiologist"
    )
    timestamp_str = _format_timestamp(scan_data.get("created_at"))

    predicted_class = str(scan_data.get("predicted_class") or "Unknown")
    confidence = float(scan_data.get("confidence") or 0.0)
    selected_features = int(scan_data.get("selected_features") or 0)
    total_features = int(scan_data.get("total_features") or 512)
    notes = str(scan_data.get("clinical_notes") or scan_data.get("notes") or "").strip()
    if not notes:
        notes = "No radiologist clinical remarks recorded for this scan."

    raw_ann = scan_data.get("lesion_annotations") or []
    ann_lines = []
    for item in raw_ann:
        if isinstance(item, Mapping):
            lbl = str(item.get("label") or "Lesion Span")
            lpx = float(item.get("length_px") or 0.0)
            lmm = item.get("length_mm")
            if lmm is not None:
                ann_lines.append(f"{lbl}: {float(lmm):.1f} mm ({lpx:.1f} px)")
            else:
                ann_lines.append(f"{lbl}: {lpx:.1f} px")
    if ann_lines:
        notes = f"{notes}\n\nMeasured Lesion Caliper ROIs: " + "; ".join(ann_lines)

    raw_probs: Dict[str, Any] = dict(scan_data.get("probabilities") or {})

    buf = io.BytesIO()
    pdf = canvas.Canvas(buf, pagesize=A4)
    pdf.setTitle(f"NeuroXAI Diagnostic Report - {scan_id}")
    pdf.setAuthor("NeuroXAI Clinical Decision Support")

    margin = 36.0
    content_w = PAGE_WIDTH - 2 * margin

    # 1. Header Banner
    header_h = 66.0
    header_y = PAGE_HEIGHT - header_h
    pdf.setFillColor(_DARK_NAVY)
    pdf.rect(0, header_y, PAGE_WIDTH, header_h, stroke=0, fill=1)
    pdf.setFillColor(_TEAL_ACCENT)
    pdf.rect(0, header_y, PAGE_WIDTH, 4.0, stroke=0, fill=1)

    pdf.setFillColor(colors.white)
    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(margin, PAGE_HEIGHT - 28.0, "NEUROXAI DIAGNOSTIC REPORT")
    pdf.setFillColor(colors.HexColor("#CBD5E1"))
    pdf.setFont("Helvetica", 8.5)
    pdf.drawString(
        margin,
        PAGE_HEIGHT - 44.0,
        "Hybrid EfficientNet-B0 + Vision Transformer + Attention Fusion + GWO Decision Support",
    )
    pdf.setFont("Helvetica-Bold", 8.5)
    pdf.drawRightString(PAGE_WIDTH - margin, PAGE_HEIGHT - 28.0, f"Scan ID: {scan_id}")
    pdf.setFont("Helvetica", 8.5)
    pdf.drawRightString(PAGE_WIDTH - margin, PAGE_HEIGHT - 44.0, timestamp_str)

    # 2. Patient & Study Metadata Table
    meta_rows = [
        ["Scan ID", scan_id, "Patient Label", patient_label],
        ["MRI Field Strength", field_strength, "Radiologist / Clinician", doctor_name],
    ]
    meta_table = Table(
        meta_rows,
        colWidths=[content_w * 0.18, content_w * 0.32, content_w * 0.22, content_w * 0.28],
        rowHeights=[22, 22],
    )
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), _SLATE_BG),
                ("BACKGROUND", (2, 0), (2, -1), _SLATE_BG),
                ("TEXTCOLOR", (0, 0), (-1, -1), _SLATE_TEXT),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
                ("FONTNAME", (3, 0), (3, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.6, _SLATE_BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    meta_y = header_y - 58.0
    meta_table.wrapOn(pdf, content_w, 60)
    meta_table.drawOn(pdf, margin, meta_y)

    # 3. Diagnostic Summary Badge Card
    badge_h = 54.0
    badge_y = meta_y - 68.0
    pdf.setFillColor(_HIGHLIGHT_BG)
    pdf.setStrokeColor(_TEAL_ACCENT)
    pdf.setLineWidth(1.2)
    pdf.roundRect(margin, badge_y, content_w, badge_h, radius=5, stroke=1, fill=1)
    pdf.setLineWidth(1.0)

    col_w = content_w / 3.0
    summary_items = [
        ("PREDICTED CLASSIFICATION", predicted_class),
        ("MODEL CONFIDENCE", f"{confidence:.2f}%"),
        ("GWO FEATURE COMPRESSION", f"{selected_features} / {total_features} dims"),
    ]
    for idx, (label, val) in enumerate(summary_items):
        cx = margin + idx * col_w + 12.0
        pdf.setFillColor(_MUTED_TEXT)
        pdf.setFont("Helvetica-Bold", 7.5)
        pdf.drawString(cx, badge_y + 36.0, label)
        pdf.setFillColor(_DARK_NAVY)
        pdf.setFont("Helvetica-Bold", 13)
        pdf.drawString(cx, badge_y + 15.0, val)

    # 4. 4-Class Probability Breakdown Table
    section_prob_y = badge_y - 20.0
    pdf.setFillColor(_DARK_NAVY)
    pdf.setFont("Helvetica-Bold", 10)
    pdf.drawString(margin, section_prob_y, "4-Class Differential Probability Breakdown")

    ordered_classes = ["Glioma", "Meningioma", "No-Tumor", "Pituitary"]
    for k in raw_probs:
        if k not in ordered_classes:
            ordered_classes.append(k)

    prob_rows = [["Tumor / Diagnostic Class", "Probability (%)", "Status"]]
    for cls_name in ordered_classes[:4]:
        val = float(raw_probs.get(cls_name, 0.0))
        pct = val if val > 1.0 else val * 100.0
        status = "Primary Prediction" if cls_name.lower() == predicted_class.lower() else "Secondary"
        prob_rows.append([cls_name, f"{pct:.2f}%", status])

    prob_table = Table(
        prob_rows,
        colWidths=[content_w * 0.44, content_w * 0.24, content_w * 0.32],
        rowHeights=[20, 19, 19, 19, 19],
    )
    table_styles = [
        ("BACKGROUND", (0, 0), (-1, 0), _DARK_NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ALIGN", (1, 0), (1, -1), "RIGHT"),
        ("GRID", (0, 0), (-1, -1), 0.6, _SLATE_BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]
    for row_idx, row in enumerate(prob_rows[1:], start=1):
        if row[2] == "Primary Prediction":
            table_styles.append(("BACKGROUND", (0, row_idx), (-1, row_idx), _HIGHLIGHT_BG))
            table_styles.append(("FONTNAME", (0, row_idx), (-1, row_idx), "Helvetica-Bold"))
    prob_table.setStyle(TableStyle(table_styles))
    prob_table_y = section_prob_y - 102.0
    prob_table.wrapOn(pdf, content_w, 110)
    prob_table.drawOn(pdf, margin, prob_table_y)

    # 5. Side-by-Side MRI Visual Panels
    panels_title_y = prob_table_y - 20.0
    pdf.setFillColor(_DARK_NAVY)
    pdf.setFont("Helvetica-Bold", 10)
    pdf.drawString(margin, panels_title_y, "Multimodal MRI Preprocessing & Grad-CAM Localization")

    panel_gap = 12.0
    panel_w = (content_w - 2 * panel_gap) / 3.0
    panel_h = 178.0
    panel_y = panels_title_y - panel_h - 8.0

    raw_img = _resolve_panel_path(
        scan_data.get("raw_path"),
        scan_data.get("raw_image_url") or scan_data.get("raw_url"),
        resolved_uploads,
    )
    clahe_img = _resolve_panel_path(
        scan_data.get("clahe_path"),
        scan_data.get("clahe_image_url") or scan_data.get("clahe_url"),
        resolved_uploads,
    )
    gradcam_img = _resolve_panel_path(
        scan_data.get("gradcam_path"),
        scan_data.get("gradcam_image_url") or scan_data.get("gradcam_url"),
        resolved_uploads,
    )

    _draw_image_panel(pdf, margin, panel_y, panel_w, panel_h, "1. Original MRI", raw_img)
    _draw_image_panel(
        pdf, margin + panel_w + panel_gap, panel_y, panel_w, panel_h, "2. CLAHE Enhanced", clahe_img
    )
    _draw_image_panel(
        pdf,
        margin + 2 * (panel_w + panel_gap),
        panel_y,
        panel_w,
        panel_h,
        "3. Grad-CAM Localization",
        gradcam_img,
    )

    # 6. Explainable Localization Telemetry Strip
    raw_gm = scan_data.get("gradcam_metrics")
    gm = dict(raw_gm) if isinstance(raw_gm, Mapping) else {}
    peak_act = gm.get("peak_activation")
    coverage_pct = gm.get("hotspot_coverage_pct")
    quadrant = str(gm.get("primary_quadrant") or "Not computed")

    telemetry_y = panel_y - 38.0
    telemetry_rows = [
        [
            "Explainable Localization Telemetry",
            f"Peak Activation: {float(peak_act):.3f}" if peak_act is not None else "Peak Activation: N/A",
            f"Hotspot Coverage (>0.55): {float(coverage_pct):.2f}%"
            if coverage_pct is not None
            else "Hotspot Coverage: N/A",
            f"Primary Focus: {quadrant}",
        ]
    ]
    telemetry_table = Table(
        telemetry_rows,
        colWidths=[content_w * 0.28, content_w * 0.21, content_w * 0.23, content_w * 0.28],
        rowHeights=[24],
    )
    telemetry_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, 0), _DARK_NAVY),
                ("TEXTCOLOR", (0, 0), (0, 0), colors.white),
                ("BACKGROUND", (1, 0), (-1, 0), _HIGHLIGHT_BG),
                ("TEXTCOLOR", (1, 0), (-1, 0), _DARK_NAVY),
                ("FONTNAME", (0, 0), (0, 0), "Helvetica-Bold"),
                ("FONTNAME", (1, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                ("GRID", (0, 0), (-1, -1), 0.6, _TEAL_ACCENT),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    telemetry_table.wrapOn(pdf, content_w, 30)
    telemetry_table.drawOn(pdf, margin, telemetry_y)

    # 7. Radiologist Clinical Remarks
    remarks_title_y = telemetry_y - 18.0
    pdf.setFillColor(_DARK_NAVY)
    pdf.setFont("Helvetica-Bold", 10)
    pdf.drawString(margin, remarks_title_y, "Radiologist Clinical Remarks")

    remarks_box_h = 84.0
    remarks_box_y = remarks_title_y - remarks_box_h - 6.0
    pdf.setStrokeColor(_SLATE_BORDER)
    pdf.setFillColor(_SLATE_BG)
    pdf.roundRect(margin, remarks_box_y, content_w, remarks_box_h, radius=4, stroke=1, fill=1)

    styles = getSampleStyleSheet()
    note_style = ParagraphStyle(
        "NeuroXAINotes",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=_SLATE_TEXT,
    )
    escaped_notes = (
        notes.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br/>")
    )
    para = Paragraph(escaped_notes, note_style)
    _, actual_h = para.wrapOn(pdf, content_w - 16.0, remarks_box_h - 14.0)
    para.drawOn(pdf, margin + 8.0, remarks_box_y + remarks_box_h - 8.0 - actual_h)

    # 7. Clinical Decision-Support Disclaimer Footer
    footer_y = 42.0
    pdf.setStrokeColor(_SLATE_BORDER)
    pdf.line(margin, footer_y + 24.0, PAGE_WIDTH - margin, footer_y + 24.0)
    pdf.setFillColor(_MUTED_TEXT)
    pdf.setFont("Helvetica-Bold", 7.5)
    pdf.drawString(margin, footer_y + 11.0, "CLINICAL DECISION-SUPPORT DISCLAIMER")
    pdf.setFont("Helvetica", 7.5)
    pdf.drawString(
        margin,
        footer_y,
        "This AI-assisted report (NeuroXAI) is intended strictly for clinical decision support and research review. "
        "Final diagnosis must be confirmed by a board-certified radiologist.",
    )
    pdf.drawRightString(PAGE_WIDTH - margin, footer_y, "Page 1 of 1")

    pdf.showPage()
    pdf.save()
    return buf.getvalue()
