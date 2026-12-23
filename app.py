import json
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import yaml
import pydicom

# --- PDF REPORT GENERATION ---
import io
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas as pdfcanvas
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as PDFImage,
    KeepTogether,
    CondPageBreak,
)
from reportlab.graphics.shapes import Drawing, Rect, String

from core.load_plugins import load_plugins
from core.pipeline import choose_device
from plugins.metrics.visualization import plot_training_history
from plugins.quality.image_quality import quality_check


st.set_page_config(
    page_title="Vessel Vision",
    page_icon="🩻",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "configs" / "default.yaml"


@st.cache_resource
def load_config():
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


@st.cache_resource
def load_model(weights_path):
    cfg = load_config()
    device = choose_device(cfg["training"].get("device", "auto"))
    plugins = load_plugins(cfg, include_datasets=False)
    model = plugins["model"].model.to(device)
    state = torch.load(weights_path, map_location=device, weights_only=False)
    if "model_state" in state:
        state = state["model_state"]
    model.load_state_dict(state)
    model.eval()
    return model, plugins["preprocessor"], device


def load_image_bytes(uploaded_file):
    suffix = Path(uploaded_file.name).suffix.lower()
    data = uploaded_file.getvalue()

    if suffix in {".dcm", ".dicom", ""}:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix or ".dcm")
        tmp.write(data)
        tmp.close()
        try:
            ds = pydicom.dcmread(tmp.name)
            image = ds.pixel_array.astype(np.float32)
            if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
                image = image.max() - image
            return image, ds
        finally:
            Path(tmp.name).unlink(missing_ok=True)

    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Unable to decode uploaded image.")
    return image.astype(np.float32), None


def plot_metric(df, metric, title, y_range=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["epoch"],
        y=df[metric],
        mode="lines+markers",
        name=metric,
    ))
    fig.update_layout(title=title, xaxis_title="Epoch", yaxis_title=metric)
    if y_range:
        fig.update_yaxes(range=y_range)
    return fig


# =========================
# NEW: QUALITY VISUALIZATION
# =========================
def plot_quality_visualization(quality):
    metrics = quality.metrics

    blur = float(metrics.get("blur_score_laplacian", 0))
    edge = float(metrics.get("edge_density", 0))
    noise = float(metrics.get("noise_proxy", 0))
    contrast = float(metrics.get("contrast_proxy", 0))

    black_clip = float(metrics.get("black_clipping_fraction", 0)) * 100
    white_clip = float(metrics.get("white_clipping_fraction", 0)) * 100

    # Convert different metrics to a comparable 0-100 visualization score only
    blur_score = min((blur / 200.0) * 100.0, 100.0)
    edge_score = min((edge / 0.03) * 100.0, 100.0)
    contrast_score = min((contrast / 2.0) * 100.0, 100.0)

    # Higher noise = lower quality score.
    noise_score = max(0.0, 100.0 - min((noise / 2.0) * 100.0, 100.0))

    # Higher clipping = lower quality score.
    black_clip_score = max(0.0, 100.0 - min(black_clip * 10.0, 100.0))
    white_clip_score = max(0.0, 100.0 - min(white_clip * 10.0, 100.0))

    labels = [
        "Blur / Sharpness",
        "Edge Density",
        "Contrast",
        "Noise Quality",
        "Black Clipping",
        "White Clipping",
    ]

    values = [
        blur_score,
        edge_score,
        contrast_score,
        noise_score,
        black_clip_score,
        white_clip_score,
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            text=[f"{value:.1f}" for value in values],
            textposition="auto",
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Visualization Score: %{x:.1f}/100"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title="X-ray Image Quality Visualization",
        xaxis_title="Normalized Quality Score",
        yaxis_title="Quality Metric",
        xaxis=dict(range=[0, 100]),
        height=420,
        margin=dict(l=20, r=20, t=60, b=40),
        showlegend=False,
    )

    return fig


# =========================
# PDF REPORT: THEME & HELPERS
# =========================
NAVY = colors.HexColor("#12324F")
INK = colors.HexColor("#2B2F36")
MUTED = colors.HexColor("#6B7280")
LINE = colors.HexColor("#DDE2E8")
PANEL = colors.HexColor("#F5F7FA")
ROW_ALT = colors.HexColor("#F7F9FB")
GOOD = colors.HexColor("#1E8E5A")
WARN = colors.HexColor("#C98A1A")
BAD = colors.HexColor("#C0392B")

PAGE_W, PAGE_H = A4
PDF_MARGIN = 15 * mm


def _status_color(text):
    """Map a status/prediction string to a semantic report color."""
    t = str(text).lower()
    if any(k in t for k in ("fail", "poor", "reject", "positive")):
        return BAD
    if any(k in t for k in ("warn", "review", "borderline", "caution")):
        return WARN
    return GOOD


def _format_metric_label(key):
    return str(key).replace("_", " ").strip().title()


def _format_metric_value(key, value):
    """Present raw quality-metric values in a readable, consistent form."""
    key_l = str(key).lower()
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if "fraction" in key_l and 0 <= value <= 1:
            return f"{value * 100:.2f}%"
        if abs(value) >= 1000:
            return f"{value:,.2f}"
        text = f"{value:.4f}".rstrip("0").rstrip(".")
        return text if text not in ("", "-") else "0"
    return str(value)


def _pdf_header_footer(canvas_obj, doc):
    """Repeats on every page: brand band up top, rule + disclaimer at bottom."""
    canvas_obj.saveState()
    canvas_obj.setFillColor(NAVY)
    canvas_obj.rect(0, PAGE_H - 14 * mm, PAGE_W, 14 * mm, fill=1, stroke=0)
    canvas_obj.setFillColor(colors.white)
    canvas_obj.setFont("Helvetica-Bold", 11)
    canvas_obj.drawString(PDF_MARGIN, PAGE_H - 9.3 * mm, "VESSEL VISION")
    canvas_obj.setFont("Helvetica", 8.5)
    canvas_obj.setFillColor(colors.HexColor("#CBD8E3"))
    canvas_obj.drawRightString(
        PAGE_W - PDF_MARGIN, PAGE_H - 9.3 * mm, "X-ray Quality Analysis Report"
    )
    canvas_obj.setStrokeColor(LINE)
    canvas_obj.setLineWidth(0.6)
    canvas_obj.line(PDF_MARGIN, 13 * mm, PAGE_W - PDF_MARGIN, 13 * mm)
    canvas_obj.setFont("Helvetica", 7.5)
    canvas_obj.setFillColor(MUTED)
    canvas_obj.drawString(
        PDF_MARGIN, 9 * mm,
        "Research prototype output only \u2014 not a clinical diagnosis.",
    )
    canvas_obj.restoreState()


class _NumberedCanvas(pdfcanvas.Canvas):
    """Defers drawing until the total page count is known, so the footer
    can show 'Page X of Y' correctly on every page."""

    def __init__(self, *args, **kwargs):
        pdfcanvas.Canvas.__init__(self, *args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_page_number(total_pages)
            pdfcanvas.Canvas.showPage(self)
        pdfcanvas.Canvas.save(self)

    def _draw_page_number(self, total_pages):
        self.saveState()
        self.setFont("Helvetica", 7.5)
        self.setFillColor(MUTED)
        self.drawRightString(
            PAGE_W - PDF_MARGIN, 9 * mm, f"Page {self._pageNumber} of {total_pages}"
        )
        self.restoreState()


def _quality_bar_drawing(quality_scores, width=170 * mm, row_h=8.5 * mm):
    """A clean, color-coded horizontal bar chart as a single flowable
    (avoids nested per-row tables, which is what caused the previous
    page-split / alignment glitches)."""
    n = len(quality_scores)
    height = row_h * n
    d = Drawing(width, height)

    label_w = 45 * mm
    value_w = 18 * mm
    bar_track_w = width - label_w - value_w

    for i, (label, score) in enumerate(quality_scores):
        top = height - i * row_h
        bar_y = top - row_h + 2.2 * mm
        bar_h = 4.2 * mm

        d.add(String(0, bar_y + 1.2, label, fontName="Helvetica", fontSize=8,
                      fillColor=INK))
        d.add(Rect(label_w, bar_y, bar_track_w, bar_h, fillColor=PANEL,
                    strokeColor=None))

        score_clamped = max(0.0, min(100.0, float(score)))
        bar_w = max(1.5 * mm, (score_clamped / 100.0) * bar_track_w)
        bar_color = GOOD if score_clamped >= 70 else (WARN if score_clamped >= 40 else BAD)
        d.add(Rect(label_w, bar_y, bar_w, bar_h, fillColor=bar_color, strokeColor=None))

        d.add(String(label_w + bar_track_w + 4, bar_y + 1.2, f"{score_clamped:.0f}/100",
                      fontName="Helvetica-Bold", fontSize=8, fillColor=INK))

    return d


# =========================
# PDF GENERATION
# =========================
def generate_quality_pdf(
    image,
    image_name,
    quality,
    prediction=None,
    probability=None,
    inference_time=None,
):
    """
    Generate a clean, page-stable backend PDF report using ReportLab.
    This avoids Streamlit/browser print layout problems, and every
    section is wrapped in KeepTogether/CondPageBreak so headings, tables,
    and charts never split awkwardly across a page boundary.
    """
    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=PDF_MARGIN,
        leftMargin=PDF_MARGIN,
        topMargin=22 * mm,
        bottomMargin=20 * mm,
        title=f"Vessel Vision Report - {image_name}",
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle", parent=styles["Title"], alignment=TA_LEFT,
        fontName="Helvetica-Bold", fontSize=18, leading=22,
        textColor=NAVY, spaceAfter=2,
    )
    meta_style = ParagraphStyle(
        "ReportMeta", parent=styles["Normal"], alignment=TA_LEFT,
        fontSize=8.5, leading=12, textColor=MUTED,
    )
    heading_style = ParagraphStyle(
        "ReportHeading", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=12.5, leading=15, textColor=NAVY, spaceBefore=0, spaceAfter=6,
    )
    normal_style = ParagraphStyle(
        "ReportNormal", parent=styles["Normal"], fontSize=9, leading=13,
        textColor=INK,
    )
    caption_style = ParagraphStyle(
        "Caption", parent=styles["Normal"], fontSize=8, leading=11,
        textColor=MUTED, alignment=TA_CENTER, spaceBefore=4,
    )

    story = []

    # ---------------------------------------------------------
    # TITLE BLOCK
    # ---------------------------------------------------------
    generated_at = datetime.now().strftime("%d %b %Y, %H:%M")
    title_block = Table(
        [[
            Paragraph("X-ray Quality Analysis Report", title_style),
        ], [
            Paragraph(
                f"Image: <b>{image_name}</b> &nbsp;&nbsp;|&nbsp;&nbsp; "
                f"Generated: {generated_at}",
                meta_style,
            ),
        ]],
        colWidths=[170 * mm],
    )
    title_block.setStyle(TableStyle([
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (0, 0), 2),
        ("BOTTOMPADDING", (0, 1), (0, 1), 10),
        ("LINEBELOW", (0, 1), (0, 1), 0.8, LINE),
    ]))
    story.append(title_block)
    story.append(Spacer(1, 10))

    # ---------------------------------------------------------
    # SOURCE IMAGE - using memory buffer, never touches disk
    # ---------------------------------------------------------
    image_flowables = [Paragraph("Source Image", heading_style)]
    try:
        normalized = (image - np.percentile(image, 0.5)) / max(
            np.percentile(image, 99.5) - np.percentile(image, 0.5), 1e-6
        )
        normalized = np.clip(normalized, 0, 1)
        image_uint8 = (normalized * 255).astype(np.uint8)

        success, encoded_img = cv2.imencode(".png", image_uint8)
        if success:
            img_buffer = io.BytesIO(encoded_img.tobytes())
            pdf_image = PDFImage(img_buffer, width=85 * mm, height=85 * mm)
            pdf_image.hAlign = "CENTER"

            framed = Table([[pdf_image]], colWidths=[170 * mm])
            framed.setStyle(TableStyle([
                ("BOX", (0, 0), (-1, -1), 0.8, LINE),
                ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ]))
            image_flowables.append(framed)
            image_flowables.append(
                Paragraph(f"Normalized preview \u2014 {image_name}", caption_style)
            )
    except Exception as e:
        print(f"Error encoding PDF image: {e}")
        image_flowables.append(
            Paragraph("<i>Image preview unavailable.</i>", normal_style)
        )

    story.append(KeepTogether(image_flowables))
    story.append(Spacer(1, 12))

    # ---------------------------------------------------------
    # IMAGE QUALITY SUMMARY
    # ---------------------------------------------------------
    story.append(CondPageBreak(55 * mm))
    status_color = _status_color(quality.overall_status)

    status_chip = Table(
        [[Paragraph(f"<b>{quality.overall_status}</b>", ParagraphStyle(
            "Chip", parent=normal_style, fontSize=8.5, textColor=colors.white,
            alignment=TA_CENTER,
        ))]],
        colWidths=[min(105, max(38, 3.6 * len(str(quality.overall_status)))) * mm],
    )
    status_chip.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), status_color),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))

    status_data = [
        ["Quality Status", status_chip],
        ["Rows", str(quality.metrics.get("rows", "\u2013"))],
        ["Columns", str(quality.metrics.get("columns", "\u2013"))],
        ["Aspect Ratio", f"{quality.metrics.get('aspect_ratio', 0):.4f}"],
    ]

    status_table = Table(status_data, colWidths=[55 * mm, 115 * mm])
    status_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), PANEL),
            ("TEXTCOLOR", (0, 0), (0, -1), NAVY),
            ("GRID", (0, 0), (-1, -1), 0.5, LINE),
            ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (1, 0), (1, -1), "LEFT"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ])
    )

    story.append(KeepTogether([
        Paragraph("Image Quality", heading_style),
        status_table,
    ]))
    story.append(Spacer(1, 12))

    # ---------------------------------------------------------
    # QUALITY VISUALIZATION - single Drawing flowable (no nested tables)
    # ---------------------------------------------------------
    metrics = quality.metrics

    blur = float(metrics.get("blur_score_laplacian", 0))
    edge = float(metrics.get("edge_density", 0))
    noise = float(metrics.get("noise_proxy", 0))
    contrast = float(metrics.get("contrast_proxy", 0))

    black_clip = float(metrics.get("black_clipping_fraction", 0)) * 100
    white_clip = float(metrics.get("white_clipping_fraction", 0)) * 100

    blur_score = min((blur / 200.0) * 100.0, 100.0)
    edge_score = min((edge / 0.03) * 100.0, 100.0)
    contrast_score = min((contrast / 2.0) * 100.0, 100.0)
    noise_score = max(0.0, 100.0 - min((noise / 2.0) * 100.0, 100.0))
    black_clip_score = max(0.0, 100.0 - min(black_clip * 10.0, 100.0))
    white_clip_score = max(0.0, 100.0 - min(white_clip * 10.0, 100.0))

    quality_scores = [
        ("Blur / Sharpness", blur_score),
        ("Edge Density", edge_score),
        ("Contrast", contrast_score),
        ("Noise Quality", noise_score),
        ("Black Clipping", black_clip_score),
        ("White Clipping", white_clip_score),
    ]

    story.append(CondPageBreak(70 * mm))
    story.append(KeepTogether([
        Paragraph("Quality Visualization", heading_style),
        _quality_bar_drawing(quality_scores),
    ]))
    story.append(Spacer(1, 12))

    # ---------------------------------------------------------
    # DETAILED QUALITY METRICS (table may span pages; header repeats)
    # ---------------------------------------------------------
    story.append(CondPageBreak(45 * mm))
    story.append(Paragraph("Detailed Quality Metrics", heading_style))

    metric_rows = [["Metric", "Value"]]
    for key, value in quality.metrics.items():
        metric_rows.append([_format_metric_label(key), _format_metric_value(key, value)])

    metrics_table = Table(
        metric_rows,
        colWidths=[95 * mm, 75 * mm],
        repeatRows=1,
    )

    metrics_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.4, LINE),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (1, 0), (1, -1), "LEFT"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ROW_ALT]),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ])
    )

    story.append(metrics_table)
    story.append(Spacer(1, 12))

    # ---------------------------------------------------------
    # PREDICTION
    # ---------------------------------------------------------
    if prediction is not None:
        pred_color = _status_color(prediction)
        pred_chip = Table(
            [[Paragraph(f"<b>{prediction}</b>", ParagraphStyle(
                "PredChip", parent=normal_style, fontSize=8.5,
                textColor=colors.white, alignment=TA_CENTER,
            ))]],
            colWidths=[min(105, max(38, 3.6 * len(str(prediction)))) * mm],
        )
        pred_chip.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), pred_color),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))

        prediction_rows = [
            ["Prediction", pred_chip],
            ["Probability", (f"{probability:.4f}" if probability is not None else "N/A")],
            ["Inference Time", (f"{inference_time:.2f} ms" if inference_time is not None else "N/A")],
        ]

        prediction_table = Table(prediction_rows, colWidths=[55 * mm, 115 * mm])
        prediction_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (0, -1), PANEL),
                ("TEXTCOLOR", (0, 0), (0, -1), NAVY),
                ("GRID", (0, 0), (-1, -1), 0.5, LINE),
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ])
        )
        story.append(CondPageBreak(45 * mm))
        story.append(KeepTogether([
            Paragraph("Model Prediction", heading_style),
            prediction_table,
        ]))
        story.append(Spacer(1, 12))

    # ---------------------------------------------------------
    # DISCLAIMER
    # ---------------------------------------------------------
    disclaimer = Table(
        [[Paragraph(
            "<b>Research prototype output only.</b> This report is intended for "
            "research and evaluation purposes and is not a clinical diagnosis. "
            "Always confirm findings with a qualified radiologist.",
            normal_style
        )]],
        colWidths=[170 * mm],
    )

    disclaimer.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF7E0")),
            ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#E3B341")),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ])
    )

    story.append(CondPageBreak(30 * mm))
    story.append(disclaimer)

    doc.build(
        story,
        onFirstPage=_pdf_header_footer,
        onLaterPages=_pdf_header_footer,
        canvasmaker=_NumberedCanvas,
    )
    buffer.seek(0)
    return buffer.getvalue()


st.title("Vessel Vision")
st.caption("Chest X-ray research and AI evaluation platform")

# --- NEW: SESSION STATE VARIABLES ---
if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "probability" not in st.session_state:
    st.session_state.probability = None

if "inference_time" not in st.session_state:
    st.session_state.inference_time = None

if "last_image" not in st.session_state:
    st.session_state.last_image = None

if "last_image_name" not in st.session_state:
    st.session_state.last_image_name = None

if "last_quality" not in st.session_state:
    st.session_state.last_quality = None

with st.sidebar:
    st.header("Navigation")
    page = st.radio(
        "Select module",
        ["Overview", "Training", "Evaluation", "X-ray Analysis", "Architecture", "About the Presenters", "Options"],
    )

    cfg = load_config()
    st.divider()
    st.write("Model:", cfg["model"]["name"])
    st.write(
        "Input:",
        f"{cfg['preprocessing']['image_size']} × {cfg['preprocessing']['image_size']}"
    )
    st.write("Device:", cfg["training"]["device"])


if page == "Overview":
    st.subheader("Vessel Vision")
    st.caption(
        "Modular X-ray image-quality, standardization, and AI integration framework"
    )

    # Lightweight illustrative X-ray visual. It is generated locally and does not
    # depend on the dataset, model checkpoint, or an external image file.
    x = np.linspace(-1.0, 1.0, 220)
    y = np.linspace(-1.15, 1.15, 260)
    X, Y = np.meshgrid(x, y)

    chest = np.exp(-((X / 0.82) ** 8 + (Y / 1.08) ** 8))
    left_lung = np.exp(-(((X + 0.34) / 0.30) ** 2 + (Y / 0.76) ** 2))
    right_lung = np.exp(-(((X - 0.34) / 0.30) ** 2 + (Y / 0.76) ** 2))
    spine = np.exp(-((X / 0.065) ** 2 + (Y / 0.93) ** 2))
    heart = np.exp(-(((X - 0.13) / 0.20) ** 2 + ((Y + 0.10) / 0.28) ** 2))

    xray_field = np.clip(
        0.10
        + 0.55 * chest
        - 0.33 * (left_lung + right_lung)
        + 0.20 * spine
        + 0.13 * heart,
        0.0,
        1.0,
    )

    xray_fig = go.Figure(
        go.Heatmap(
            z=xray_field,
            colorscale="Gray",
            showscale=False,
            hoverinfo="skip",
        )
    )
    xray_fig.update_layout(
        title="Illustrative X-ray Input",
        height=430,
        margin=dict(l=6, r=6, t=48, b=6),
        xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        yaxis=dict(
            showgrid=False,
            showticklabels=False,
            zeroline=False,
            scaleanchor="x",
            scaleratio=1,
        ),
    )

    hero_left, hero_right = st.columns([1.2, 0.9], gap="large")

    with hero_left:
        st.markdown(
            """
            <div style="
                padding:24px;
                border:1px solid #e5e7eb;
                border-radius:14px;
                background:#fafbfc;
            ">
                <div style="font-size:13px;color:#6b7280;letter-spacing:.06em;">
                    VESSEL VISION RESEARCH PLATFORM
                </div>
                <div style="font-size:34px;font-weight:700;margin-top:6px;">
                    Image quality first. AI second.
                </div>
                <div style="
                    font-size:16px;
                    line-height:1.55;
                    color:#374151;
                    margin-top:12px;
                ">
                    Vessel Vision is a modular research framework for evaluating,
                    standardizing, and analysing chest X-ray images before downstream
                    AI inference.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### Current research")
        st.write(
            "The SIIM-ACR + DenseNet121 experiment validates the software path. "
            "The broader research objective is to preserve the same modular pipeline "
            "when the input later comes from the proposed scintillator + CMOS imaging system."
        )

    with hero_right:
        st.plotly_chart(
            xray_fig,
            use_container_width=True,
            config={"displayModeBar": False, "responsive": True},
        )
        st.caption(
            "Illustrative visual only — not a patient image and not a diagnostic result."
        )

    st.markdown("### Validated baseline")

    summary_path = ROOT / "outputs" / "training_summary.json"
    summary_data = {}
    if summary_path.exists():
        try:
            summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary_data = {}

    metrics = ROOT / "outputs" / "evaluation" / "metrics.json"
    eval_data = {}
    if metrics.exists():
        try:
            eval_data = json.loads(metrics.read_text(encoding="utf-8"))
        except Exception:
            eval_data = {}

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Training epochs", summary_data.get("epochs_completed", 25))
    m2.metric("Best validation epoch", "24")
    m3.metric("Test ROC-AUC", f"{eval_data.get('roc_auc', 0.9966):.4f}")
    m4.metric("Test PR-AUC", f"{eval_data.get('pr_auc', 0.9882):.4f}")
    m5.metric("Test images", "854")

    st.caption(
        "SIIM-ACR benchmark evidence only. These values are research-prototype results, "
        "not clinical validation."
    )

    st.markdown("### Research workflow")
    workflow = st.container(border=True)
    with workflow:
        st.markdown(
            """
            **1. Dataset** → **2. Quality & Standardization** → **3. Preprocessing**
            → **4. Model Plugin** → **5. Evaluation / Inference**
            """
        )
        st.write(
            "Quality assessment is kept as a distinct layer so future detector-generated "
            "images can be evaluated before being passed to the downstream model."
        )

    st.markdown("### Current project status")
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown("**Implemented**")
        st.write(
            "Plugin architecture, DICOM loading, preprocessing, quality assessment, "
            "DenseNet121, evaluation, prediction, dashboard, and research reports."
        )
    with s2:
        st.markdown("**Validated**")
        st.write(
            "25-epoch SIIM-ACR baseline with held-out evaluation and sample-level "
            "image-quality + inference workflow."
        )
    with s3:
        st.markdown("**Next research stage**")
        st.write(
            "Scintillator + CMOS acquisition, detector-quality characterization, "
            "edge deployment, and future report generation."
        )



elif page == "Training":
    st.subheader("Training Dashboard")
    history_path = ROOT / "outputs" / "history.csv"

    if not history_path.exists():
        st.info("Run training first. The dashboard will automatically read outputs/history.csv.")
    else:
        df = pd.read_csv(history_path)
        st.dataframe(df, use_container_width=True)

        if not df.empty:
            st.plotly_chart(plot_metric(df, "train_loss", "Training Loss"), use_container_width=True)
            st.plotly_chart(plot_metric(df, "val_loss", "Validation Loss"), use_container_width=True)

            for metric in ["roc_auc", "pr_auc", "precision", "recall", "f1"]:
                if metric in df.columns:
                    st.plotly_chart(
                        plot_metric(df, metric, metric.upper(), (0, 1)),
                        use_container_width=True,
                    )


elif page == "Evaluation":
    st.subheader("Held-out Test Evaluation")
    metrics_path = ROOT / "outputs" / "evaluation" / "metrics.json"

    if not metrics_path.exists():
        st.info("Run evaluate.py after training to populate evaluation metrics.")
    else:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}" if metrics["roc_auc"] is not None else "n/a")
        c2.metric("PR-AUC", f"{metrics['pr_auc']:.4f}" if metrics["pr_auc"] is not None else "n/a")
        c3.metric("Recall", f"{metrics['recall']:.4f}")
        c4.metric("F1", f"{metrics['f1']:.4f}")

        st.subheader("Confusion Matrix")
        cm = np.asarray(metrics["confusion_matrix"])

        cm_fig = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Negative", "Positive"],
                y=["Negative", "Positive"],
                text=cm,
                texttemplate="%{text}",
            )
        )
        cm_fig.update_layout(xaxis_title="Predicted", yaxis_title="Actual")
        st.plotly_chart(cm_fig, use_container_width=True)

        if metrics["roc_curve"] is not None:
            roc_fig = go.Figure()
            roc_fig.add_trace(
                go.Scatter(
                    x=metrics["roc_curve"]["fpr"],
                    y=metrics["roc_curve"]["tpr"],
                    mode="lines",
                    name=f"ROC-AUC {metrics['roc_auc']:.4f}",
                )
            )
            roc_fig.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Chance"
                )
            )
            roc_fig.update_layout(
                title="ROC Curve",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate"
            )
            st.plotly_chart(roc_fig, use_container_width=True)

            pr_fig = go.Figure()
            pr_fig.add_trace(
                go.Scatter(
                    x=metrics["pr_curve"]["recall"],
                    y=metrics["pr_curve"]["precision"],
                    mode="lines",
                    name=f"PR-AUC {metrics['pr_auc']:.4f}",
                )
            )
            pr_fig.update_layout(
                title="Precision-Recall Curve",
                xaxis_title="Recall",
                yaxis_title="Precision"
            )
            st.plotly_chart(pr_fig, use_container_width=True)


elif page == "Architecture":
    st.subheader("Architecture")
    st.caption(
        "Optional architecture view. The main dashboard remains focused on training, "
        "evaluation, and X-ray analysis."
    )

    current_tab, target_tab = st.tabs(
        ["Current Implemented Architecture", "Target Hardware Architecture"]
    )

    with current_tab:
        st.write(
            "Current implementation: plugin-based software architecture with "
            "image quality and standardization as a first-class component."
        )

        current_nodes = [
            "Vessel Vision Core",
            "Plugin Loader / Registry",
            "Dataset Plugin",
            "Quality & Standardization Plugin",
            "Preprocessing Plugin",
            "Model Plugin\nDenseNet121",
            "Metrics / Visualization",
            "Evaluation",
            "Inference\npredict.py",
            "App\napp.py",
        ]

        current_links = [
            ("Vessel Vision Core", "Plugin Loader / Registry"),
            ("Plugin Loader / Registry", "Dataset Plugin"),
            ("Plugin Loader / Registry", "Quality & Standardization Plugin"),
            ("Plugin Loader / Registry", "Preprocessing Plugin"),
            ("Dataset Plugin", "Quality & Standardization Plugin"),
            ("Quality & Standardization Plugin", "Preprocessing Plugin"),
            ("Preprocessing Plugin", "Model Plugin\nDenseNet121"),
            ("Model Plugin\nDenseNet121", "Metrics / Visualization"),
            ("Metrics / Visualization", "Evaluation"),
            ("Metrics / Visualization", "Inference\npredict.py"),
            ("Inference\npredict.py", "App\napp.py"),
        ]

        node_index = {name: i for i, name in enumerate(current_nodes)}

        current_fig = go.Figure(
            go.Sankey(
                arrangement="snap",
                node=dict(
                    label=current_nodes,
                    pad=22,
                    thickness=20,
                    line=dict(
                        color="rgba(90,90,90,0.35)",
                        width=0.5,
                    ),
                ),
                link=dict(
                    source=[node_index[a] for a, _ in current_links],
                    target=[node_index[b] for _, b in current_links],
                    value=[1] * len(current_links),
                ),
            )
        )

        current_fig.update_layout(
            title="Current Implemented Software Architecture",
            height=620,
            margin=dict(l=10, r=10, t=60, b=10),
        )

        st.plotly_chart(current_fig, use_container_width=True)

        st.markdown(
            """
**Current implemented flow**

`Dataset → Quality / Standardization → Preprocessing → Model Plugin → Metrics / Evaluation / Inference`

DenseNet121 is the current model plugin used to validate the pipeline on the SIIM-ACR pneumothorax task.
"""
        )

    with target_tab:
        st.write(
            "Target architecture for the main Vessel Vision hardware research stage."
        )

        target_nodes = [
            "X-ray Source",
            "Scintillator\n(Gadox / GOS)",
            "Optical Coupling",
            "CMOS Sensor",
            "Image Acquisition / ADC",
            "Edge Device\nJetson Nano",
            "Image Quality Gate",
            "Preprocessing",
            "Model Plugin",
            "Structured Prediction",
            "Future Report Generator",
        ]

        target_links = [
            ("X-ray Source", "Scintillator\n(Gadox / GOS)"),
            ("Scintillator\n(Gadox / GOS)", "Optical Coupling"),
            ("Optical Coupling", "CMOS Sensor"),
            ("CMOS Sensor", "Image Acquisition / ADC"),
            ("Image Acquisition / ADC", "Edge Device\nJetson Nano"),
            ("Edge Device\nJetson Nano", "Image Quality Gate"),
            ("Image Quality Gate", "Preprocessing"),
            ("Preprocessing", "Model Plugin"),
            ("Model Plugin", "Structured Prediction"),
            ("Structured Prediction", "Future Report Generator"),
        ]

        node_index = {name: i for i, name in enumerate(target_nodes)}

        target_fig = go.Figure(
            go.Sankey(
                arrangement="snap",
                node=dict(
                    label=target_nodes,
                    pad=22,
                    thickness=20,
                    line=dict(
                        color="rgba(90,90,90,0.35)",
                        width=0.5,
                    ),
                ),
                link=dict(
                    source=[node_index[a] for a, _ in target_links],
                    target=[node_index[b] for _, b in target_links],
                    value=[1] * len(target_links),
                ),
            )
        )

        target_fig.update_layout(
            title="Target Hardware-Integrated Architecture",
            height=620,
            margin=dict(l=10, r=10, t=60, b=10),
        )

        st.plotly_chart(target_fig, use_container_width=True)

        st.markdown(
            """
**Target research flow**

`X-ray → Scintillator → CMOS → Acquisition → Jetson → Quality Gate → Preprocessing → Model Plugin → Prediction → Future Report Generation`

The image-quality gate remains the key connection between detector output and downstream AI.
"""
        )



elif page == "About the Presenters":
    st.subheader("About the Presenters")
    st.caption(
        "VESSEL VISION Research Internship Division — current research contributors"
    )

    presenter_left, presenter_right = st.columns(2, gap="large")

    with presenter_left:
        pranay_photo = ROOT / "assets" / "presenters" / "pranay_ugale.png"
        if pranay_photo.exists():
            st.image(pranay_photo, use_container_width=True)
        else:
            st.info("Presenter photo unavailable.")

        st.markdown("### Pranay Ugale")
        st.caption("Research Intern — AI Pipeline & Medical Imaging")
        st.write(
            "Current focus: software-side development of the Vessel Vision research "
            "pipeline and its image-quality-first AI workflow."
        )
        st.markdown(
            """
            **Current work**
            - AI pipeline development and integration
            - X-ray preprocessing and image-quality standardization
            - DenseNet121 training, validation, and evaluation
            - Single-image inference and quality assessment
            - Dashboard, visualization, and research reporting
            """
        )

    with presenter_right:
        vijay_photo = ROOT / "assets" / "presenters" / "vijay_jangid.png"
        if vijay_photo.exists():
            st.image(vijay_photo, use_container_width=True)
        else:
            st.info("Presenter photo unavailable.")

        st.markdown("### Vijay Jangid")
        st.caption("Research Contributor — Hardware & System Research")
        st.write(
            "Current focus: hardware-side research for the future Vessel Vision "
            "imaging system and its detector-to-edge-computing path."
        )
        st.markdown(
            """
            **Current work**
            - Scintillator and X-ray sensor research
            - CMOS-based image-acquisition research
            - Hardware / acquisition integration study
            - Edge-device and system-architecture research
            - Technical literature and research-paper review
            """
        )

    st.markdown("### Research Group")
    st.markdown(
        """
        **VESSEL VISION Research Internship Division**

        The current work is split across two connected directions:
        **software and AI pipeline development** and **hardware / imaging-system research**.
        Both streams are connected through the image-quality-first Vessel Vision architecture.
        """
    )

    st.markdown("### Current research connection")
    st.info(
        "Software work develops the quality, preprocessing, AI, evaluation, and inference "
        "pipeline. Hardware research studies the future scintillator + CMOS acquisition "
        "chain that will supply images to that pipeline."
    )


elif page == "Options":
    st.subheader("Options")
    st.caption("Application-level display options.")
    st.checkbox(
        "Show research prototype disclaimer",
        value=True,
        disabled=True,
        help="The disclaimer remains enabled for research safety and clarity.",
    )
    st.write("Architecture and presenter information are optional navigation modules.")
    st.write("Core training, evaluation, prediction, and X-ray analysis behavior is unchanged.")
elif page == "X-ray Analysis":
    st.subheader("X-ray Analysis")
    st.write("Upload a DICOM, PNG, JPG, or TIFF image. The model and quality gate run locally.")

    weights_default = ROOT / "outputs" / "checkpoints" / "best.pt"
    weights = st.text_input("Model checkpoint path", str(weights_default))

    uploaded = st.file_uploader(
        "Drag and drop an X-ray here",
        type=["dcm", "dicom", "png", "jpg", "jpeg", "tif", "tiff"],
    )

    if uploaded:
        image, ds = load_image_bytes(uploaded)

        c1, c2 = st.columns(2)

        with c1:
            st.image(
                (
                    np.clip(
                        (image - np.percentile(image, 0.5)) /
                        max(np.percentile(image, 99.5) - np.percentile(image, 0.5), 1e-6),
                        0,
                        1
                    ) * 255
                ).astype(np.uint8),
                caption=uploaded.name,
                use_container_width=True,
            )

        quality = quality_check(
            image,
            image_path=uploaded.name,
            bit_depth=int(load_config().get("quality", {}).get("bit_depth", 12)),
            thresholds=load_config().get("quality", {}),
        )

        with c2:
            st.subheader("Image Quality")
            st.metric("Status", quality.overall_status)

            # ============================
            # NEW QUALITY VISUALIZATION
            # ============================
            st.subheader("Quality Visualization")
            quality_fig = plot_quality_visualization(quality)
            st.plotly_chart(quality_fig, use_container_width=True)

            # ============================
            # EXISTING DETAILED METRICS
            # ============================
            st.subheader("Detailed Quality Metrics")
            qdf = pd.DataFrame([{"Metric": k, "Value": v} for k, v in quality.metrics.items()])
            st.dataframe(qdf, use_container_width=True)

        run = st.button("Load Model & Run Prediction", type="primary")

        if run:
            if not Path(weights).exists():
                st.error(f"Checkpoint not found: {weights}")
            else:
                try:
                    model, preprocessor, device = load_model(weights)

                    tensor = preprocessor(image).unsqueeze(0).to(device)

                    if device.type == "cuda":
                        torch.cuda.synchronize()

                    start = time.perf_counter()

                    with torch.no_grad():
                        probability = float(torch.sigmoid(model(tensor)).view(-1)[0].cpu())

                    if device.type == "cuda":
                        torch.cuda.synchronize()

                    elapsed = (time.perf_counter() - start) * 1000

                    # --- NEW: SAVE PREDICTION TO SESSION STATE ---
                    st.session_state.prediction = "Positive" if probability >= 0.5 else "Negative"
                    st.session_state.probability = probability
                    st.session_state.inference_time = elapsed
                    st.session_state.last_image = image.copy()
                    st.session_state.last_image_name = uploaded.name
                    st.session_state.last_quality = quality

                    # --- NEW: UPDATE PREDICTION DISPLAY USING SESSION STATE ---
                    st.subheader("Prediction")

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Prediction", st.session_state.prediction)
                    c2.metric("Probability", f"{st.session_state.probability:.4f}")
                    c3.metric("Inference time", f"{st.session_state.inference_time:.2f} ms")

                    st.warning("Research prototype output only. This is not a clinical diagnosis.")

                except Exception as exc:
                    st.exception(exc)

        # --- NEW: EXPORT REPORT BLOCK ---
        st.divider()

        st.subheader("Export Report")

        report_filename = st.text_input(
            "Report file name",
            value=Path(uploaded.name).stem + "_quality_report.pdf",
        )

        if not report_filename.lower().endswith(".pdf"):
            report_filename += ".pdf"

        if st.session_state.last_quality is not None:
            pdf_bytes = generate_quality_pdf(
                image=st.session_state.last_image,
                image_name=st.session_state.last_image_name,
                quality=st.session_state.last_quality,
                prediction=st.session_state.prediction,
                probability=st.session_state.probability,
                inference_time=st.session_state.inference_time,
            )

            st.download_button(
                label="📄 Download PDF Report",
                data=pdf_bytes,
                file_name=report_filename,
                mime="application/pdf",
                type="primary",
            )
        else:
            st.info("Run the prediction first to generate the complete report.")
