"""
report_generator.py
-------------------
PDF assessment report generation using ReportLab.

All values written to the report come directly from the inference results
dict passed in. No values are fabricated or filled with defaults.
"""

from __future__ import annotations

import io
import logging
import uuid
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)


# ── ReportLab imports (optional guard) ────────────────────────────────────────
try:
    from reportlab.lib            import colors
    from reportlab.lib.pagesizes  import A4
    from reportlab.lib.styles     import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units      import cm, mm
    from reportlab.lib.enums      import TA_CENTER, TA_LEFT, TA_JUSTIFY
    from reportlab.platypus       import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        HRFlowable, KeepTogether,
    )
    from reportlab.platypus.flowables import HRFlowable
    # ── Color palette (matches dashboard theme) ───────────────────────────────
    _NAVY   = colors.HexColor("#1a2744")
    _BLUE   = colors.HexColor("#2563eb")
    _TEAL   = colors.HexColor("#0d9488")
    _GREEN  = colors.HexColor("#16a34a")
    _RED    = colors.HexColor("#dc2626")
    _AMBER  = colors.HexColor("#d97706")
    _MUTED  = colors.HexColor("#64748b")
    _BORDER = colors.HexColor("#e2e8f0")
    _BG     = colors.HexColor("#f8f9fc")
    _WHITE  = colors.white
    _REPORTLAB_OK = True
except ImportError:
    _REPORTLAB_OK = False
    # Placeholder sentinels so the module-level namespace is consistent.
    # These are never accessed when _REPORTLAB_OK is False.
    _NAVY = _BLUE = _TEAL = _GREEN = _RED = _AMBER = None
    _MUTED = _BORDER = _BG = _WHITE = None


def _sanitise(value: object, max_length: int = 500) -> str:
    """Convert value to a safe string for embedding in the PDF."""
    if value is None:
        return "Not available"
    text = str(value).strip()
    # Remove any characters that could be misinterpreted as ReportLab markup
    text = text.replace("<", "&lt;").replace(">", "&gt;").replace("&", "&amp;")
    return text[:max_length]


def generate_pdf_report(
    results: dict,
    image_filename:  Optional[str] = None,
    gait_filename:   Optional[str] = None,
    app_version:     str = "1.0.0",
) -> bytes:
    """
    Generate a PDF assessment report from inference results.

    Args:
        results: Dict with keys:
            p_img    (float | None)  - handwriting model probability
            p_gait   (float | None)  - gait model probability
            p_final  (float | None)  - final fused probability
            diagnosis (str)          - predicted class label
            confidence (float)       - abs(p_final - 0.5) * 2
            source   (str)           - 'Multimodal Fusion' | 'Handwriting Model Only' | ...
        image_filename:  Original uploaded image filename (no path)
        gait_filename:   Original uploaded gait filename (no path)
        app_version:     Version string for the software

    Returns:
        PDF bytes.

    Raises:
        ImportError: if ReportLab is not installed.
        ValueError:  if results dict is missing required keys.
        RuntimeError: on any other PDF generation failure.
    """
    if not _REPORTLAB_OK:
        raise ImportError(
            "ReportLab is not installed. "
            "Install it with: pip install reportlab"
        )

    # ── Validate inputs ───────────────────────────────────────────────────────
    required = {"p_final", "diagnosis", "confidence", "source"}
    missing  = required - set(results.keys())
    if missing:
        raise ValueError(
            f"Results dict is missing required keys: {missing}. "
            "Only pass actual inference outputs."
        )

    p_img      = results.get("p_img")
    p_gait     = results.get("p_gait")
    p_final    = results["p_final"]
    diagnosis  = results["diagnosis"]
    confidence = results["confidence"]
    source     = results["source"]

    # ── Assessment metadata ───────────────────────────────────────────────────
    assessment_id = str(uuid.uuid4())[:8].upper()
    timestamp     = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # ── Document setup ────────────────────────────────────────────────────────
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=2*cm,
        rightMargin=2*cm,
        topMargin=2.5*cm,
        bottomMargin=2.5*cm,
        title="Parkinson's Disease Assessment Report",
        author="NeuroDetect AI",
    )

    styles = getSampleStyleSheet()

    # ── Custom styles ─────────────────────────────────────────────────────────
    style_title = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=20,
        textColor=_NAVY,
        spaceAfter=4,
        fontName="Helvetica-Bold",
    )
    style_subtitle = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontSize=10,
        textColor=_MUTED,
        spaceAfter=12,
        fontName="Helvetica",
    )
    style_section = ParagraphStyle(
        "Section",
        parent=styles["Heading2"],
        fontSize=11,
        textColor=_NAVY,
        spaceBefore=16,
        spaceAfter=6,
        fontName="Helvetica-Bold",
        borderPad=4,
    )
    style_body = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#1e293b"),
        leading=14,
        fontName="Helvetica",
    )
    style_disclaimer = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontSize=8,
        textColor=colors.HexColor("#1e40af"),
        leading=13,
        fontName="Helvetica",
        backColor=colors.HexColor("#eff6ff"),
        borderColor=colors.HexColor("#bfdbfe"),
        borderWidth=1,
        borderPad=8,
        borderRadius=4,
    )
    style_label = ParagraphStyle(
        "Label",
        parent=styles["Normal"],
        fontSize=8,
        textColor=_MUTED,
        fontName="Helvetica-Oblique",
    )

    story = []

    # ════════════════════════════════════════════════════════════════════════
    # HEADER
    # ════════════════════════════════════════════════════════════════════════
    story.append(Paragraph("NeuroDetect AI", style_title))
    story.append(Paragraph(
        "Parkinson's Disease Detection — Assessment Report",
        style_subtitle,
    ))
    story.append(HRFlowable(
        width="100%", thickness=1,
        color=_BORDER, spaceAfter=12,
    ))

    # ── Assessment metadata table ─────────────────────────────────────────────
    meta_data = [
        ["Assessment ID",  _sanitise(assessment_id)],
        ["Date / Time",    _sanitise(timestamp)],
        ["Modalities",     _sanitise(source)],
        ["Software",       f"NeuroDetect AI v{_sanitise(app_version)}"],
    ]
    if image_filename:
        meta_data.append(["Handwriting file", _sanitise(image_filename)])
    if gait_filename:
        meta_data.append(["Gait file", _sanitise(gait_filename)])

    meta_table = Table(
        meta_data,
        colWidths=[4.5*cm, 12*cm],
        hAlign="LEFT",
    )
    meta_table.setStyle(TableStyle([
        ("FONTNAME",    (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE",    (0, 0), (-1, -1), 9),
        ("FONTNAME",    (0, 0), (0, -1),  "Helvetica-Bold"),
        ("TEXTCOLOR",   (0, 0), (0, -1),  _MUTED),
        ("TEXTCOLOR",   (1, 0), (1, -1),  colors.HexColor("#1e293b")),
        ("ROWBACKGROUNDS", (0,0), (-1,-1), [_WHITE, colors.HexColor("#f8f9fc")]),
        ("GRID",        (0, 0), (-1, -1), 0.5, _BORDER),
        ("TOPPADDING",  (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING",(0, 0), (-1, -1), 8),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 16))

    # ════════════════════════════════════════════════════════════════════════
    # FINAL RESULT
    # ════════════════════════════════════════════════════════════════════════
    story.append(Paragraph("Final Assessment Result", style_section))

    is_parkinson  = "parkinson" in diagnosis.lower()
    result_color  = _RED if is_parkinson else _GREEN
    result_bg     = colors.HexColor("#fef2f2") if is_parkinson else colors.HexColor("#f0fdf4")

    result_data = [
        ["Predicted Class",    _sanitise(diagnosis)],
        ["Final Probability",  f"{p_final * 100:.1f}%"],
        ["Model Confidence",   f"{confidence * 100:.1f}%"],
        ["Decision Source",    _sanitise(source)],
    ]

    result_table = Table(
        result_data,
        colWidths=[5*cm, 11.5*cm],
        hAlign="LEFT",
    )
    result_table.setStyle(TableStyle([
        ("FONTNAME",       (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE",       (0, 0), (-1, -1), 10),
        ("FONTNAME",       (0, 0), (0, -1),  "Helvetica-Bold"),
        ("TEXTCOLOR",      (0, 0), (0, -1),  _MUTED),
        ("TEXTCOLOR",      (1, 0), (1, -1),  colors.HexColor("#1e293b")),
        ("FONTSIZE",       (1, 0), (1, 0),   13),          # larger class name
        ("FONTNAME",       (1, 0), (1, 0),   "Helvetica-Bold"),
        ("TEXTCOLOR",      (1, 0), (1, 0),   result_color),
        ("BACKGROUND",     (0, 0), (-1, 0),  result_bg),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [_WHITE, colors.HexColor("#f8f9fc")]),
        ("GRID",           (0, 0), (-1, -1), 0.5, _BORDER),
        ("TOPPADDING",     (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING",  (0, 0), (-1, -1), 6),
        ("LEFTPADDING",    (0, 0), (-1, -1), 8),
        ("RIGHTPADDING",   (0, 0), (-1, -1), 8),
    ]))
    story.append(result_table)
    story.append(Spacer(1, 12))

    story.append(Paragraph(
        "Note: Model probability is not equivalent to a calibrated clinical risk. "
        "The decision boundary is set at 50% probability.",
        style_label,
    ))
    story.append(Spacer(1, 10))

    # ════════════════════════════════════════════════════════════════════════
    # MODALITY OUTPUTS
    # ════════════════════════════════════════════════════════════════════════
    story.append(Paragraph("Modality-Specific Outputs", style_section))

    modality_data = [
        ["Modality",            "Probability",             "Status"],
        ["Handwriting Model",
         f"{p_img*100:.1f}%"  if p_img  is not None else "Not provided",
         "✓ Available"        if p_img  is not None else "✗ Not used"],
        ["Gait Model",
         f"{p_gait*100:.1f}%" if p_gait is not None else "Not provided",
         "✓ Available"        if p_gait is not None else "✗ Not used"],
        ["Meta Fusion (LR)",
         f"{p_final*100:.1f}%" if (p_img is not None and p_gait is not None) else "Single-modality",
         "✓ Fusion"            if (p_img is not None and p_gait is not None) else "— Passthrough"],
    ]

    mod_table = Table(
        modality_data,
        colWidths=[6*cm, 4*cm, 6.5*cm],
        hAlign="LEFT",
    )
    mod_table.setStyle(TableStyle([
        ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, -1), 9),
        ("BACKGROUND",    (0, 0), (-1, 0),  _NAVY),
        ("TEXTCOLOR",     (0, 0), (-1, 0),  _WHITE),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [_WHITE, colors.HexColor("#f8f9fc")]),
        ("GRID",          (0, 0), (-1, -1), 0.5, _BORDER),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING",   (0, 0), (-1, -1), 8),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 8),
        ("ALIGN",         (1, 1), (1, -1),  "CENTER"),
    ]))
    story.append(mod_table)
    story.append(Spacer(1, 10))

    # Note on missing modalities
    notes = []
    if p_img  is None:
        notes.append("Handwriting data was not provided for this assessment.")
    if p_gait is None:
        notes.append("Gait data was not provided for this assessment.")
    if notes:
        story.append(Paragraph(
            " ".join(notes) +
            " Single-modality results use the individual model's raw sigmoid output "
            "without meta-fusion.",
            style_label,
        ))
        story.append(Spacer(1, 8))

    # ════════════════════════════════════════════════════════════════════════
    # SYSTEM ARCHITECTURE SUMMARY
    # ════════════════════════════════════════════════════════════════════════
    story.append(Paragraph("System Architecture Summary", style_section))

    arch_text = [
        "<b>Handwriting Analysis Module:</b> A ConvNeXtBase backbone (pre-trained on "
        "ImageNet, fine-tuned for this task) extracts spatial features from handwriting "
        "images resized to 224×224 pixels. The 7×7×1024 feature map is reshaped into a "
        "sequence of 49 tokens and passed through three Transformer blocks, each containing "
        "Multi-Head Attention (8 heads) and a feed-forward network with residual connections "
        "and LayerNorm. A sigmoid output layer produces a probability in [0, 1].",

        "<b>Gait Analysis Module:</b> Sequential gait sensor values (VGRF data) are "
        "z-normalised and padded/truncated to 1,024 samples. A 1D CNN with two convolutional "
        "layers (64 and 128 filters) extracts local temporal features. One Transformer block "
        "with Multi-Head Attention (4 heads) models longer-range dependencies. A sigmoid "
        "output layer produces a probability in [0, 1].",

        "<b>Multimodal Fusion:</b> When both modalities are available, a trained Logistic "
        "Regression meta-classifier receives the two scalar probabilities [p_img, p_gait] "
        "as its input feature vector. Its predict_proba output (class index 1) is used as "
        "the final fused probability. When only one modality is available, that modality's "
        "raw sigmoid probability is used directly.",
    ]

    for para in arch_text:
        story.append(Paragraph(para, style_body))
        story.append(Spacer(1, 6))

    story.append(Spacer(1, 6))

    # ════════════════════════════════════════════════════════════════════════
    # DISCLAIMER
    # ════════════════════════════════════════════════════════════════════════
    story.append(Paragraph("Clinical Disclaimer", style_section))

    disclaimer_text = (
        "<b>IMPORTANT:</b> This report has been generated by a research prototype and is "
        "intended for academic and research purposes only. It has not been validated for "
        "clinical use and does not constitute a medical diagnosis. The system is not a "
        "certified medical device. Probability scores produced by machine-learning models "
        "are not equivalent to clinically validated diagnostic risk estimates and should "
        "not be used as the sole basis for any medical decision. All outputs must be "
        "reviewed by a qualified healthcare professional before informing clinical care. "
        "Patient data must be handled in accordance with applicable data-protection "
        "regulations (e.g., HIPAA, GDPR). The authors accept no liability for decisions "
        "made on the basis of this report."
    )
    story.append(Paragraph(disclaimer_text, style_disclaimer))
    story.append(Spacer(1, 16))

    # ── Footer line ───────────────────────────────────────────────────────────
    story.append(HRFlowable(width="100%", thickness=0.5, color=_BORDER, spaceAfter=6))
    story.append(Paragraph(
        f"NeuroDetect AI v{_sanitise(app_version)} &nbsp;·&nbsp; "
        f"Assessment ID: {_sanitise(assessment_id)} &nbsp;·&nbsp; "
        f"Generated: {_sanitise(timestamp)}",
        ParagraphStyle(
            "Footer",
            parent=styles["Normal"],
            fontSize=7.5,
            textColor=_MUTED,
            alignment=TA_CENTER,
            fontName="Helvetica",
        ),
    ))

    # ── Build ─────────────────────────────────────────────────────────────────
    try:
        doc.build(story)
    except Exception as exc:
        logger.error("PDF build failed: %s", exc)
        raise RuntimeError(
            f"PDF generation failed during document build: {exc}"
        ) from exc

    return buf.getvalue()


def is_reportlab_available() -> bool:
    return _REPORTLAB_OK
