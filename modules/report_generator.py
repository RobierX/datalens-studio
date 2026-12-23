"""Professional PDF Analysis Report generator using ReportLab."""

from __future__ import annotations

import io
import os
from datetime import datetime
from typing import Any, Dict, List, Optional
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from modules.data_inspector import get_categorical_summary, get_dataset_overview, get_numerical_summary
from modules.visualization import export_chart_png, make_matplotlib_hbar_png
from utils.column_detection import classify_columns
from utils.helpers import format_number, truncate_label

PRIMARY = colors.HexColor("#1E40AF")
SECONDARY = colors.HexColor("#0EA5E9")
DARK = colors.HexColor("#0F172A")
SLATE = colors.HexColor("#475569")
LIGHT_BG = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD5E1")
SUCCESS = colors.HexColor("#059669")
DANGER = colors.HexColor("#DC2626")


def _safe_p(text: Any, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(str(text)).replace("\n", "<br/>"), style)


def _df_to_rl_table(
    df: pd.DataFrame,
    max_rows: int = 15,
    max_cols: int = 7,
    col_widths: Optional[List[float]] = None,
    font_size: float = 7.5,
) -> Table:
    """Convert a DataFrame into a styled ReportLab Table."""
    view = df.iloc[:max_rows, :max_cols].copy()
    hdr = [str(c) for c in view.columns]
    data = [hdr]
    for _, row in view.iterrows():
        data.append([truncate_label(str(v) if pd.notna(v) else "—", 34) for v in row.values])

    usable_w = A4[0] - 3.2 * cm
    if col_widths is None:
        n_c = max(len(hdr), 1)
        col_widths = [usable_w / n_c] * n_c

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), font_size),
                ("FONTSIZE", (0, 1), (-1, -1), font_size - 0.5),
                ("TEXTCOLOR", (0, 1), (-1, -1), DARK),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ]
        )
    )
    return tbl


def _add_header_footer(canvas, doc):
    canvas.saveState()
    w, h = A4
    # Subtle top bar on inner pages
    if doc.page > 1:
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.5)
        canvas.line(1.6 * cm, h - 1.2 * cm, w - 1.6 * cm, h - 1.2 * cm)
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(SLATE)
        canvas.drawString(1.6 * cm, h - 1.0 * cm, "DataLens Studio — Automated Data Analysis Report")
        canvas.drawRightString(w - 1.6 * cm, h - 1.0 * cm, datetime.now().strftime("%Y-%m-%d"))
    # Footer
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(SLATE)
    canvas.drawString(1.6 * cm, 1.0 * cm, "Generated dynamically from uploaded dataset")
    canvas.drawRightString(w - 1.6 * cm, 1.0 * cm, f"Page {doc.page}")
    canvas.restoreState()


def generate_pdf_report(
    df: pd.DataFrame,
    dataset_name: str,
    quality_report: Dict[str, Any],
    cleaning_log: Optional[List[Dict[str, Any]]] = None,
    qa_results: Optional[List[Dict[str, Any]]] = None,
    top_insights: Optional[List[Dict[str, str]]] = None,
    active_version: str = "Original",
    logo_path: str = "assets/logo.png",
) -> bytes:
    """Build a polished multi-section PDF analysis report and return raw PDF bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.6 * cm,
        title=f"DataLens Analysis Report - {dataset_name}",
    )
    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("TitleCustom", parent=styles["Title"], fontSize=24, textColor=DARK, alignment=TA_LEFT, spaceAfter=6)
    sub_st = ParagraphStyle("SubCustom", parent=styles["Normal"], fontSize=11, textColor=SLATE, spaceAfter=14)
    h1_st = ParagraphStyle("H1Custom", parent=styles["Heading1"], fontSize=14, textColor=PRIMARY, spaceBefore=12, spaceAfter=6)
    h2_st = ParagraphStyle("H2Custom", parent=styles["Heading2"], fontSize=10.5, textColor=DARK, spaceBefore=8, spaceAfter=4)
    body_st = ParagraphStyle("BodyCustom", parent=styles["Normal"], fontSize=8.8, textColor=DARK, leading=12.5, spaceAfter=4)
    small_st = ParagraphStyle("SmallCustom", parent=styles["Normal"], fontSize=7.8, textColor=SLATE, leading=10.5)

    story: List[Any] = []
    overview = get_dataset_overview(df)
    usable_w = A4[0] - 3.2 * cm

    # ===================== COVER / EXECUTIVE HEADER =====================
    if os.path.exists(logo_path):
        img = Image(logo_path, width=1.6 * cm, height=1.6 * cm)
        hdr_tbl = Table([[img, _safe_p("DataLens Studio", ParagraphStyle("Brand", fontSize=22, fontName="Helvetica-Bold", textColor=PRIMARY))]], colWidths=[2.1 * cm, usable_w - 2.1 * cm])
        hdr_tbl.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
        story.append(hdr_tbl)
    else:
        story.append(_safe_p("DataLens Studio", title_st))

    story.append(Spacer(1, 0.8 * cm))
    story.append(_safe_p("Automated Data Analysis & Visualization Report", title_st))
    story.append(_safe_p(f"Dataset: {dataset_name}   |   Version: {active_version}   |   Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", sub_st))

    # Colored accent rule
    rule = Table([[""]], colWidths=[usable_w], rowHeights=[3])
    rule.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), PRIMARY)]))
    story.append(rule)
    story.append(Spacer(1, 0.6 * cm))

    # KPI Summary Cards
    kpi_data = [
        ["TOTAL ROWS", "TOTAL COLUMNS", "DATA QUALITY SCORE", "MISSING CELLS"],
        [f"{overview['rows']:,}", f"{overview['columns']:,}", f"{quality_report['score']:.1f} / 100", f"{overview['missing_pct']:.1f}%"],
        ["NUMERICAL COLS", "CATEGORICAL COLS", "EXACT DUPLICATES", "MEMORY USAGE"],
        [f"{overview['numerical_count']}", f"{overview['categorical_count']}", f"{overview['duplicate_rows']:,}", overview["memory_formatted"]],
    ]
    kpi_tbl = Table(kpi_data, colWidths=[usable_w / 4] * 4)
    kpi_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), LIGHT_BG),
                ("BACKGROUND", (0, 2), (-1, 2), LIGHT_BG),
                ("TEXTCOLOR", (0, 0), (-1, 0), SLATE),
                ("TEXTCOLOR", (0, 2), (-1, 2), SLATE),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 2), (-1, 2), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 7.5),
                ("FONTSIZE", (0, 2), (-1, 2), 7.5),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTNAME", (0, 3), (-1, 3), "Helvetica-Bold"),
                ("FONTSIZE", (0, 1), (-1, 1), 15),
                ("FONTSIZE", (0, 3), (-1, 3), 13),
                ("TEXTCOLOR", (0, 1), (-1, 1), PRIMARY),
                ("TEXTCOLOR", (0, 3), (-1, 3), DARK),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOX", (0, 0), (-1, -1), 0.75, BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(kpi_tbl)
    story.append(Spacer(1, 0.7 * cm))

    # Executive Summary / Top 3 Insights
    if top_insights:
        story.append(_safe_p("Executive Summary — Three Key Insights", h1_st))
        for ins in top_insights[:3]:
            story.append(Paragraph(f"<b>{escape(ins['title'])}</b>: {escape(ins['detail'])}", body_st))
            story.append(Spacer(1, 0.15 * cm))

    # Data Cleaning Audit Log
    story.append(_safe_p("Data Cleaning Operations Performed", h1_st))
    if cleaning_log:
        cl_df = pd.DataFrame(cleaning_log)[["operation", "columns", "values_or_rows_affected", "details"]]
        cl_df.columns = ["Operation", "Columns", "Affected", "Details"]
        story.append(_df_to_rl_table(cl_df, max_rows=20, col_widths=[3.8 * cm, 3.2 * cm, 1.8 * cm, usable_w - 8.8 * cm]))
    else:
        story.append(_safe_p("No destructive cleaning operations were applied to the reported dataset version.", body_st))

    story.append(PageBreak())

    # ===================== DATA QUALITY REPORT =====================
    story.append(_safe_p("1. Automatic Data Quality Report", h1_st))
    story.append(Paragraph(
        f"Overall Data Quality Score: <b>{quality_report['score']:.1f} / 100 — {escape(quality_report['grade'])}</b>",
        body_st,
    ))
    story.append(Spacer(1, 0.2 * cm))
    story.append(_df_to_rl_table(quality_report["score_breakdown"], max_rows=10, col_widths=[4.2 * cm, 1.6 * cm, 1.8 * cm, usable_w - 7.6 * cm]))
    story.append(Spacer(1, 0.35 * cm))

    story.append(_safe_p("Key Quality Findings", h2_st))
    for item in quality_report["issues_summary"]:
        story.append(Paragraph(f"• {escape(item)}", body_st))

    miss_df = quality_report["missing_df"]
    if not miss_df.empty:
        story.append(Spacer(1, 0.3 * cm))
        story.append(_safe_p("Missing Values Breakdown (Top 15)", h2_st))
        try:
            top_m = miss_df.head(12)
            png = make_matplotlib_hbar_png(
                top_m["Column"].tolist(),
                top_m["Missing %"].tolist(),
                "Missing Value Percentage by Column (Top 12)",
                "Missing %",
                color="#DC2626",
            )
            story.append(Image(io.BytesIO(png), width=usable_w * 0.95, height=usable_w * 0.45))
        except Exception:
            pass
        story.append(Spacer(1, 0.2 * cm))
        story.append(_df_to_rl_table(miss_df, max_rows=15))

    inv_df = quality_report["invalid_df"]
    if not inv_df.empty:
        story.append(Spacer(1, 0.3 * cm))
        story.append(_safe_p("Invalid / Implausible Value Checks", h2_st))
        story.append(_df_to_rl_table(inv_df, max_rows=12))

    # ===================== DESCRIPTIVE STATISTICS =====================
    story.append(PageBreak())
    story.append(_safe_p("2. Descriptive Statistics & EDA Summary", h1_st))
    num_sum = get_numerical_summary(df)
    if not num_sum.empty:
        story.append(_safe_p("Numerical Columns Summary", h2_st))
        keep_n = ["Column", "Valid Count", "Mean", "Median", "Std Dev", "Min", "Max"]
        story.append(_df_to_rl_table(num_sum[[c for c in keep_n if c in num_sum.columns]], max_rows=18, font_size=7.0))
        story.append(Spacer(1, 0.35 * cm))

        # Correlation heatmap if >=2 numeric columns
        if len(num_sum) >= 2:
            try:
                hm_cols = num_sum["Column"].tolist()[:10]
                png_hm = export_chart_png(df, "Correlation Heatmap", corr_cols=hm_cols, corr_method="spearman", title="Spearman Correlation Heatmap")
                story.append(Image(io.BytesIO(png_hm), width=usable_w * 0.85, height=usable_w * 0.48))
                story.append(Spacer(1, 0.3 * cm))
            except Exception:
                pass

    cat_sum = get_categorical_summary(df)
    if not cat_sum.empty:
        story.append(_safe_p("Categorical & Multi-Select Columns Summary", h2_st))
        keep_c = ["Column", "Type", "Valid Count", "Unique", "Most Frequent", "Top %"]
        story.append(_df_to_rl_table(cat_sum[[c for c in keep_c if c in cat_sum.columns]], max_rows=18, font_size=7.0))

    # Visual highlight chart for first non-ID categorical column
    prof = classify_columns(df)
    first_cats = [c for c, i in prof.items() if i["group"] == "categorical" and 2 <= i["n_unique"] <= 50][:2]
    for fc in first_cats:
        try:
            png_c = export_chart_png(df, "Bar Chart", x_col=fc, top_n=10, title=f"Top Values in {fc}")
            story.append(Spacer(1, 0.25 * cm))
            story.append(Image(io.BytesIO(png_c), width=usable_w * 0.88, height=usable_w * 0.44))
        except Exception:
            pass

    # ===================== 22 ANALYTICAL QUESTIONS =====================
    if qa_results:
        story.append(PageBreak())
        story.append(_safe_p("3. Analytical Questions & Calculated Answers (Q1–Q22)", h1_st))
        story.append(_safe_p("All answers below are calculated directly from the active uploaded dataset using Pandas.", small_st))
        story.append(Spacer(1, 0.2 * cm))
        for res in qa_results:
            status_color = "#059669" if res["status"] == "answered" else ("#D97706" if res["status"] == "partial" else "#64748B")
            story.append(
                Paragraph(
                    f"<b><font color='#1E40AF'>{escape(res['id'])}</font> ({escape(res['area'])})</b> "
                    f"— <font color='{status_color}'>[{escape(res['status'].upper())}]</font><br/>"
                    f"<b>{escape(res['question'])}</b>",
                    body_st,
                )
            )
            if res.get("metrics"):
                m_str = "  |  ".join(f"<b>{escape(k)}</b>: {escape(v)}" for k, v in res["metrics"])
                story.append(Paragraph(m_str, small_st))
            clean_expl = str(res.get("explanation", "")).replace("**", "")
            story.append(_safe_p(clean_expl, small_st))
            story.append(Spacer(1, 0.22 * cm))

    doc.build(story, onFirstPage=_add_header_footer, onLaterPages=_add_header_footer)
    buf.seek(0)
    return buf.getvalue()
