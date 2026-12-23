"""
DataLens Studio — Dynamic Automated Data Analysis & Visualization Platform.

Built strictly with Streamlit, Pandas, NumPy, Plotly, Scikit-learn, SciPy,
Matplotlib/Seaborn, OpenPyXL, and ReportLab.
"""

from __future__ import annotations

import io
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules.analytical_questions import answer_all_questions
from modules.data_cleaning import (
    apply_outlier_treatment,
    convert_column_type,
    drop_invalid_numeric_entries,
    handle_missing_values,
    inspect_iqr_outliers,
    remove_duplicates,
    replace_unspecified_with_nan,
    standardize_text_columns,
)
from modules.data_inspector import (
    apply_dynamic_filters,
    get_categorical_summary,
    get_column_metadata_table,
    get_dataset_overview,
    get_numerical_summary,
    get_value_distribution,
)
from modules.data_loader import (
    find_local_sample_dataset,
    generate_demo_retail_dataset,
    get_excel_sheet_names,
    load_dataset,
)
from modules.data_quality import generate_quality_report
from modules.eda import (
    analyze_cat_vs_cat,
    analyze_num_vs_cat,
    categorical_column_stats,
    compute_correlation_matrix,
    compute_groupby_analysis,
    numerical_column_stats,
)
from modules.insights_generator import generate_dynamic_insights, generate_top_three_insights
from modules.preprocessing import apply_preprocessing_pipeline
from modules.report_generator import generate_pdf_report
from modules.visualization import (
    _apply_plotly_theme,
    build_chart,
    export_chart_png,
    export_plotly_html,
    suggest_charts,
)
from utils.column_detection import (
    SEMANTIC_PATTERNS,
    auto_map_semantic_columns,
    classify_columns,
    get_columns_by_group,
)
from utils.helpers import (
    CHART_COLORS,
    PALETTE,
    format_bytes,
    format_number,
    format_pct,
    multiselect_counts,
    safe_df_for_display,
    safe_numeric_series,
    truncate_label,
)

# ---------------------------------------------------------------------------
# PAGE CONFIG & THEME STYLING
# ---------------------------------------------------------------------------
LOGO_PATH = os.path.join("assets", "logo.png")

st.set_page_config(
    page_title="DataLens Studio — Automated Data Analysis Platform",
    page_icon=LOGO_PATH if os.path.exists(LOGO_PATH) else "📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.main .block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1420px;
}

/* Sleek Dark Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%);
    color: #F8FAFC;
    border-right: 1px solid #1E293B;
}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #E2E8F0 !important;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] label {
    padding: 0.42rem 0.65rem;
    border-radius: 8px;
    margin-bottom: 2px;
    transition: all 0.15s ease;
    font-size: 0.90rem;
    font-weight: 500;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] label:hover {
    background: rgba(59, 130, 246, 0.18);
}

/* Sidebar file uploader */
section[data-testid="stSidebar"] [data-testid="stFileUploader"] section {
    background: rgba(255, 255, 255, 0.06);
    border: 1px dashed rgba(148, 163, 184, 0.55);
    border-radius: 10px;
}
section[data-testid="stSidebar"] [data-testid="stFileUploader"] small,
section[data-testid="stSidebar"] [data-testid="stFileUploader"] span {
    color: #CBD5E1 !important;
}

/* Sidebar buttons */
section[data-testid="stSidebar"] .stButton > button {
    background: rgba(37, 99, 235, 0.25);
    color: #F8FAFC;
    border: 1px solid rgba(96, 165, 250, 0.4);
    border-radius: 8px;
    font-weight: 500;
    transition: all 0.15s ease;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(37, 99, 235, 0.5);
    border-color: #60A5FA;
}

/* Hero Banner */
.hero-banner {
    background: linear-gradient(125deg, #0F172A 0%, #1E3A8A 55%, #0284C7 100%);
    color: #FFFFFF;
    padding: 2.2rem 2.4rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.18);
}
.hero-banner h1 {
    color: #FFFFFF !important;
    font-size: 2.05rem;
    font-weight: 800;
    margin: 0 0 0.5rem 0;
    letter-spacing: -0.02em;
}
.hero-banner p {
    color: #E0F2FE;
    font-size: 1.02rem;
    margin: 0;
    max-width: 780px;
    line-height: 1.55;
}

/* Page Header */
.page-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    border-bottom: 1px solid #E2E8F0;
    padding-bottom: 0.75rem;
    margin-bottom: 1.25rem;
}
.page-title {
    font-size: 1.65rem;
    font-weight: 800;
    color: #0F172A;
    letter-spacing: -0.02em;
    margin: 0;
}
.page-subtitle {
    font-size: 0.92rem;
    color: #64748B;
    margin: 0.2rem 0 0 0;
}
.status-pill {
    display: inline-block;
    padding: 0.28rem 0.72rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}
.pill-orig { background: #DBEAFE; color: #1E40AF; }
.pill-clean { background: #D1FAE5; color: #065F46; }
.pill-prep { background: #EDE9FE; color: #5B21B6; }

/* KPI Card */
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 3.5px solid var(--accent, #2563EB);
    border-radius: 12px;
    padding: 1.05rem 1.15rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    height: 100%;
    transition: transform 0.12s ease, box-shadow 0.12s ease;
}
.kpi-card:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 14px -4px rgba(15, 23, 42, 0.09);
}
.kpi-label {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748B;
    margin-bottom: 0.3rem;
}
.kpi-value {
    font-size: 1.62rem;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.15;
    letter-spacing: -0.02em;
}
.kpi-sub {
    font-size: 0.78rem;
    color: #64748B;
    margin-top: 0.25rem;
}

/* Insight Card */
.insight-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #2563EB;
    border-radius: 10px;
    padding: 0.95rem 1.1rem;
    margin-bottom: 0.7rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.insight-cat {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #2563EB;
    margin-bottom: 0.15rem;
}
.insight-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 0.2rem;
}
.insight-body {
    font-size: 0.85rem;
    color: #475569;
    line-height: 1.48;
}

/* Feature Card (Welcome Screen) */
.feature-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.15rem;
    height: 100%;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.feature-card h4 {
    color: #0F172A;
    font-size: 0.98rem;
    font-weight: 700;
    margin: 0.35rem 0 0.35rem 0;
}
.feature-card p {
    color: #64748B;
    font-size: 0.84rem;
    margin: 0;
    line-height: 1.48;
}

/* Sidebar info box */
.sb-dataset-box {
    background: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 10px;
    padding: 0.72rem 0.85rem;
    margin: 0.6rem 0 0.9rem 0;
    font-size: 0.8rem;
    color: #E2E8F0;
}
.sb-dataset-box strong {
    color: #FFFFFF;
}

/* Section Card */
.section-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.1rem 1.25rem;
    margin-bottom: 1rem;
}

/* Question Badges */
.q-badge-ok { background:#D1FAE5; color:#065F46; padding:2px 9px; border-radius:999px; font-size:0.72rem; font-weight:700; }
.q-badge-partial { background:#FEF3C7; color:#92400E; padding:2px 9px; border-radius:999px; font-size:0.72rem; font-weight:700; }
.q-badge-na { background:#F1F5F9; color:#475569; padding:2px 9px; border-radius:999px; font-size:0.72rem; font-weight:700; }

/* Input text visibility fix (matches dark #0F172A secondaryBackgroundColor inputs) */
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stNumberInput"] input,
[data-testid="stDateInput"] input,
[data-testid="stTimeInput"] input,
[data-testid="stChatInput"] textarea,
[data-testid="stSelectbox"] input,
[data-testid="stMultiSelect"] input,
[data-testid="stSelectbox"] [data-baseweb="select"] > div > div > div,
[data-testid="stSelectbox"] [data-baseweb="select"] > div > div > span,
[data-testid="stMultiSelect"] [data-baseweb="select"] input {
    color: #F8FAFC !important;
    -webkit-text-fill-color: #F8FAFC !important;
    caret-color: #F8FAFC !important;
}

/* Distinguish placeholders from entered text */
[data-testid="stTextInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder,
[data-testid="stNumberInput"] input::placeholder,
[data-testid="stDateInput"] input::placeholder,
[data-testid="stTimeInput"] input::placeholder,
[data-testid="stChatInput"] textarea::placeholder,
[data-testid="stSelectbox"] input::placeholder,
[data-testid="stMultiSelect"] input::placeholder {
    color: #94A3B8 !important;
    -webkit-text-fill-color: #94A3B8 !important;
    opacity: 1 !important;
}

/* Ensure selectbox placeholder text differs from selected value */
[data-testid="stSelectbox"] [data-baseweb="select"] [aria-selected="false"] {
    color: #94A3B8 !important;
}

/* Keep icons and number stepper buttons inside dark input controls legible */
[data-testid="stNumberInput"] button,
[data-testid="stNumberInput"] button svg,
[data-testid="stSelectbox"] [data-baseweb="select"] svg,
[data-testid="stMultiSelect"] [data-baseweb="select"] svg,
[data-testid="stDateInput"] [data-baseweb="input"] svg,
[data-testid="stTimeInput"] [data-baseweb="input"] svg,
[data-testid="stTextInput"] [data-baseweb="input"] button svg {
    color: #CBD5E1 !important;
    fill: #CBD5E1 !important;
}

/* Disabled input text remains readable yet muted */
[data-testid="stTextInput"] input:disabled,
[data-testid="stTextArea"] textarea:disabled,
[data-testid="stNumberInput"] input:disabled,
[data-testid="stDateInput"] input:disabled,
[data-testid="stTimeInput"] input:disabled {
    color: #64748B !important;
    -webkit-text-fill-color: #64748B !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# SESSION STATE INITIALIZATION
# ---------------------------------------------------------------------------
def _init_state():
    defaults = {
        "original_df": None,
        "cleaned_df": None,
        "preprocessed_df": None,
        "dataset_meta": {},
        "active_view": "Original",
        "cleaning_log": [],
        "prep_explanations": [],
        "prep_warnings": [],
        "prep_metadata": {},
        "saved_charts": [],
        "custom_col_mapping": None,
        "last_upload_token": None,
        "qa_cache_sig": None,
        "qa_cache": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


def _register_dataset(df: pd.DataFrame, meta: Dict[str, Any]):
    """Load a new dataset cleanly and reset downstream derived states."""
    st.session_state.original_df = df.copy()
    st.session_state.cleaned_df = df.copy()
    st.session_state.preprocessed_df = None
    st.session_state.dataset_meta = meta
    st.session_state.active_view = "Original"
    st.session_state.cleaning_log = []
    st.session_state.prep_explanations = []
    st.session_state.prep_warnings = []
    st.session_state.prep_metadata = {}
    st.session_state.saved_charts = []
    st.session_state.custom_col_mapping = auto_map_semantic_columns(df)
    st.session_state.qa_cache_sig = None
    st.session_state.qa_cache = None


def _get_active_df() -> Optional[pd.DataFrame]:
    if st.session_state.original_df is None:
        return None
    if st.session_state.active_view == "Cleaned" and st.session_state.cleaned_df is not None:
        return st.session_state.cleaned_df
    return st.session_state.original_df


def _render_kpi(label: str, value: str, sub: str = "", accent: str = "#2563EB"):
    st.markdown(
        f"""
        <div class="kpi-card" style="--accent: {accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_page_header(title: str, subtitle: str):
    view = st.session_state.active_view
    pill_cls = "pill-clean" if view == "Cleaned" else "pill-orig"
    fname = st.session_state.dataset_meta.get("filename", "")
    badge = f'<span class="status-pill {pill_cls}">Active: {view} Dataset ({fname})</span>' if fname else ""
    st.markdown(
        f"""
        <div class="page-header">
            <div>
                <h1 class="page-title">{title}</h1>
                <p class="page-subtitle">{subtitle}</p>
            </div>
            <div>{badge}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _cached_profile(df: pd.DataFrame) -> Dict[str, dict]:
    """Compute column profile keyed cheaply on dataset identity/shape/log."""
    return classify_columns(df)


def _df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def _df_to_excel_bytes(
    df: pd.DataFrame,
    sheet_name: str = "Data",
    overview_df: Optional[pd.DataFrame] = None,
    log_df: Optional[pd.DataFrame] = None,
) -> bytes:
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name[:31])
        if overview_df is not None and not overview_df.empty:
            overview_df.to_excel(writer, index=False, sheet_name="Overview")
        if log_df is not None and not log_df.empty:
            log_df.to_excel(writer, index=False, sheet_name="Cleaning Log")
    bio.seek(0)
    return bio.getvalue()


# ---------------------------------------------------------------------------
# SIDEBAR NAVIGATION & DATASET UPLOAD
# ---------------------------------------------------------------------------
NAV_ITEMS = [
    "🏠 Dashboard",
    "🛡️ Data Quality Report",
    "🔍 Data Explorer",
    "🧹 Data Cleaning",
    "📊 Exploratory Data Analysis",
    "📈 Visualization Studio",
    "⚙️ Data Preprocessing",
    "❓ Analysis Questions & Insights",
    "📥 Export & Download",
]

with st.sidebar:
    c_logo, c_brand = st.columns([1, 3.2])
    with c_logo:
        if os.path.exists(LOGO_PATH):
            st.image(LOGO_PATH, width=48)
    with c_brand:
        st.markdown(
            "<div style='padding-top:2px;'><span style='font-size:1.18rem;font-weight:800;color:#FFFFFF;'>DataLens Studio</span><br>"
            "<span style='font-size:0.72rem;color:#93C5FD;letter-spacing:0.04em;'>AUTO ANALYTICS PLATFORM</span></div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### 📂 Dataset Source")
    uploaded = st.file_uploader(
        "Upload CSV or Excel (.xlsx, .xls)",
        type=["csv", "xlsx", "xls"],
        key="main_file_uploader",
        help="Upload any tabular CSV or Excel file. No code changes required.",
    )

    if uploaded is not None:
        sheet_choice = None
        if uploaded.name.lower().endswith((".xlsx", ".xls")):
            sheets, sh_err = get_excel_sheet_names(uploaded, uploaded.name)
            if sh_err:
                st.error(sh_err)
            elif len(sheets) > 1:
                sheet_choice = st.selectbox("Select Excel sheet", sheets, key="excel_sheet_sel")
            elif sheets:
                sheet_choice = sheets[0]

        token = f"{uploaded.name}:{uploaded.size}:{sheet_choice}"
        if st.session_state.last_upload_token != token:
            with st.spinner("Loading and profiling dataset..."):
                df_loaded, meta, err = load_dataset(uploaded, uploaded.name, sheet_name=sheet_choice)
            if err:
                st.error(err)
            elif df_loaded is not None:
                _register_dataset(df_loaded, meta)
                st.session_state.last_upload_token = token
                st.success(f"Loaded {uploaded.name}")

    sample_path = find_local_sample_dataset(".")
    if sample_path:
        if st.button("Load Stack Overflow 2026 Sample", width="stretch", key="btn_load_so"):
            with st.spinner("Loading Stack Overflow Developer Survey 2026..."):
                df_so, meta_so, err_so = load_dataset(sample_path, os.path.basename(sample_path))
            if err_so:
                st.error(err_so)
            elif df_so is not None:
                _register_dataset(df_so, meta_so)
                st.session_state.last_upload_token = f"LOCAL:{sample_path}"
                st.rerun()

    if st.button("Load Demo Retail Dataset", width="stretch", key="btn_load_demo"):
        df_demo = generate_demo_retail_dataset()
        _register_dataset(
            df_demo,
            {
                "filename": "Demo_Retail_Orders_2025_2026.csv",
                "file_type": "Synthetic CSV",
                "file_size_bytes": int(df_demo.memory_usage(deep=True).sum()),
                "rename_notes": [],
                "warning": None,
                "original_shape": df_demo.shape,
            },
        )
        st.session_state.last_upload_token = "DEMO:RETAIL"
        st.rerun()

    if st.session_state.original_df is not None:
        meta = st.session_state.dataset_meta
        cur_df = _get_active_df()
        st.markdown(
            f"""
            <div class="sb-dataset-box">
                <strong>📄 {truncate_label(meta.get('filename', 'Dataset'), 28)}</strong><br>
                Rows: <strong>{cur_df.shape[0]:,}</strong> &nbsp;|&nbsp; Cols: <strong>{cur_df.shape[1]:,}</strong><br>
                Cleaning Steps: <strong>{len(st.session_state.cleaning_log)}</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.radio(
            "Active Dataset Version",
            ["Original", "Cleaned"],
            index=0 if st.session_state.active_view == "Original" else 1,
            horizontal=True,
            key="active_view_radio",
            on_change=lambda: st.session_state.update({"active_view": st.session_state.active_view_radio}),
            help="Original is never modified automatically. Switch to Cleaned to analyze your cleaned copy across all sections.",
        )

    st.markdown("---")
    st.markdown("### 🧭 Navigation")
    page = st.radio("Go to", NAV_ITEMS, label_visibility="collapsed", key="nav_radio")

    if st.session_state.original_df is not None:
        st.markdown("---")
        st.caption(
            f"Memory: {format_bytes(float(_get_active_df().memory_usage(deep=True).sum()))}  •  "
            f"Saved Charts: {len(st.session_state.saved_charts)}"
        )

# ---------------------------------------------------------------------------
# WELCOME SCREEN (NO DATASET LOADED YET)
# ---------------------------------------------------------------------------
if st.session_state.original_df is None:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>DataLens Studio</h1>
            <p>
                A dynamic, automated data analysis, quality auditing, cleaning, exploratory analytics,
                Scikit-learn preprocessing, and interactive visualization platform. Upload any CSV or Excel
                dataset from the sidebar — zero code modifications required.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            '<div class="feature-card"><div style="font-size:1.5rem;">🤖</div>'
            '<h4>Dynamic Profiling</h4>'
            '<p>Auto-detects numeric, text-numeric, categorical, datetime, boolean, multi-select, and ID columns on any file.</p></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="feature-card"><div style="font-size:1.5rem;">🛡️</div>'
            '<h4>Quality & Cleaning</h4>'
            '<p>Scores data quality (0–100), flags duplicates, formatting flaws, invalid values, and IQR outliers non-destructively.</p></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="feature-card"><div style="font-size:1.5rem;">📈</div>'
            '<h4>Interactive Visuals</h4>'
            '<p>7 Plotly chart types with smart type-based suggestions, custom labels, grouping, filters, PNG & HTML export.</p></div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            '<div class="feature-card"><div style="font-size:1.5rem;">❓</div>'
            '<h4>22 Q&A + PDF Reports</h4>'
            '<p>Answers all 22 survey analytical questions live with Pandas and compiles executive ReportLab PDF reports.</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.info("👈 Upload a **CSV / Excel** file in the sidebar, or click **Load Stack Overflow 2026 Sample** / **Load Demo Retail Dataset** to start immediately.")
    st.stop()

# ---------------------------------------------------------------------------
# LOAD ACTIVE DATASET CONTEXT
# ---------------------------------------------------------------------------
df = _get_active_df()
meta = st.session_state.dataset_meta
if meta.get("warning"):
    st.warning(meta["warning"])
if meta.get("rename_notes"):
    with st.expander("Column name sanitization notes"):
        for n in meta["rename_notes"]:
            st.write(f"• {n}")

profile = _cached_profile(df)
groups = get_columns_by_group(df, profile)

# ===========================================================================
# 1. DASHBOARD
# ===========================================================================
if page == "🏠 Dashboard":
    _render_page_header(
        "Executive Dashboard",
        "Automated overview, health indicators, distributions, and key insights for the active dataset.",
    )
    ov = get_dataset_overview(df, profile)
    q_rep = generate_quality_report(df)

    # Row 1 KPIs
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _render_kpi("Total Rows", f"{ov['rows']:,}", f"{ov['duplicate_rows']:,} exact duplicates ({ov['duplicate_pct']:.1f}%)", "#2563EB")
    with k2:
        _render_kpi("Total Columns", f"{ov['columns']:,}", f"{ov['id_count']} ID · {ov['datetime_count']} Date · {ov['multiselect_count']} Multi-Select", "#0EA5E9")
    with k3:
        _render_kpi("Numerical / Categorical", f"{ov['numerical_count']} / {ov['categorical_count']}", "Auto-detected semantic types", "#7C3AED")
    with k4:
        q_color = "#059669" if q_rep["score"] >= 80 else ("#D97706" if q_rep["score"] >= 65 else "#DC2626")
        _render_kpi("Data Quality Score", f"{q_rep['score']:.1f} / 100", q_rep["grade"], q_color)

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    k5, k6, k7, k8 = st.columns(4)
    with k5:
        _render_kpi("Missing Values", f"{ov['missing_cells']:,}", f"{ov['missing_pct']:.2f}% of all cells", "#DC2626" if ov["missing_pct"] > 10 else "#059669")
    with k6:
        _render_kpi("Columns w/ Missing", f"{ov['cols_with_missing']} / {ov['columns']}", f"{ov['complete_cells_pct']:.1f}% overall completeness", "#D97706")
    with k7:
        _render_kpi("Duplicate Rows", f"{ov['duplicate_rows']:,}", f"{q_rep['duplicates']['near_duplicates_excl_exact']:,} extra near-dups", "#F97316")
    with k8:
        _render_kpi("Memory Usage", ov["memory_formatted"], f"Format: {meta.get('file_type', 'CSV')}", "#0D9488")

    st.markdown("<br>", unsafe_allow_html=True)

    # Row 2: Overview Charts
    ch1, ch2 = st.columns(2)
    with ch1:
        type_counts = pd.Series([i["detected_type"].replace("_", " ").title() for i in profile.values()]).value_counts()
        fig_types = px.pie(
            names=type_counts.index,
            values=type_counts.values,
            hole=0.48,
            color_discrete_sequence=CHART_COLORS,
        )
        fig_types.update_traces(textinfo="value+percent", textposition="inside")
        _apply_plotly_theme(fig_types, title="Column Composition by Detected Type")
        st.plotly_chart(fig_types, width="stretch", key="dash_types_pie")

    with ch2:
        miss_df = q_rep["missing_df"]
        if not miss_df.empty:
            top_m = miss_df.head(12).iloc[::-1]
            fig_miss = px.bar(
                top_m,
                x="Missing %",
                y="Column",
                orientation="h",
                color="Missing %",
                color_continuous_scale=["#F59E0B", "#DC2626"],
                text="Missing %",
            )
            fig_miss.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_miss.update_layout(coloraxis_showscale=False)
            _apply_plotly_theme(fig_miss, title="Top Columns by Missing Value Percentage", x_label="Missing %")
            st.plotly_chart(fig_miss, width="stretch", key="dash_miss_bar")
        else:
            st.success("🎉 Zero missing values detected across all columns!")

    # Row 3: Dynamic Highlight Charts
    hl1, hl2 = st.columns(2)
    with hl1:
        cat_candidates = [c for c in groups["categorical"] if 2 <= profile[c]["n_unique"] <= 50]
        if cat_candidates:
            pick_cat = st.selectbox("Preview Categorical Distribution", cat_candidates, key="dash_cat_pick")
            fig_cat, err_cat = build_chart(df, "Bar Chart", x_col=pick_cat, top_n=10, orientation="h", title=f"Top 10 Values — {pick_cat}")
            if fig_cat:
                st.plotly_chart(fig_cat, width="stretch", key="dash_cat_bar")
            elif err_cat:
                st.warning(err_cat)
        elif groups["multiselect"]:
            pick_ms = groups["multiselect"][0]
            fig_ms, _ = build_chart(df, "Bar Chart", x_col=pick_ms, top_n=10, orientation="h", split_multiselect=True, title=f"Top 10 Selections — {pick_ms}")
            if fig_ms:
                st.plotly_chart(fig_ms, width="stretch", key="dash_ms_bar")
    with hl2:
        if groups["numerical"]:
            pick_num = st.selectbox("Preview Numerical Distribution", groups["numerical"], key="dash_num_pick")
            fig_num, err_num = build_chart(df, "Histogram", x_col=pick_num, bins=30, title=f"Distribution — {pick_num}")
            if fig_num:
                st.plotly_chart(fig_num, width="stretch", key="dash_num_hist")
            elif err_num:
                st.warning(err_num)
        else:
            st.info("No numerical columns detected for histogram preview.")

    # Row 4: Automated Insights
    st.markdown("### 💡 Automatically Generated Insights")
    insights = generate_dynamic_insights(df, max_insights=6)
    ic1, ic2 = st.columns(2)
    for idx, ins in enumerate(insights):
        target_col = ic1 if idx % 2 == 0 else ic2
        with target_col:
            st.markdown(
                f"""
                <div class="insight-card">
                    <div class="insight-cat">{ins['category']}</div>
                    <div class="insight-title">{ins['title']}</div>
                    <div class="insight-body">{ins['detail']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

# ===========================================================================
# 2. DATA QUALITY REPORT (BONUS 1)
# ===========================================================================
elif page == "🛡️ Data Quality Report":
    _render_page_header(
        "Automatic Data Quality Report",
        "Comprehensive health audit with transparent weighted scoring, anomaly detection, and schema validation.",
    )
    iqr_k = st.slider("IQR Outlier Multiplier (k)", 1.0, 3.0, 1.5, 0.25, key="dq_iqr_k")
    qr = generate_quality_report(df, iqr_multiplier=iqr_k)

    # Top Score Gauge + Breakdown
    g_col, b_col = st.columns([1.05, 1.65])
    with g_col:
        score = qr["score"]
        bar_color = "#059669" if score >= 80 else ("#D97706" if score >= 65 else "#DC2626")
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=score,
                number={"suffix": " / 100", "font": {"size": 32, "color": "#0F172A"}},
                title={"text": f"<b>{qr['grade']}</b>", "font": {"size": 15, "color": bar_color}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1},
                    "bar": {"color": bar_color},
                    "bgcolor": "#F1F5F9",
                    "steps": [
                        {"range": [0, 55], "color": "#FEE2E2"},
                        {"range": [55, 70], "color": "#FEF3C7"},
                        {"range": [70, 85], "color": "#DBEAFE"},
                        {"range": [85, 100], "color": "#D1FAE5"},
                    ],
                },
            )
        )
        fig_gauge.update_layout(height=270, margin=dict(l=20, r=20, t=55, b=10), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_gauge, width="stretch", key="dq_gauge")

    with b_col:
        st.markdown("#### How the Data Quality Score Is Calculated")
        st.dataframe(safe_df_for_display(qr["score_breakdown"]), width="stretch", hide_index=True)
        st.caption("Total Score = sum of 6 weighted dimensions (max 100 points). Switch to **Cleaned** dataset after applying fixes to verify improvement.")

    st.markdown("#### Executive Quality Findings")
    for msg in qr["issues_summary"]:
        st.markdown(f"- {msg}")

    tabs = st.tabs([
        "Missing Values",
        "Duplicates",
        "Invalid Values",
        "Text Formatting",
        "Unspecified Markers",
        "Outliers (IQR)",
        "Type & Structure",
    ])

    with tabs[0]:
        if qr["missing_df"].empty:
            st.success("No missing values found.")
        else:
            st.dataframe(safe_df_for_display(qr["missing_df"]), width="stretch", hide_index=True)
            top_m = qr["missing_df"].head(20).iloc[::-1]
            fig_m = px.bar(top_m, x="Missing %", y="Column", orientation="h", color="Severity", color_discrete_sequence=["#DC2626", "#F97316", "#F59E0B", "#0EA5E9"])
            _apply_plotly_theme(fig_m, title="Missing Value Severity by Column", x_label="Missing %")
            st.plotly_chart(fig_m, width="stretch", key="dq_miss_chart")

    with tabs[1]:
        d = qr["duplicates"]
        dm1, dm2, dm3, dm4 = st.columns(4)
        dm1.metric("Exact Duplicates", f"{d['exact_duplicates']:,}", f"{d['exact_duplicate_pct']:.2f}%")
        dm2.metric("Near-Dups (Total excl. ID)", f"{d['near_duplicates_total']:,}")
        dm3.metric("Extra Near-Dups (Non-Exact)", f"{d['near_duplicates_excl_exact']:,}")
        dm4.metric("_DUP Tagged IDs", f"{d['dup_suffix_ids']:,}")
        if d["id_columns"]:
            st.caption(f"Detected ID column(s) excluded for near-duplicate matching: **{', '.join(d['id_columns'])}**")
        if not d["sample_exact_duplicates"].empty:
            st.markdown("**Sample Exact Duplicate Rows**")
            st.dataframe(safe_df_for_display(d["sample_exact_duplicates"]), width="stretch")
        else:
            st.success("No exact duplicate rows found.")

    with tabs[2]:
        if qr["invalid_df"].empty:
            st.success("No invalid or implausible values detected.")
        else:
            st.dataframe(safe_df_for_display(qr["invalid_df"]), width="stretch", hide_index=True)

    with tabs[3]:
        if qr["formatting_df"].empty:
            st.success("No casing or leading/trailing whitespace inconsistencies detected.")
        else:
            st.dataframe(safe_df_for_display(qr["formatting_df"]), width="stretch", hide_index=True)

    with tabs[4]:
        if qr["markers_df"].empty:
            st.success("No placeholder strings (e.g., 'Unknown', 'N/A', 'Not Specified') detected.")
        else:
            st.dataframe(safe_df_for_display(qr["markers_df"]), width="stretch", hide_index=True)

    with tabs[5]:
        if qr["outliers_df"].empty:
            st.info("No numerical columns with sufficient data for IQR outlier analysis.")
        else:
            st.dataframe(safe_df_for_display(qr["outliers_df"]), width="stretch", hide_index=True)

    with tabs[6]:
        ts1, ts2, ts3 = st.columns(3)
        with ts1:
            st.markdown("**Data Type Mismatches**")
            if qr["type_issues_df"].empty:
                st.success("No dtype mismatches.")
            else:
                st.dataframe(safe_df_for_display(qr["type_issues_df"]), width="stretch", hide_index=True)
        with ts2:
            st.markdown("**High-Cardinality Columns (>50)**")
            if qr["high_cardinality_df"].empty:
                st.success("None detected.")
            else:
                st.dataframe(safe_df_for_display(qr["high_cardinality_df"]), width="stretch", hide_index=True)
        with ts3:
            st.markdown("**Constant Columns (≤1 unique)**")
            if qr["constant_df"].empty:
                st.success("None detected.")
            else:
                st.dataframe(safe_df_for_display(qr["constant_df"]), width="stretch", hide_index=True)

# ===========================================================================
# 3. DATA EXPLORER (WITH ADVANCED INTERACTIVE FILTERING — BONUS 3)
# ===========================================================================
elif page == "🔍 Data Explorer":
    _render_page_header(
        "Data Explorer",
        "Inspect schema, browse first/last rows, apply multi-type interactive filters, and review column distributions.",
    )

    # Interactive Filtering Panel
    with st.expander("🎛️ Advanced Interactive Filters (Search, Numeric Ranges, Categories, Dates)", expanded=False):
        f_search = st.text_input("Keyword Search (across columns)", "", key="exp_search")
        fc1, fc2, fc3 = st.columns(3)

        num_filters: Dict[str, tuple] = {}
        with fc1:
            sel_num_f = st.multiselect("Filter Numerical Columns", groups["numerical"], key="exp_num_f_cols")
            for nc in sel_num_f:
                ns = safe_numeric_series(df[nc]).dropna()
                if not ns.empty and ns.min() < ns.max():
                    mn, mx = float(ns.min()), float(ns.max())
                    rng = st.slider(f"{nc} range", mn, mx, (mn, mx), key=f"exp_num_rng_{nc}")
                    if rng != (mn, mx):
                        num_filters[nc] = rng

        cat_filters: Dict[str, List[str]] = {}
        with fc2:
            cat_f_options = [c for c in groups["categorical"] + groups["boolean"] if profile[c]["n_unique"] <= 200]
            sel_cat_f = st.multiselect("Filter Categorical Columns", cat_f_options, key="exp_cat_f_cols")
            for cc in sel_cat_f:
                opts = sorted(df[cc].dropna().astype(str).str.strip().unique().tolist())[:150]
                chosen = st.multiselect(f"{cc} values", opts, key=f"exp_cat_val_{cc}")
                if chosen:
                    cat_filters[cc] = chosen

        date_filters: Dict[str, tuple] = {}
        with fc3:
            sel_dt_f = st.multiselect("Filter Date Columns", groups["datetime"], key="exp_dt_f_cols")
            for dc in sel_dt_f:
                ds = pd.to_datetime(df[dc], errors="coerce", format="mixed").dropna()
                if not ds.empty:
                    dmin, dmax = ds.min().date(), ds.max().date()
                    picked = st.date_input(f"{dc} range", value=(dmin, dmax), min_value=dmin, max_value=dmax, key=f"exp_dt_{dc}")
                    if isinstance(picked, (list, tuple)) and len(picked) == 2:
                        date_filters[dc] = (pd.Timestamp(picked[0]), pd.Timestamp(picked[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))

    fdf = apply_dynamic_filters(df, num_filters, cat_filters, date_filters, search_query=f_search)
    st.caption(f"Showing **{len(fdf):,}** of **{len(df):,}** rows × **{fdf.shape[1]}** columns")

    etabs = st.tabs([
        "Data Preview (Head / Tail / Full)",
        "Schema & Data Types",
        "Numerical vs Categorical",
        "Descriptive Statistics",
        "Value Distributions",
    ])

    with etabs[0]:
        view_mode = st.radio("View Mode", ["First Rows (Head)", "Last Rows (Tail)", "Filtered Dataset"], horizontal=True, key="exp_vm")
        n_show = st.slider("Number of rows to display", 5, min(2000, max(10, len(fdf))), min(25, max(10, len(fdf))), key="exp_nrow")
        if fdf.empty:
            st.warning("No rows match the active filters.")
        elif view_mode == "First Rows (Head)":
            st.dataframe(safe_df_for_display(fdf.head(n_show)), width="stretch")
        elif view_mode == "Last Rows (Tail)":
            st.dataframe(safe_df_for_display(fdf.tail(n_show)), width="stretch")
        else:
            st.dataframe(safe_df_for_display(fdf.head(n_show)), width="stretch")
            if len(fdf) > n_show:
                st.caption(f"Displaying first {n_show:,} rows of {len(fdf):,} matching records for browser responsiveness.")

    with etabs[1]:
        st.dataframe(safe_df_for_display(get_column_metadata_table(fdf, profile)), width="stretch", hide_index=True)

    with etabs[2]:
        c_num, c_cat = st.columns(2)
        with c_num:
            st.markdown(f"#### Numerical Columns ({len(groups['numerical'])})")
            if groups["numerical"]:
                st.dataframe(safe_df_for_display(fdf[groups["numerical"]].head(50)), width="stretch")
            else:
                st.info("No numerical columns detected.")
        with c_cat:
            cat_show = groups["categorical"] + groups["boolean"] + groups["multiselect"]
            st.markdown(f"#### Categorical / Multi-Select / Bool ({len(cat_show)})")
            if cat_show:
                st.dataframe(safe_df_for_display(fdf[cat_show].head(50)), width="stretch")
            else:
                st.info("No categorical columns detected.")

    with etabs[3]:
        st.markdown("#### Numerical Descriptive Statistics")
        ns_tbl = get_numerical_summary(fdf)
        if not ns_tbl.empty:
            st.dataframe(safe_df_for_display(ns_tbl), width="stretch", hide_index=True)
        else:
            st.info("No numerical columns available.")
        st.markdown("#### Categorical Descriptive Summary")
        cs_tbl = get_categorical_summary(fdf)
        if not cs_tbl.empty:
            st.dataframe(safe_df_for_display(cs_tbl), width="stretch", hide_index=True)
        else:
            st.info("No categorical columns available.")

    with etabs[4]:
        dist_col = st.selectbox("Select column to inspect value distribution", list(fdf.columns), key="exp_dist_col")
        is_ms_col = profile.get(dist_col, {}).get("is_multiselect", False)
        split_ms = st.checkbox("Split semicolon-separated multi-select values", value=is_ms_col, key="exp_dist_ms")
        top_k = st.slider("Top N values", 5, 40, 15, key="exp_dist_topn")
        vd = get_value_distribution(fdf, dist_col, top_n=top_k, split_semi=split_ms)
        if vd.empty:
            st.info("No valid non-null values in this column.")
        else:
            vc1, vc2 = st.columns([1.0, 1.5])
            with vc1:
                st.dataframe(safe_df_for_display(vd), width="stretch", hide_index=True)
            with vc2:
                fig_vd = px.bar(vd.iloc[::-1], x="Count", y="Value", orientation="h", text="Percentage", color_discrete_sequence=[PALETTE["primary"]])
                fig_vd.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                _apply_plotly_theme(fig_vd, title=f"Value Distribution — {dist_col}", x_label="Count", y_label="")
                st.plotly_chart(fig_vd, width="stretch", key="exp_dist_chart")

# ===========================================================================
# 4. DATA CLEANING (NON-DESTRUCTIVE WITH PREVIEW)
# ===========================================================================
elif page == "🧹 Data Cleaning":
    _render_page_header(
        "Data Cleaning Studio",
        "All cleaning operations modify a separate Cleaned Dataset copy. The original dataset is never altered automatically.",
    )

    clean_df = st.session_state.cleaned_df
    orig_df = st.session_state.original_df

    # Status strip
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Original Rows", f"{orig_df.shape[0]:,}")
    s2.metric("Cleaned Rows", f"{clean_df.shape[0]:,}", delta=f"{clean_df.shape[0] - orig_df.shape[0]:,}")
    s3.metric("Cleaned Missing Cells", f"{int(clean_df.isna().sum().sum()):,}", delta=f"{int(clean_df.isna().sum().sum()) - int(orig_df.isna().sum().sum()):,}", delta_color="inverse")
    s4.metric("Operations Applied", f"{len(st.session_state.cleaning_log)}")

    c_switch, c_reset = st.columns([3, 1])
    with c_switch:
        if st.session_state.active_view != "Cleaned" and st.session_state.cleaning_log:
            st.info("You have cleaning steps applied! Switch **Active Dataset Version** to **Cleaned** in the sidebar to see them across all tabs.")
    with c_reset:
        if st.button("↩️ Reset Cleaned to Original", width="stretch", key="cl_reset"):
            st.session_state.cleaned_df = orig_df.copy()
            st.session_state.cleaning_log = []
            st.session_state.qa_cache_sig = None
            st.success("Cleaned dataset reset to match Original.")
            st.rerun()

    cl_prof = classify_columns(clean_df)
    cl_tabs = st.tabs([
        "Missing Values",
        "Duplicates",
        "Data Types",
        "Text Standardization",
        "Outliers (IQR)",
        "Audit Log",
    ])

    def _commit_clean(new_df: pd.DataFrame, log_entry: Dict[str, Any]):
        st.session_state.cleaned_df = new_df
        st.session_state.cleaning_log.append(log_entry)
        st.session_state.active_view = "Cleaned"
        st.session_state.qa_cache_sig = None

    # Tab 1: Missing Values
    with cl_tabs[0]:
        st.markdown("#### Step 1A: Normalize Unspecified Placeholder Strings → NaN")
        str_cols = [c for c in clean_df.columns if pd.api.types.is_string_dtype(clean_df[c].dtype) or pd.api.types.is_object_dtype(clean_df[c].dtype)]
        m_cols = st.multiselect("Columns to scan for markers ('Unknown', 'N/A', 'Not Specified', etc.)", str_cols, default=str_cols, key="cl_mark_cols")
        if st.button("Preview Marker Normalization", key="cl_mark_prev"):
            prev_df, prev_log = replace_unspecified_with_nan(clean_df, m_cols)
            st.session_state["_cl_mark_preview"] = (prev_df, prev_log)
        if "_cl_mark_preview" in st.session_state:
            _, p_log = st.session_state["_cl_mark_preview"]
            st.info(f"**Preview:** {p_log['details']}")
            if st.button("✅ Apply Marker Normalization", type="primary", key="cl_mark_apply"):
                _commit_clean(*st.session_state.pop("_cl_mark_preview"))
                st.success(p_log["details"])
                st.rerun()

        st.markdown("---")
        st.markdown("#### Step 1B: Handle Missing (NaN) Values")
        cols_with_na = [c for c in clean_df.columns if clean_df[c].isna().sum() > 0]
        if not cols_with_na:
            st.success("🎉 No missing (NaN) values remain in the cleaned dataset!")
        else:
            sel_na_cols = st.multiselect("Select column(s) with missing values", cols_with_na, key="cl_na_cols")
            strategy = st.selectbox(
                "Imputation / Handling Strategy",
                ["mean", "median", "mode", "constant", "drop_rows", "drop_columns"],
                format_func=lambda s: {
                    "mean": "Mean Imputation (numeric)",
                    "median": "Median Imputation (numeric)",
                    "mode": "Mode Imputation (most frequent)",
                    "constant": "Constant Value Imputation",
                    "drop_rows": "Drop Rows with Missing",
                    "drop_columns": "Drop Selected Columns",
                }[s],
                key="cl_na_strat",
            )
            const_val = st.text_input("Constant fill value", "Missing", key="cl_na_const") if strategy == "constant" else None
            if st.button("Preview Missing Value Operation", key="cl_na_prev"):
                p_df, p_log = handle_missing_values(clean_df, sel_na_cols, strategy, constant_value=const_val)
                st.session_state["_cl_na_preview"] = (p_df, p_log)
            if "_cl_na_preview" in st.session_state:
                p_df, p_log = st.session_state["_cl_na_preview"]
                st.info(f"**Preview:** {p_log['details']} | Rows: {p_log['rows_before']:,} → {p_log['rows_after']:,} | Affected: {p_log['values_or_rows_affected']:,}")
                if st.button("✅ Apply Missing Value Operation", type="primary", key="cl_na_apply"):
                    _commit_clean(p_df, p_log)
                    st.session_state.pop("_cl_na_preview", None)
                    st.success(p_log["details"])
                    st.rerun()

    # Tab 2: Duplicates
    with cl_tabs[1]:
        dup_exact = int(clean_df.duplicated().sum())
        id_cols_cl = [c for c, i in cl_prof.items() if i["is_id"]]
        non_id_cl = [c for c in clean_df.columns if c not in id_cols_cl]
        dup_near = int(clean_df.duplicated(subset=non_id_cl).sum()) if (id_cols_cl and non_id_cl) else dup_exact
        dc1, dc2 = st.columns(2)
        dc1.metric("Exact Duplicate Rows", f"{dup_exact:,}")
        dc2.metric("Duplicates Excluding ID Column(s)", f"{dup_near:,}")
        dup_mode = st.radio("Duplicate Detection Basis", ["All columns (exact duplicates)", "Exclude detected ID column(s) (near-duplicates)", "Custom column subset"], key="cl_dup_mode")
        subset_cols = None
        if dup_mode.startswith("Exclude"):
            subset_cols = non_id_cl
        elif dup_mode.startswith("Custom"):
            subset_cols = st.multiselect("Subset columns", list(clean_df.columns), key="cl_dup_sub")
        keep_opt = st.selectbox("Keep which occurrence?", ["first", "last"], key="cl_dup_keep")
        if st.button("Preview Duplicate Removal", key="cl_dup_prev"):
            p_df, p_log = remove_duplicates(clean_df, subset=subset_cols, keep=keep_opt)
            st.session_state["_cl_dup_preview"] = (p_df, p_log)
        if "_cl_dup_preview" in st.session_state:
            p_df, p_log = st.session_state["_cl_dup_preview"]
            st.info(f"**Preview:** {p_log['details']}")
            if st.button("✅ Apply Duplicate Removal", type="primary", key="cl_dup_apply"):
                _commit_clean(p_df, p_log)
                st.session_state.pop("_cl_dup_preview", None)
                st.success(p_log["details"])
                st.rerun()

    # Tab 3: Data Types
    with cl_tabs[2]:
        dt_col = st.selectbox("Select column to convert", list(clean_df.columns), key="cl_dt_col")
        st.caption(f"Current Pandas dtype: `{clean_df[dt_col].dtype}` | Detected semantic type: **{cl_prof[dt_col]['detected_type']}**")
        target_t = st.selectbox("Target data type", ["numeric", "integer", "string", "category", "datetime", "boolean"], key="cl_dt_target")
        if st.button("Preview Conversion", key="cl_dt_prev"):
            p_df, p_log, p_err = convert_column_type(clean_df, dt_col, target_t)
            if p_err:
                st.error(p_err)
            else:
                st.session_state["_cl_dt_preview"] = (p_df, p_log)
        if "_cl_dt_preview" in st.session_state:
            p_df, p_log = st.session_state["_cl_dt_preview"]
            st.info(f"**Preview:** {p_log['details']}")
            if st.button("✅ Apply Type Conversion", type="primary", key="cl_dt_apply"):
                _commit_clean(p_df, p_log)
                st.session_state.pop("_cl_dt_preview", None)
                st.success(p_log["details"])
                st.rerun()

        # Quick numeric range validation
        if cl_prof[dt_col]["group"] == "numerical":
            st.markdown("---")
            st.markdown(f"#### Range Validation for `{dt_col}`")
            rv1, rv2, rv3 = st.columns(3)
            with rv1:
                min_v = st.number_input("Min plausible value", value=0.0, key="cl_rv_min")
            with rv2:
                max_v = st.number_input("Max plausible value", value=1_000_000.0, key="cl_rv_max")
            with rv3:
                rv_act = st.selectbox("Action", ["Set invalid to NaN", "Drop invalid rows"], key="cl_rv_act")
            if st.button("Apply Range Validation", key="cl_rv_apply"):
                new_df, log_e = drop_invalid_numeric_entries(clean_df, dt_col, min_allowed=min_v, max_allowed=max_v, set_to_nan=(rv_act == "Set invalid to NaN"))
                _commit_clean(new_df, log_e)
                st.success(log_e["details"])
                st.rerun()

    # Tab 4: Text Standardization
    with cl_tabs[3]:
        txt_cols = [c for c in clean_df.columns if (pd.api.types.is_string_dtype(clean_df[c].dtype) or pd.api.types.is_object_dtype(clean_df[c].dtype)) and not cl_prof[c]["is_id"]]
        sel_txt = st.multiselect("Select text/categorical column(s)", txt_cols, key="cl_txt_cols")
        txt_mode = st.selectbox(
            "Standardization Mode",
            ["canonical", "strip", "title", "lower", "upper"],
            format_func=lambda m: {
                "canonical": "Canonical (trim spaces + merge case variants to most frequent form)",
                "strip": "Trim & collapse extra spaces only",
                "title": "Title Case + trim spaces",
                "lower": "lowercase + trim spaces",
                "upper": "UPPERCASE + trim spaces",
            }[m],
            key="cl_txt_mode",
        )
        if st.button("Preview Text Standardization", key="cl_txt_prev"):
            p_df, p_log = standardize_text_columns(clean_df, sel_txt, mode=txt_mode)
            st.session_state["_cl_txt_preview"] = (p_df, p_log)
        if "_cl_txt_preview" in st.session_state:
            p_df, p_log = st.session_state["_cl_txt_preview"]
            st.info(f"**Preview:** {p_log['details']}")
            if st.button("✅ Apply Text Standardization", type="primary", key="cl_txt_apply"):
                _commit_clean(p_df, p_log)
                st.session_state.pop("_cl_txt_preview", None)
                st.success(p_log["details"])
                st.rerun()

    # Tab 5: Outliers (IQR)
    with cl_tabs[4]:
        num_cols_cl = [c for c, i in cl_prof.items() if i["group"] == "numerical"]
        if not num_cols_cl:
            st.info("No numerical columns available for IQR outlier detection.")
        else:
            oc1, oc2 = st.columns([2, 1])
            with oc1:
                o_col = st.selectbox("Select numerical column to inspect", num_cols_cl, key="cl_out_col")
            with oc2:
                o_mult = st.slider("IQR multiplier (k)", 1.0, 3.5, 1.5, 0.25, key="cl_out_k")

            info = inspect_iqr_outliers(clean_df, o_col, multiplier=o_mult)
            if "error" in info:
                st.warning(info["error"])
            else:
                om1, om2, om3, om4 = st.columns(4)
                om1.metric("Lower Bound", f"{info['lower']:,.2f}")
                om2.metric("Upper Bound", f"{info['upper']:,.2f}")
                om3.metric("Detected Outliers", f"{info['total_outliers']:,}", f"{info['outlier_pct']:.2f}%")
                om4.metric("Low / High", f"{info['low_count']:,} / {info['high_count']:,}")

                fig_box, _ = build_chart(clean_df, "Box Plot", x_col=o_col, title=f"IQR Box Plot — {o_col}")
                if fig_box:
                    st.plotly_chart(fig_box, width="stretch", key="cl_out_box")

                if info["total_outliers"] > 0:
                    st.markdown("**Inspect Sample Detected Outlier Rows (before deciding)**")
                    st.dataframe(safe_df_for_display(info["outlier_rows"].head(30)), width="stretch")
                    oa1, oa2 = st.columns(2)
                    with oa1:
                        if st.button(f"Cap (Winsorize) {info['total_outliers']:,} Outliers", width="stretch", key="cl_out_cap"):
                            new_df, log_e = apply_outlier_treatment(clean_df, o_col, "cap", multiplier=o_mult)
                            _commit_clean(new_df, log_e)
                            st.success(log_e["details"])
                            st.rerun()
                    with oa2:
                        if st.button(f"Remove {info['total_outliers']:,} Outlier Rows", type="primary", width="stretch", key="cl_out_rem"):
                            new_df, log_e = apply_outlier_treatment(clean_df, o_col, "remove", multiplier=o_mult)
                            _commit_clean(new_df, log_e)
                            st.success(log_e["details"])
                            st.rerun()
                else:
                    st.success("No outliers detected with the current IQR multiplier.")

    # Tab 6: Audit Log
    with cl_tabs[5]:
        if not st.session_state.cleaning_log:
            st.info("No cleaning operations have been applied yet.")
        else:
            st.dataframe(safe_df_for_display(pd.DataFrame(st.session_state.cleaning_log)), width="stretch", hide_index=True)

# ===========================================================================
# 5. EXPLORATORY DATA ANALYSIS (EDA)
# ===========================================================================
elif page == "📊 Exploratory Data Analysis":
    _render_page_header(
        "Exploratory Data Analysis (EDA)",
        "Dynamic descriptive statistics, GroupBy aggregations, correlations, and bivariate relationship testing.",
    )
    eda_tabs = st.tabs([
        "Numerical Analysis",
        "Categorical Analysis",
        "GroupBy & Aggregation",
        "Correlation Analysis",
        "Bivariate Relationships",
    ])

    with eda_tabs[0]:
        if not groups["numerical"]:
            st.info("No numerical columns detected.")
        else:
            nc = st.selectbox("Select numerical column", groups["numerical"], key="eda_num_col")
            ns = numerical_column_stats(df, nc)
            if "error" in ns:
                st.error(ns["error"])
            else:
                r1 = st.columns(5)
                r1[0].metric("Mean", format_number(ns["mean"]))
                r1[1].metric("Median", format_number(ns["median"]))
                r1[2].metric("Mode", format_number(ns["mode"]))
                r1[3].metric("Std Dev", format_number(ns["std"]))
                r1[4].metric("Variance", format_number(ns["variance"]))
                r2 = st.columns(5)
                r2[0].metric("Min", format_number(ns["min"]))
                r2[1].metric("Q1 (25%)", format_number(ns["q1"]))
                r2[2].metric("Q3 (75%)", format_number(ns["q3"]))
                r2[3].metric("Max", format_number(ns["max"]))
                r2[4].metric("Skewness", format_number(ns["skewness"], 3))
                if ns["unparseable_count"] > 0:
                    st.caption(f"Note: {ns['unparseable_count']:,} non-numeric entries were safely excluded from calculation.")
                c_h, c_b = st.columns([1.6, 1.0])
                with c_h:
                    fh, _ = build_chart(df, "Histogram", x_col=nc, bins=35, title=f"Distribution of {nc}")
                    if fh:
                        st.plotly_chart(fh, width="stretch", key="eda_num_hist")
                with c_b:
                    fb, _ = build_chart(df, "Box Plot", x_col=nc, title=f"Box Plot of {nc}")
                    if fb:
                        st.plotly_chart(fb, width="stretch", key="eda_num_box")

    with eda_tabs[1]:
        cat_opts = groups["categorical"] + groups["boolean"] + groups["multiselect"]
        if not cat_opts:
            st.info("No categorical columns detected.")
        else:
            cc = st.selectbox("Select categorical column", cat_opts, key="eda_cat_col")
            is_ms = profile[cc]["is_multiselect"]
            sp_ms = st.checkbox("Explode multi-select values (';' delimiter)", value=is_ms, key="eda_cat_ms")
            tn = st.slider("Top N categories", 5, 40, 15, key="eda_cat_topn")
            cs = categorical_column_stats(df, cc, top_n=tn, split_multiselect=sp_ms)
            if "error" in cs:
                st.error(cs["error"])
            else:
                cm1, cm2, cm3, cm4 = st.columns(4)
                cm1.metric("Valid Responses", f"{cs['valid_count']:,}")
                cm2.metric("Unique Categories", f"{cs['unique_count']:,}")
                cm3.metric("Most Frequent", truncate_label(cs["most_frequent"], 20))
                cm4.metric("Top Share", format_pct(cs["most_frequent_pct"]))
                col_t, col_c = st.columns([1.0, 1.5])
                with col_t:
                    st.dataframe(safe_df_for_display(cs["table"]), width="stretch", hide_index=True)
                with col_c:
                    lbl_col = "Item" if cs["is_multiselect"] else "Category"
                    pct_col = "Pct_of_Respondents" if cs["is_multiselect"] else "Percentage"
                    fig_c = px.bar(cs["table"].iloc[::-1], x=pct_col, y=lbl_col, orientation="h", text=pct_col, color_discrete_sequence=[PALETTE["primary"]])
                    fig_c.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                    _apply_plotly_theme(fig_c, title=f"Top {len(cs['table'])} — {cc}", x_label="% of Valid Respondents", y_label="")
                    st.plotly_chart(fig_c, width="stretch", key="eda_cat_chart")

    with eda_tabs[2]:
        cat_g = groups["categorical"] + groups["boolean"]
        if not cat_g or not groups["numerical"]:
            st.info("GroupBy requires at least one categorical and one numerical column.")
        else:
            gb1, gb2, gb3 = st.columns(3)
            g_col = gb1.selectbox("Group By", cat_g, key="eda_gb_grp")
            t_col = gb2.selectbox("Target Metric (Numerical)", groups["numerical"], key="eda_gb_tgt")
            aggs = gb3.multiselect("Aggregations", ["mean", "median", "sum", "count", "min", "max", "std"], default=["count", "mean", "median", "min", "max"], key="eda_gb_aggs")
            g_min = st.slider("Minimum group size (rows)", 1, 50, 5, key="eda_gb_min")
            g_df, g_err = compute_groupby_analysis(df, g_col, t_col, agg_funcs=aggs, top_n=20, min_group_size=g_min)
            if g_err:
                st.warning(g_err)
            elif not g_df.empty:
                st.dataframe(safe_df_for_display(g_df), width="stretch", hide_index=True)
                metric_plot = next((m for m in ["median", "mean", "sum", "count", "max", "min"] if m in g_df.columns), g_df.columns[-1])
                fig_g = px.bar(g_df.iloc[::-1], x=metric_plot, y=g_col, orientation="h", color_discrete_sequence=[PALETTE["secondary"]])
                _apply_plotly_theme(fig_g, title=f"{metric_plot.title()} of {t_col} by {g_col}", x_label=f"{metric_plot.title()} {t_col}", y_label="")
                st.plotly_chart(fig_g, width="stretch", key="eda_gb_chart")

    with eda_tabs[3]:
        if len(groups["numerical"]) < 2:
            st.info("Correlation analysis requires at least 2 numerical columns.")
        else:
            cr1, cr2 = st.columns([2.2, 1])
            sel_corr = cr1.multiselect("Numerical columns", groups["numerical"], default=groups["numerical"][:10], key="eda_corr_cols")
            c_method = cr2.selectbox("Method", ["pearson", "spearman", "kendall"], key="eda_corr_m")
            c_mat, pairs_df, c_err = compute_correlation_matrix(df, columns=sel_corr, method=c_method)
            if c_err:
                st.warning(c_err)
            else:
                fig_hm, _ = build_chart(df, "Correlation Heatmap", corr_cols=sel_corr, corr_method=c_method, title=f"{c_method.title()} Correlation Matrix")
                if fig_hm:
                    st.plotly_chart(fig_hm, width="stretch", key="eda_corr_hm")
                st.markdown("#### Ranked Pairwise Correlations")
                st.dataframe(safe_df_for_display(pairs_df), width="stretch", hide_index=True)

    with eda_tabs[4]:
        rel_type = st.radio("Relationship Type", ["Numerical vs Categorical", "Categorical vs Categorical"], horizontal=True, key="eda_rel_t")
        if rel_type == "Numerical vs Categorical":
            cat_g = groups["categorical"] + groups["boolean"]
            if not cat_g or not groups["numerical"]:
                st.info("Need both numerical and categorical columns.")
            else:
                rc1, rc2 = st.columns(2)
                rn = rc1.selectbox("Numerical Column", groups["numerical"], key="eda_rel_n")
                r_cat = rc2.selectbox("Categorical Column", cat_g, key="eda_rel_c")
                res_nc = analyze_num_vs_cat(df, rn, r_cat)
                if "error" in res_nc:
                    st.warning(res_nc["error"])
                else:
                    if res_nc["p_value"] is not None:
                        sig_txt = "Statistically significant difference across groups" if res_nc["significant"] else "No significant difference detected"
                        st.info(f"**{res_nc['test_name']}**: H = {res_nc['statistic']}, p = {res_nc['p_value']:.3g} — {sig_txt} (n={res_nc['valid_rows']:,})")
                    st.dataframe(safe_df_for_display(res_nc["summary"]), width="stretch", hide_index=True)
                    fb, _ = build_chart(df, "Box Plot", x_col=r_cat, y_col=rn, top_n=10, title=f"{rn} Distribution by {r_cat}")
                    if fb:
                        st.plotly_chart(fb, width="stretch", key="eda_rel_box")
        else:
            cat_g = groups["categorical"] + groups["boolean"]
            if len(cat_g) < 2:
                st.info("Need at least 2 categorical columns.")
            else:
                rc1, rc2 = st.columns(2)
                ca = rc1.selectbox("Category A (Rows)", cat_g, index=0, key="eda_rel_ca")
                cb = rc2.selectbox("Category B (Columns)", cat_g, index=min(1, len(cat_g) - 1), key="eda_rel_cb")
                res_cc = analyze_cat_vs_cat(df, ca, cb)
                if "error" in res_cc:
                    st.warning(res_cc["error"])
                else:
                    if res_cc["p_value"] is not None:
                        sig_txt = "Significant association" if res_cc["significant"] else "No significant association"
                        st.info(f"**Chi-square test**: χ² = {res_cc['chi2']}, p = {res_cc['p_value']:.3g}, Cramér's V = {res_cc['cramers_v']} — {sig_txt}")
                    ct_view = st.radio("Display", ["Row Percentages (%)", "Raw Counts"], horizontal=True, key="eda_ct_v")
                    tbl_show = res_cc["row_pct"] if ct_view.startswith("Row") else res_cc["counts"]
                    st.dataframe(safe_df_for_display(tbl_show.reset_index()), width="stretch", hide_index=True)
                    fig_ct = go.Figure(
                        data=go.Heatmap(
                            z=res_cc["row_pct"].values,
                            x=[truncate_label(str(c), 24) for c in res_cc["row_pct"].columns],
                            y=[truncate_label(str(r), 26) for r in res_cc["row_pct"].index],
                            colorscale="Blues",
                            text=res_cc["row_pct"].values,
                            texttemplate="%{text:.1f}%",
                        )
                    )
                    _apply_plotly_theme(fig_ct, title=f"Row % Heatmap: {ca} vs {cb}")
                    st.plotly_chart(fig_ct, width="stretch", key="eda_ct_hm")

# ===========================================================================
# 6. VISUALIZATION STUDIO
# ===========================================================================
elif page == "📈 Visualization Studio":
    _render_page_header(
        "Interactive Visualization Studio",
        "Build custom Plotly charts with automatic type-based suggestions, filters, and PNG / interactive HTML export.",
    )

    all_cols = list(df.columns)
    opt_cols = ["(None)"] + all_cols
    c_cfg, c_plot = st.columns([1.0, 2.35])

    with c_cfg:
        st.markdown("#### Chart Configuration")
        x_col = st.selectbox("X-Axis / Primary Column", all_cols, key="viz_x")
        y_col = st.selectbox("Y-Axis Column (optional)", opt_cols, key="viz_y")
        suggested = suggest_charts(df, x_col, y_col)
        st.caption(f"💡 Suggested: **{', '.join(suggested)}**")

        chart_types = ["Histogram", "Bar Chart", "Pie Chart", "Box Plot", "Scatter Plot", "Line Chart", "Correlation Heatmap"]
        default_idx = chart_types.index(suggested[0]) if suggested[0] in chart_types else 0
        chart_type = st.selectbox("Chart Type", chart_types, index=default_idx, key="viz_type")

        color_col = st.selectbox("Color / Grouping (optional)", opt_cols, key="viz_color")
        agg_func = st.selectbox("Aggregation", ["mean", "median", "sum", "count", "min", "max"], key="viz_agg")
        top_n = st.slider("Top N Categories", 5, 30, 15, key="viz_topn")
        bins = st.slider("Histogram Bins", 10, 80, 30, key="viz_bins") if chart_type == "Histogram" else 30
        orient = "h" if (chart_type == "Bar Chart" and st.checkbox("Horizontal Bars", value=True, key="viz_hor")) else "v"
        split_ms = st.checkbox(
            "Split multi-select (';')",
            value=profile.get(x_col, {}).get("is_multiselect", False),
            key="viz_ms",
        )
        corr_cols = None
        corr_method = "pearson"
        if chart_type == "Correlation Heatmap":
            corr_cols = st.multiselect("Columns for Heatmap", groups["numerical"], default=groups["numerical"][:10], key="viz_corr_cols")
            corr_method = st.selectbox("Correlation Method", ["pearson", "spearman", "kendall"], key="viz_corr_m")

        # Optional quick category filter inside chart builder
        viz_df = df
        filter_col = st.selectbox("Quick Filter Column (optional)", opt_cols, key="viz_flt_col")
        if filter_col != "(None)":
            f_vals = sorted(df[filter_col].dropna().astype(str).str.strip().unique().tolist())[:100]
            picked_f = st.multiselect(f"Keep {filter_col} values", f_vals, key="viz_flt_vals")
            if picked_f:
                viz_df = df[df[filter_col].astype("string").str.strip().isin(picked_f)]

        with st.expander("Custom Title & Axis Labels"):
            c_title = st.text_input("Chart Title", "", key="viz_title")
            c_xl = st.text_input("X-Axis Label", "", key="viz_xl")
            c_yl = st.text_input("Y-Axis Label", "", key="viz_yl")

    with c_plot:
        fig, err = build_chart(
            viz_df,
            chart_type=chart_type,
            x_col=x_col,
            y_col=y_col,
            color_col=color_col,
            agg_func=agg_func,
            top_n=top_n,
            bins=bins,
            title=c_title or None,
            x_label=c_xl or None,
            y_label=c_yl or None,
            orientation=orient,
            corr_cols=corr_cols,
            corr_method=corr_method,
            split_multiselect=split_ms,
        )
        if err:
            st.warning(err)
        elif fig is not None:
            st.plotly_chart(fig, width="stretch", key="viz_main_plot")
            dl1, dl2, dl3 = st.columns(3)
            png_bytes = export_chart_png(
                viz_df,
                chart_type=chart_type,
                x_col=x_col,
                y_col=y_col,
                agg_func=agg_func,
                top_n=top_n,
                bins=bins,
                title=c_title or None,
                corr_cols=corr_cols,
                corr_method=corr_method,
                split_multiselect=split_ms,
            )
            html_bytes = export_plotly_html(fig)
            safe_name = f"{chart_type.lower().replace(' ', '_')}_{x_col}".replace(" ", "_")[:45]
            with dl1:
                st.download_button("⬇️ Download PNG", data=png_bytes, file_name=f"{safe_name}.png", mime="image/png", width="stretch", key="viz_dl_png")
            with dl2:
                st.download_button("⬇️ Download Interactive HTML", data=html_bytes, file_name=f"{safe_name}.html", mime="text/html", width="stretch", key="viz_dl_html")
            with dl3:
                if st.button("📌 Save to Gallery", width="stretch", key="viz_save_gal"):
                    st.session_state.saved_charts.append(
                        {
                            "title": c_title or f"{chart_type}: {x_col}" + (f" vs {y_col}" if y_col != "(None)" else ""),
                            "type": chart_type,
                            "png": png_bytes,
                            "html": html_bytes,
                            "filename": safe_name,
                            "created": datetime.now().strftime("%H:%M:%S"),
                        }
                    )
                    st.success("Saved chart to gallery (available in Export & Download).")

# ===========================================================================
# 7. DATA PREPROCESSING (SCIKIT-LEARN)
# ===========================================================================
elif page == "⚙️ Data Preprocessing":
    _render_page_header(
        "Data Preprocessing Pipeline",
        "Configure Scikit-learn encoding and scaling transformations on a separate copy without altering original data.",
    )
    src_choice = st.radio(
        "Source Dataset for Preprocessing",
        ["Cleaned Dataset" if st.session_state.cleaning_log else "Original Dataset", "Original Dataset"] if st.session_state.cleaning_log else ["Original Dataset"],
        horizontal=True,
        key="prep_src",
    )
    prep_base = st.session_state.cleaned_df if src_choice == "Cleaned Dataset" else st.session_state.original_df
    p_prof = classify_columns(prep_base)
    p_groups = get_columns_by_group(prep_base, p_prof)

    with st.form("prep_form"):
        pc1, pc2 = st.columns(2)
        with pc1:
            st.markdown("##### 1. Missing Data Handling")
            miss_strat = st.selectbox("Strategy", ["none", "mean", "median", "mode", "constant", "drop_rows"], key="prep_ms")
            miss_cols = st.multiselect("Columns (leave empty for all)", list(prep_base.columns), key="prep_mc")
            miss_const = st.text_input("Constant value (if constant)", "Missing", key="prep_mconst")

            st.markdown("##### 2. Encoding Categorical Features")
            enc_opts = p_groups["categorical"] + p_groups["boolean"]
            le_cols = st.multiselect("Label Encoding (LabelEncoder)", enc_opts, key="prep_le")
            ohe_cols = st.multiselect("One-Hot Encoding (OneHotEncoder)", enc_opts, key="prep_ohe")
            ohe_cap = st.slider("Max categories per One-Hot column", 5, 40, 20, key="prep_ohe_cap")

        with pc2:
            st.markdown("##### 3. Feature Scaling (Numerical)")
            num_opts = p_groups["numerical"]
            std_cols = st.multiselect("StandardScaler (μ=0, σ=1)", num_opts, key="prep_std")
            mm_cols = st.multiselect("MinMaxScaler (range [0, 1])", num_opts, key="prep_mm")
            st.info("Incompatible data types are automatically guarded with clear warnings so the pipeline never crashes.")

        submitted = st.form_submit_button("🚀 Run Preprocessing Pipeline", type="primary", width="stretch")

    if submitted:
        with st.spinner("Running Scikit-learn preprocessing pipeline..."):
            p_out, p_expl, p_warn, p_meta = apply_preprocessing_pipeline(
                prep_base,
                missing_strategy=miss_strat,
                missing_cols=miss_cols or None,
                missing_constant=miss_const,
                label_encode_cols=le_cols,
                onehot_encode_cols=ohe_cols,
                standard_scale_cols=std_cols,
                minmax_scale_cols=mm_cols,
                max_onehot_categories=ohe_cap,
            )
        st.session_state.preprocessed_df = p_out
        st.session_state.prep_explanations = p_expl
        st.session_state.prep_warnings = p_warn
        st.session_state.prep_metadata = p_meta

    if st.session_state.preprocessed_df is not None:
        pm = st.session_state.prep_metadata
        for w in st.session_state.prep_warnings:
            st.warning(w)
        st.success("✅ Preprocessing completed! Original data remains untouched.")
        bm1, bm2, bm3, bm4 = st.columns(4)
        bm1.metric("Before Shape", f"{pm['before_shape'][0]:,} × {pm['before_shape'][1]}")
        bm2.metric("After Shape", f"{pm['after_shape'][0]:,} × {pm['after_shape'][1]}", delta=f"+{pm['columns_added']} cols" if pm["columns_added"] else None)
        bm3.metric("Missing Before", f"{pm['before_missing']:,}")
        bm4.metric("Missing After", f"{pm['after_missing']:,}", delta=f"{pm['after_missing'] - pm['before_missing']:,}", delta_color="inverse")

        if st.session_state.prep_explanations:
            st.markdown("#### Transformations Applied")
            st.dataframe(safe_df_for_display(pd.DataFrame(st.session_state.prep_explanations)), width="stretch", hide_index=True)

        ba1, ba2 = st.columns(2)
        with ba1:
            st.markdown("#### Before (First 15 Rows)")
            st.dataframe(safe_df_for_display(prep_base.head(15)), width="stretch")
        with ba2:
            st.markdown("#### After (First 15 Rows)")
            st.dataframe(safe_df_for_display(st.session_state.preprocessed_df.head(15)), width="stretch")

        if pm.get("label_mappings"):
            with st.expander("View LabelEncoder Category → Integer Mappings"):
                for col, mp in pm["label_mappings"].items():
                    st.markdown(f"**{col}**")
                    st.dataframe(pd.DataFrame(list(mp.items()), columns=["Category", "Encoded Code"]), width="stretch", hide_index=True)

# ===========================================================================
# 8. ANALYSIS QUESTIONS & INSIGHTS (ALL 22 QUESTIONS)
# ===========================================================================
elif page == "❓ Analysis Questions & Insights":
    _render_page_header(
        "Analysis Questions & Insights (Q1–Q22)",
        "Automated Pandas calculations answering all 22 analytical questions with dynamic column mapping, multi-select splitting, and interactive filters.",
    )

    # Manual column mapping override expander (great for generic datasets!)
    cur_map = st.session_state.custom_col_mapping or auto_map_semantic_columns(df)
    with st.expander("🧭 Column Mapping (Auto-detected — adjust manually for generic datasets)", expanded=False):
        st.caption("Columns are matched automatically (case-insensitive & fuzzy). Override any role below if your dataset uses different headers.")
        col_choices = ["(Not Available)"] + list(df.columns)
        roles = list(SEMANTIC_PATTERNS.keys())
        new_map: Dict[str, Optional[str]] = {}
        grid_cols = st.columns(3)
        for idx, role in enumerate(roles):
            cur_val = cur_map.get(role)
            d_idx = col_choices.index(cur_val) if cur_val in col_choices else 0
            with grid_cols[idx % 3]:
                picked = st.selectbox(role.replace("_", " ").title(), col_choices, index=d_idx, key=f"qmap_{role}")
                new_map[role] = None if picked == "(Not Available)" else picked
        if st.button("Apply Column Mapping", type="primary", key="qmap_apply"):
            st.session_state.custom_col_mapping = new_map
            st.session_state.qa_cache_sig = None
            st.rerun()

    # Interactive dimension filters (Country, Employment, Role)
    dim_filters: Dict[str, List[str]] = {}
    filter_roles = [("country", "Country"), ("employment", "Employment Status"), ("role", "Professional Role")]
    avail_f = [(k, lbl, cur_map.get(k)) for k, lbl in filter_roles if cur_map.get(k) and cur_map.get(k) in df.columns]
    if avail_f:
        with st.expander("🎛️ Filter Analysis by Dimensions", expanded=False):
            fc = st.columns(len(avail_f))
            for i, (k, lbl, cname) in enumerate(avail_f):
                vals = sorted(df[cname].dropna().astype(str).str.replace(r"\s+", " ", regex=True).str.strip().unique().tolist())[:150]
                sel = fc[i].multiselect(f"Filter {lbl} ({cname})", vals, key=f"qfilt_{k}")
                if sel:
                    dim_filters[cname] = sel

    # Compute Q1–Q22
    with st.spinner("Calculating all 22 analytical answers..."):
        qa_results, resolved_map = answer_all_questions(df, column_mapping=cur_map, filters=dim_filters)

    # Summary strip
    n_ok = sum(1 for r in qa_results if r["status"] == "answered")
    n_part = sum(1 for r in qa_results if r["status"] == "partial")
    n_na = sum(1 for r in qa_results if r["status"] == "unavailable")
    qs1, qs2, qs3, qs4 = st.columns(4)
    qs1.metric("Total Questions", f"{len(qa_results)}")
    qs2.metric("Fully Answered", f"{n_ok}")
    qs3.metric("Partially Answered", f"{n_part}")
    qs4.metric("Unavailable (Missing Cols)", f"{n_na}")

    # Filter displayed cards by area / status
    areas = ["All Areas"] + list(dict.fromkeys(r["area"] for r in qa_results))
    fa1, fa2 = st.columns([2, 1])
    pick_area = fa1.selectbox("Filter by Analysis Area", areas, key="qa_area_f")
    pick_status = fa2.selectbox("Filter by Status", ["All", "answered", "partial", "unavailable"], key="qa_status_f")

    for res in qa_results:
        if pick_area != "All Areas" and res["area"] != pick_area:
            continue
        if pick_status != "All" and res["status"] != pick_status:
            continue
        badge_cls = "q-badge-ok" if res["status"] == "answered" else ("q-badge-partial" if res["status"] == "partial" else "q-badge-na")
        header_txt = f"{res['id']} · {res['area']} — {res['question']}"
        with st.expander(header_txt, expanded=(res["id"] in ("Q1", "Q12", "Q14", "Q22"))):
            st.markdown(f"<span class='{badge_cls}'>{res['status'].upper()}</span>", unsafe_allow_html=True)
            if res["metrics"]:
                m_cols = st.columns(len(res["metrics"]))
                for mi, (mk, mv) in enumerate(res["metrics"]):
                    m_cols[mi].metric(mk, mv)
            st.markdown(f"**Insight:** {res['explanation']}")
            if res["figures"]:
                if len(res["figures"]) == 1:
                    st.plotly_chart(res["figures"][0], width="stretch", key=f"qa_fig_{res['id']}_0")
                else:
                    fg_cols = st.columns(2)
                    for fi, fig in enumerate(res["figures"]):
                        with fg_cols[fi % 2]:
                            st.plotly_chart(fig, width="stretch", key=f"qa_fig_{res['id']}_{fi}")
            if res["tables"]:
                for tname, tdf in res["tables"].items():
                    st.markdown(f"**{tname}**")
                    st.dataframe(safe_df_for_display(tdf), width="stretch", hide_index=True)
            st.caption(f"ℹ️ *Methodology & Assumptions:* {res['assumptions']}")

# ===========================================================================
# 9. EXPORT & DOWNLOAD
# ===========================================================================
elif page == "📥 Export & Download":
    _render_page_header(
        "Export & Download Center",
        "Download cleaned datasets, preprocessed ML-ready features, saved visualizations, and complete PDF reports.",
    )
    clean_df = st.session_state.cleaned_df
    base_stem = os.path.splitext(meta.get("filename", "dataset"))[0].replace(" ", "_")
    stamp = datetime.now().strftime("%Y%m%d")

    ex1, ex2 = st.columns(2)
    with ex1:
        st.markdown("### 1. Cleaned Dataset")
        st.caption(f"{clean_df.shape[0]:,} rows × {clean_df.shape[1]} columns ({len(st.session_state.cleaning_log)} cleaning operation(s) applied)")
        st.download_button(
            "⬇️ Download Cleaned CSV",
            data=_df_to_csv_bytes(clean_df),
            file_name=f"{base_stem}_cleaned_{stamp}.csv",
            mime="text/csv",
            width="stretch",
            key="ex_clean_csv",
        )
        ov_tbl = pd.DataFrame([{"Metric": k, "Value": str(v)} for k, v in get_dataset_overview(clean_df).items() if k != "groups"])
        log_tbl = pd.DataFrame(st.session_state.cleaning_log) if st.session_state.cleaning_log else None
        st.download_button(
            "⬇️ Download Cleaned Excel (.xlsx)",
            data=_df_to_excel_bytes(clean_df, "Cleaned Data", overview_df=ov_tbl, log_df=log_tbl),
            file_name=f"{base_stem}_cleaned_{stamp}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
            key="ex_clean_xlsx",
        )

    with ex2:
        st.markdown("### 2. Preprocessed Dataset")
        if st.session_state.preprocessed_df is not None:
            pdf_data = st.session_state.preprocessed_df
            st.caption(f"{pdf_data.shape[0]:,} rows × {pdf_data.shape[1]} columns (encoding & scaling applied)")
            st.download_button(
                "⬇️ Download Preprocessed CSV",
                data=_df_to_csv_bytes(pdf_data),
                file_name=f"{base_stem}_preprocessed_{stamp}.csv",
                mime="text/csv",
                width="stretch",
                key="ex_prep_csv",
            )
            st.download_button(
                "⬇️ Download Preprocessed Excel (.xlsx)",
                data=_df_to_excel_bytes(pdf_data, "Preprocessed Data"),
                file_name=f"{base_stem}_preprocessed_{stamp}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
                key="ex_prep_xlsx",
            )
        else:
            st.info("Run a pipeline in **Data Preprocessing** to enable preprocessed dataset downloads.")

    st.markdown("---")
    st.markdown("### 3. Complete PDF Analysis Report (ReportLab)")
    st.caption(
        "Includes executive KPI cards, top 3 key insights, data quality score & charts, descriptive statistics, "
        "correlation heatmap, cleaning audit log, and all 22 calculated analytical question answers."
    )
    if st.button("📄 Generate PDF Report", type="primary", key="ex_gen_pdf"):
        with st.spinner("Generating executive PDF report with embedded charts and Q1–Q22 findings..."):
            active_df = _get_active_df()
            qr = generate_quality_report(active_df)
            qa_res, resolved_m = answer_all_questions(active_df, column_mapping=st.session_state.custom_col_mapping)
            top3 = generate_top_three_insights(active_df, column_mapping=resolved_m)
            pdf_bytes = generate_pdf_report(
                df=active_df,
                dataset_name=meta.get("filename", "dataset"),
                quality_report=qr,
                cleaning_log=st.session_state.cleaning_log,
                qa_results=qa_res,
                top_insights=top3,
                active_version=st.session_state.active_view,
                logo_path=LOGO_PATH,
            )
            st.session_state["_generated_pdf"] = pdf_bytes
            st.success(f"PDF report generated ({format_bytes(len(pdf_bytes))})!")

    if "_generated_pdf" in st.session_state:
        st.download_button(
            "⬇️ Download PDF Analysis Report",
            data=st.session_state["_generated_pdf"],
            file_name=f"{base_stem}_analysis_report_{stamp}.pdf",
            mime="application/pdf",
            type="primary",
            width="stretch",
            key="ex_dl_pdf",
        )

    st.markdown("---")
    st.markdown("### 4. Saved Visualizations Gallery")
    if not st.session_state.saved_charts:
        st.info("No charts saved yet. Open **Visualization Studio** and click **Save to Gallery** on any chart.")
    else:
        for idx, ch in enumerate(st.session_state.saved_charts):
            with st.container(border=True):
                gc1, gc2, gc3 = st.columns([2.2, 1, 1])
                gc1.markdown(f"**{ch['title']}**  \n<span style='color:#64748B;font-size:0.8rem;'>{ch['type']} · saved {ch['created']}</span>", unsafe_allow_html=True)
                gc2.download_button("PNG", data=ch["png"], file_name=f"{ch['filename']}_{idx}.png", mime="image/png", width="stretch", key=f"gal_png_{idx}")
                gc3.download_button("HTML", data=ch["html"], file_name=f"{ch['filename']}_{idx}.html", mime="text/html", width="stretch", key=f"gal_html_{idx}")
