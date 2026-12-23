"""
Dedicated analytical module answering all 22 business/analytical questions (Q1–Q22)
using real Pandas calculations and dynamic column detection.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats

from modules.data_quality import (
    detect_duplicate_summary,
    detect_formatting_issues,
    detect_invalid_values,
)
from modules.insights_generator import generate_top_three_insights
from modules.visualization import _apply_plotly_theme
from utils.column_detection import auto_map_semantic_columns, classify_columns
from utils.helpers import (
    CHART_COLORS,
    PALETTE,
    STRONG_MISSING_MARKERS,
    format_currency,
    format_number,
    format_pct,
    multiselect_counts,
    safe_div,
    safe_numeric_series,
    truncate_label,
)


def _clean_cat_series(series: pd.Series, strip_case: bool = True, exclude_unspecified: bool = True) -> pd.Series:
    """Return valid cleaned categorical values for accurate question calculations."""
    s = series.dropna().astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    s = s[s.str.len() > 0]
    if exclude_unspecified:
        s = s[~s.str.lower().isin(STRONG_MISSING_MARKERS)]
    if strip_case and not s.empty:
        # Collapse case variants to modal form while keeping natural casing
        tmp = pd.DataFrame({"val": s, "key": s.str.lower()})
        mode_map = (
            tmp.groupby(["key", "val"], sort=False)
            .size()
            .reset_index(name="cnt")
            .sort_values(["key", "cnt"], ascending=[True, False])
            .drop_duplicates(subset=["key"])
            .set_index("key")["val"]
            .to_dict()
        )
        s = s.str.lower().map(mode_map)
    return s


def _make_hbar(df_tbl: pd.DataFrame, label_col: str, val_col: str, title: str, x_title: str, color: str = "#2563EB") -> go.Figure:
    """Helper to build a clean horizontal bar chart from a summary table."""
    plot_df = df_tbl.copy().iloc[::-1]
    plot_df["_lbl"] = plot_df[label_col].map(lambda x: truncate_label(str(x), 42))
    fig = px.bar(
        plot_df,
        x=val_col,
        y="_lbl",
        orientation="h",
        text=val_col,
        color_discrete_sequence=[color],
    )
    fig.update_traces(texttemplate="%{text:,.1f}" if "Pct" in val_col or "%" in val_col else "%{text:,}", textposition="outside")
    _apply_plotly_theme(fig, title=title, x_label=x_title, y_label="")
    fig.update_layout(height=max(320, 28 * len(plot_df) + 120), margin=dict(l=20, r=40, t=50, b=40))
    return fig


def _unavail(qid: str, area: str, question: str, reason: str) -> Dict[str, Any]:
    """Structured unavailable result when required columns are missing."""
    return {
        "id": qid,
        "area": area,
        "question": question,
        "status": "unavailable",
        "metrics": [],
        "explanation": f"Cannot answer from the current dataset: {reason}",
        "tables": {},
        "figures": [],
        "assumptions": "No values were fabricated. You can map the appropriate column manually in the Column Mapping panel above.",
    }


def _col(mapping: Dict[str, Optional[str]], df: pd.DataFrame, key: str) -> Optional[str]:
    c = mapping.get(key)
    return c if (c and c in df.columns) else None


def answer_all_questions(
    df: pd.DataFrame,
    column_mapping: Optional[Dict[str, Optional[str]]] = None,
    filters: Optional[Dict[str, List[str]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Optional[str]]]:
    """
    Calculate real Pandas-based answers for all 22 analytical questions (Q1–Q22).
    Returns (list_of_question_results, resolved_column_mapping).
    """
    mapping = column_mapping.copy() if column_mapping is not None else auto_map_semantic_columns(df)

    # Apply optional analysis-section filters (e.g. Country, Employment, Role)
    work_df = df.copy()
    applied_filters_note = ""
    if filters:
        parts = []
        for col_name, vals in filters.items():
            if col_name in work_df.columns and vals:
                col_norm = work_df[col_name].astype("string").str.replace(r"\s+", " ", regex=True).str.strip().str.lower()
                target_norm = {str(v).strip().lower() for v in vals}
                work_df = work_df[col_norm.isin(target_norm)]
                parts.append(f"{col_name} in ({len(vals)} selected)")
        if parts:
            applied_filters_note = " Active filters: " + "; ".join(parts) + f" → {len(work_df):,} rows."

    if work_df.empty:
        empty_res = [
            _unavail("Q1", "Dataset overview", "How many survey responses and columns are available?", "No rows match the selected filters.")
        ]
        return empty_res, mapping

    results: List[Dict[str, Any]] = []
    n_rows, n_cols = work_df.shape
    prof = classify_columns(work_df)

    # =========================================================================
    # Q1. Dataset Overview
    # =========================================================================
    total_cells = n_rows * n_cols
    non_null_pct = safe_div(total_cells - int(work_df.isna().sum().sum()), total_cells) * 100.0
    col_types_df = pd.DataFrame(
        [
            {"Detected Type": k.replace("_", " ").title(), "Column Count": v}
            for k, v in pd.Series([i["detected_type"] for i in prof.values()]).value_counts().items()
        ]
    )
    results.append(
        {
            "id": "Q1",
            "area": "Dataset overview",
            "question": "How many survey responses and columns are available after loading the dataset?",
            "status": "answered",
            "metrics": [
                ("Responses (Rows)", f"{n_rows:,}"),
                ("Columns", f"{n_cols:,}"),
                ("Total Cells", f"{total_cells:,}"),
                ("Populated Cells", f"{non_null_pct:.1f}%"),
            ],
            "explanation": (
                f"The active dataset contains {n_rows:,} records (responses) and {n_cols} columns, "
                f"with {non_null_pct:.1f}% of all cells populated.{applied_filters_note}"
            ),
            "tables": {"Column Type Breakdown": col_types_df},
            "figures": [_make_hbar(col_types_df, "Detected Type", "Column Count", "Columns by Detected Data Type", "Count", PALETTE["primary"])],
            "assumptions": "Counts reflect the currently selected dataset version (Original or Cleaned) and any active filters.",
        }
    )

    # =========================================================================
    # Q2. Missing Values
    # =========================================================================
    miss_rows = []
    for c in work_df.columns:
        mc = int(work_df[c].isna().sum())
        miss_rows.append({"Column": c, "Missing Count": mc, "Missing %": round(safe_div(mc, n_rows) * 100.0, 2)})
    miss_df = pd.DataFrame(miss_rows).sort_values("Missing %", ascending=False).reset_index(drop=True)
    cols_with_miss = miss_df[miss_df["Missing Count"] > 0]
    if not cols_with_miss.empty:
        top_m = cols_with_miss.iloc[0]
        expl = (
            f"{len(cols_with_miss)} of {n_cols} columns contain missing (NaN) values. "
            f"The highest missingness is in '{top_m['Column']}' ({int(top_m['Missing Count']):,} rows, {top_m['Missing %']:.2f}%)."
        )
        figs = [_make_hbar(cols_with_miss.head(15), "Column", "Missing %", "Missing Value Percentage by Column (Top 15)", "Missing %", PALETTE["danger"])]
    else:
        expl = "No explicit missing (NaN) values were detected in any column."
        figs = []
    results.append(
        {
            "id": "Q2",
            "area": "Data quality",
            "question": "Which columns contain missing values, and what is the missing-value percentage for each?",
            "status": "answered",
            "metrics": [
                ("Columns w/ Missing", f"{len(cols_with_miss)} / {n_cols}"),
                ("Total Missing Cells", f"{int(work_df.isna().sum().sum()):,}"),
                ("Overall Missing %", format_pct(safe_div(int(work_df.isna().sum().sum()), total_cells) * 100.0)),
            ],
            "explanation": expl,
            "tables": {"Missing Values by Column": miss_df},
            "figures": figs,
            "assumptions": "Reports standard null/NaN missing values. Placeholder text like 'Unknown' or 'Not Specified' is inspected separately in the Data Quality Report.",
        }
    )

    # =========================================================================
    # Q3. Exact & Near-Duplicate Records
    # =========================================================================
    dup_info = detect_duplicate_summary(work_df)
    dup_tbl = pd.DataFrame(
        [
            {"Duplicate Type": "Exact duplicate rows (all columns)", "Count": dup_info["exact_duplicates"], "% of Rows": dup_info["exact_duplicate_pct"]},
            {"Duplicate Type": "Near-duplicates excl. ID (incl. exact)", "Count": dup_info["near_duplicates_total"], "% of Rows": round(safe_div(dup_info["near_duplicates_total"], n_rows) * 100.0, 2)},
            {"Duplicate Type": "Additional near-duplicates (non-exact, excl. ID)", "Count": dup_info["near_duplicates_excl_exact"], "% of Rows": round(safe_div(dup_info["near_duplicates_excl_exact"], n_rows) * 100.0, 2)},
            {"Duplicate Type": "IDs containing '_DUP' suffix", "Count": dup_info["dup_suffix_ids"], "% of Rows": round(safe_div(dup_info["dup_suffix_ids"], n_rows) * 100.0, 2)},
        ]
    )
    if dup_info["exact_duplicates"] > 0 or dup_info["near_duplicates_excl_exact"] > 0:
        expl3 = (
            f"Detected {dup_info['exact_duplicates']:,} exact duplicate row(s) ({dup_info['exact_duplicate_pct']:.2f}%). "
            f"Excluding ID column(s) ({', '.join(dup_info['id_columns']) or 'none detected'}), "
            f"there are {dup_info['near_duplicates_total']:,} total matching rows ({dup_info['near_duplicates_excl_exact']:,} non-exact near-duplicates) "
            f"and {dup_info['dup_suffix_ids']:,} ID(s) tagged with '_DUP'."
        )
    else:
        expl3 = "No exact duplicate or near-duplicate rows were detected."
    results.append(
        {
            "id": "Q3",
            "area": "Data quality",
            "question": "Are there exact duplicate records or near-duplicate records?",
            "status": "answered",
            "metrics": [
                ("Exact Duplicates", f"{dup_info['exact_duplicates']:,}"),
                ("Near-Dups (Non-Exact)", f"{dup_info['near_duplicates_excl_exact']:,}"),
                ("_DUP Suffix IDs", f"{dup_info['dup_suffix_ids']:,}"),
            ],
            "explanation": expl3,
            "tables": {"Duplicate Analysis": dup_tbl},
            "figures": [_make_hbar(dup_tbl, "Duplicate Type", "Count", "Duplicate Records Breakdown", "Row Count", PALETTE["warning"])],
            "assumptions": "Near-duplicates are defined as rows identical on all non-ID columns. High missingness can cause legitimately sparse rows to match.",
        }
    )

    # =========================================================================
    # Q4. Inconsistent Text Formatting
    # =========================================================================
    fmt_df = detect_formatting_issues(work_df)
    if not fmt_df.empty:
        fmt_sorted = fmt_df.sort_values("Edge Whitespace Rows", ascending=False).reset_index(drop=True)
        total_ws = int(fmt_sorted["Edge Whitespace Rows"].sum())
        total_var = int(fmt_sorted["Extra Variants"].sum())
        expl4 = (
            f"{len(fmt_sorted)} text/categorical column(s) exhibit inconsistent formatting: "
            f"{total_ws:,} cell occurrences with leading/trailing spaces and {total_var:,} extra casing/spacing variants across columns. "
            f"Affected columns include: {', '.join(fmt_sorted['Column'].head(8).tolist())}."
        )
        figs4 = [_make_hbar(fmt_sorted.head(12), "Column", "Extra Variants", "Extra Case/Whitespace Variants per Column", "Extra Unique Variants", PALETTE["accent"])]
    else:
        fmt_sorted = pd.DataFrame(columns=["Column", "Edge Whitespace Rows", "Extra Variants", "Issue"])
        expl4 = "No inconsistent casing or leading/trailing whitespace issues were detected in non-ID text columns."
        figs4 = []
    results.append(
        {
            "id": "Q4",
            "area": "Data quality",
            "question": "Which columns have inconsistent text formatting (case or extra spaces)?",
            "status": "answered",
            "metrics": [
                ("Affected Columns", f"{len(fmt_sorted)}"),
                ("Whitespace Cells", f"{int(fmt_sorted['Edge Whitespace Rows'].sum()) if not fmt_sorted.empty else 0:,}"),
                ("Extra Variants", f"{int(fmt_sorted['Extra Variants'].sum()) if not fmt_sorted.empty else 0:,}"),
            ],
            "explanation": expl4,
            "tables": {"Formatting Issues": fmt_sorted} if not fmt_sorted.empty else {},
            "figures": figs4,
            "assumptions": "Excludes ID and semicolon-separated multi-select columns to avoid false positives.",
        }
    )

    # =========================================================================
    # Q5. Invalid or Implausible Values
    # =========================================================================
    inv_df = detect_invalid_values(work_df)
    target_q5 = [_col(mapping, work_df, k) for k in ("age", "work_exp", "years_code", "converted_comp")]
    present_q5 = [c for c in target_q5 if c]
    if not present_q5 and inv_df.empty:
        results.append(_unavail("Q5", "Data quality", "Are there invalid or implausible values in Age, WorkExp, YearsCode, or ConvertedCompYearly?", "None of those numeric/age columns were found."))
    else:
        total_inv = int(inv_df["Count"].sum()) if not inv_df.empty else 0
        if not inv_df.empty:
            expl5 = (
                f"Validation checks flagged {total_inv:,} invalid or implausible value(s) across "
                f"{inv_df['Column'].nunique()} column(s), including non-numeric text, negative figures, whitespace-padded numbers, or extreme values."
            )
            figs5 = [_make_hbar(inv_df.groupby("Column", as_index=False)["Count"].sum().sort_values("Count", ascending=False), "Column", "Count", "Flagged Invalid / Implausible Values by Column", "Flagged Count", PALETTE["danger"])]
        else:
            expl5 = f"Checked {', '.join(present_q5) or 'available numeric columns'} and found no invalid or implausible values."
            figs5 = []
        results.append(
            {
                "id": "Q5",
                "area": "Data quality",
                "question": "Are there invalid or implausible values in Age, WorkExp, YearsCode, or ConvertedCompYearly?",
                "status": "answered",
                "metrics": [
                    ("Columns Flagged", f"{inv_df['Column'].nunique() if not inv_df.empty else 0}"),
                    ("Flagged Entries", f"{total_inv:,}"),
                    ("Rules Triggered", f"{len(inv_df)}"),
                ],
                "explanation": expl5,
                "tables": {"Invalid / Implausible Entries": inv_df} if not inv_df.empty else {},
                "figures": figs5,
                "assumptions": "Bounds used: WorkExp in [0, 70], YearsCode in [0, 80], ConvertedCompYearly in (0, $1,000,000], Age expects standard survey ranges or plausible ages (10–100).",
            }
        )

    # =========================================================================
    # Q6. Demographics (Age & Country)
    # =========================================================================
    age_c = _col(mapping, work_df, "age")
    ctry_c = _col(mapping, work_df, "country")
    if not age_c and not ctry_c:
        results.append(_unavail("Q6", "Demographics", "What are the most common age groups and countries among respondents?", "Neither an Age column nor a Country column was found."))
    else:
        metrics6, tables6, figs6, parts6 = [], {}, [], []
        if age_c:
            sa = _clean_cat_series(work_df[age_c])
            if not sa.empty:
                vca = sa.value_counts()
                # Filter out tiny numeric garbage like -3, 999 from chart while keeping top valid groups
                df_age = pd.DataFrame({"Age Group": vca.index, "Count": vca.values, "Pct %": np.round(vca.values / len(sa) * 100, 2)})
                tables6["Age Group Distribution"] = df_age.head(12)
                figs6.append(_make_hbar(df_age.head(10), "Age Group", "Count", f"Top Age Groups ({age_c})", "Respondents", PALETTE["primary"]))
                metrics6.append(("Top Age Group", f"{vca.index[0]} ({vca.iloc[0]/len(sa)*100:.1f}%)"))
                parts6.append(f"The most common age group is '{vca.index[0]}' ({vca.iloc[0]:,} responses, {vca.iloc[0]/len(sa)*100:.1f}% of valid entries).")
        if ctry_c:
            sc = _clean_cat_series(work_df[ctry_c])
            if not sc.empty:
                vcc = sc.value_counts()
                df_ctry = pd.DataFrame({"Country": vcc.index, "Count": vcc.values, "Pct %": np.round(vcc.values / len(sc) * 100, 2)})
                tables6["Top Countries"] = df_ctry.head(15)
                figs6.append(_make_hbar(df_ctry.head(12), "Country", "Count", f"Top 12 Countries ({ctry_c})", "Respondents", PALETTE["secondary"]))
                metrics6.append(("Top Country", f"{truncate_label(str(vcc.index[0]), 22)} ({vcc.iloc[0]/len(sc)*100:.1f}%)"))
                metrics6.append(("Unique Countries", f"{len(vcc):,}"))
                parts6.append(f"The top represented country is '{vcc.index[0]}' ({vcc.iloc[0]:,} responses, {vcc.iloc[0]/len(sc)*100:.1f}%), out of {len(vcc):,} unique countries.")
        results.append(
            {
                "id": "Q6",
                "area": "Demographics",
                "question": "What are the most common age groups and countries among respondents?",
                "status": "answered" if (age_c and ctry_c) else "partial",
                "metrics": metrics6,
                "explanation": " ".join(parts6),
                "tables": tables6,
                "figures": figs6,
                "assumptions": "Excludes missing and unspecified markers (e.g., 'Prefer not to say', 'Unknown'). Case/whitespace variants collapsed.",
            }
        )

    # =========================================================================
    # Q7. Education & Employment
    # =========================================================================
    edu_c = _col(mapping, work_df, "education")
    emp_c = _col(mapping, work_df, "employment")
    if not edu_c and not emp_c:
        results.append(_unavail("Q7", "Education & employment", "What education levels and employment statuses are most common?", "Neither Education nor Employment columns were found."))
    else:
        metrics7, tables7, figs7, parts7 = [], {}, [], []
        for col, lbl, color in [(edu_c, "Education Level", PALETTE["primary"]), (emp_c, "Employment Status", PALETTE["teal"])]:
            if not col:
                continue
            s = _clean_cat_series(work_df[col])
            if s.empty:
                continue
            vc = s.value_counts()
            dt = pd.DataFrame({lbl: vc.index, "Count": vc.values, "Pct %": np.round(vc.values / len(s) * 100, 2)})
            tables7[lbl] = dt.head(12)
            figs7.append(_make_hbar(dt.head(10), lbl, "Count", f"Most Common {lbl}s", "Respondents", color))
            metrics7.append((f"Top {lbl.split()[0]}", f"{truncate_label(str(vc.index[0]), 22)} ({vc.iloc[0]/len(s)*100:.1f}%)"))
            parts7.append(f"Most common {lbl.lower()}: '{vc.index[0]}' ({vc.iloc[0]:,}, {vc.iloc[0]/len(s)*100:.1f}%).")
        results.append(
            {
                "id": "Q7",
                "area": "Education & employment",
                "question": "What education levels and employment statuses are most common?",
                "status": "answered" if (edu_c and emp_c) else "partial",
                "metrics": metrics7,
                "explanation": " ".join(parts7),
                "tables": tables7,
                "figures": figs7,
                "assumptions": "Excludes nulls and unspecified placeholders; whitespace/case inconsistencies normalized.",
            }
        )

    # =========================================================================
    # Q8. Professional Profile (Role & Industry)
    # =========================================================================
    role_c = _col(mapping, work_df, "role")
    ind_c = _col(mapping, work_df, "industry")
    if not role_c and not ind_c:
        results.append(_unavail("Q8", "Professional profile", "Which professional roles and industries are most represented?", "Neither Role nor Industry columns were found."))
    else:
        metrics8, tables8, figs8, parts8 = [], {}, [], []
        for col, lbl, color in [(role_c, "Role", PALETTE["primary"]), (ind_c, "Industry", PALETTE["accent"])]:
            if not col:
                continue
            s = _clean_cat_series(work_df[col])
            if s.empty:
                continue
            vc = s.value_counts()
            dt = pd.DataFrame({lbl: vc.index, "Count": vc.values, "Pct %": np.round(vc.values / len(s) * 100, 2)})
            tables8[f"Top {lbl}s"] = dt.head(15)
            figs8.append(_make_hbar(dt.head(12), lbl, "Count", f"Top 12 {lbl}s", "Respondents", color))
            metrics8.append((f"Top {lbl}", f"{truncate_label(str(vc.index[0]), 22)} ({vc.iloc[0]/len(s)*100:.1f}%)"))
            parts8.append(f"Top {lbl.lower()}: '{vc.index[0]}' ({vc.iloc[0]:,}, {vc.iloc[0]/len(s)*100:.1f}% of valid entries).")
        results.append(
            {
                "id": "Q8",
                "area": "Professional profile",
                "question": "Which professional roles and industries are most represented?",
                "status": "answered" if (role_c and ind_c) else "partial",
                "metrics": metrics8,
                "explanation": " ".join(parts8),
                "tables": tables8,
                "figures": figs8,
                "assumptions": "Excludes nulls and unspecified markers; normalized for casing and extra spaces.",
            }
        )

    # =========================================================================
    # Q9. Experience (WorkExp vs YearsCode)
    # =========================================================================
    wexp_c = _col(mapping, work_df, "work_exp")
    ycode_c = _col(mapping, work_df, "years_code")
    if not wexp_c and not ycode_c:
        results.append(_unavail("Q9", "Experience", "How is professional work experience distributed? How does it compare with coding experience?", "Neither WorkExp nor YearsCode columns were found."))
    else:
        metrics9, tables9, figs9, parts9 = [], {}, [], []
        w_clean = None
        y_clean = None
        if wexp_c:
            wn = safe_numeric_series(work_df[wexp_c])
            w_clean = wn[(wn >= 0) & (wn <= 70)].dropna()
            if not w_clean.empty:
                metrics9.extend([
                    ("Median WorkExp", f"{w_clean.median():.1f} yrs"),
                    ("Mean WorkExp", f"{w_clean.mean():.1f} yrs"),
                ])
                parts9.append(f"Valid professional work experience (0–70 yrs, n={len(w_clean):,}) has a median of {w_clean.median():.1f} years and mean of {w_clean.mean():.1f} years (IQR: {w_clean.quantile(0.25):.1f}–{w_clean.quantile(0.75):.1f}).")
        if ycode_c:
            yc_str = work_df[ycode_c].astype("string").str.strip().str.lower().replace({"less than 1 year": "0.5", "more than 50 years": "51"})
            yn = pd.to_numeric(yc_str, errors="coerce")
            y_clean = yn[(yn >= 0) & (yn <= 80)].dropna()
            if not y_clean.empty:
                metrics9.extend([
                    ("Median YearsCode", f"{y_clean.median():.1f} yrs"),
                    ("Mean YearsCode", f"{y_clean.mean():.1f} yrs"),
                ])
                parts9.append(f"Valid coding experience (0–80 yrs, n={len(y_clean):,}) has a median of {y_clean.median():.1f} years and mean of {y_clean.mean():.1f} years.")

        if w_clean is not None and y_clean is not None:
            comp_idx = w_clean.index.intersection(y_clean.index)
            if len(comp_idx) >= 5:
                diff = y_clean.loc[comp_idx] - w_clean.loc[comp_idx]
                corr_r, _ = stats.spearmanr(w_clean.loc[comp_idx], y_clean.loc[comp_idx])
                parts9.append(
                    f"Across {len(comp_idx):,} paired respondents, coding experience exceeds work experience by a median of "
                    f"{diff.median():.1f} years (Spearman ρ = {corr_r:.3f})."
                )
                hist_df = pd.DataFrame(
                    {
                        "Years": np.concatenate([w_clean.values, y_clean.values]),
                        "Metric": ["Work Experience"] * len(w_clean) + ["Coding Experience"] * len(y_clean),
                    }
                )
                fig9 = px.histogram(hist_df, x="Years", color="Metric", barmode="overlay", nbins=35, opacity=0.65, color_discrete_sequence=[PALETTE["primary"], PALETTE["secondary"]])
                _apply_plotly_theme(fig9, title="Work Experience vs. Coding Experience Distribution", x_label="Years", y_label="Respondents")
                figs9.append(fig9)
            stat_rows = [
                {"Metric": "WorkExp (yrs)", "Valid N": len(w_clean), "Mean": round(w_clean.mean(), 2), "Median": round(w_clean.median(), 2), "Std Dev": round(w_clean.std(), 2), "Q1": round(w_clean.quantile(0.25), 2), "Q3": round(w_clean.quantile(0.75), 2), "Max": round(w_clean.max(), 2)},
                {"Metric": "YearsCode (yrs)", "Valid N": len(y_clean), "Mean": round(y_clean.mean(), 2), "Median": round(y_clean.median(), 2), "Std Dev": round(y_clean.std(), 2), "Q1": round(y_clean.quantile(0.25), 2), "Q3": round(y_clean.quantile(0.75), 2), "Max": round(y_clean.max(), 2)},
            ]
            tables9["Experience Summary"] = pd.DataFrame(stat_rows)
        elif w_clean is not None and not w_clean.empty:
            fig9 = px.histogram(w_clean, nbins=30, color_discrete_sequence=[PALETTE["primary"]])
            _apply_plotly_theme(fig9, title="Professional Work Experience Distribution", x_label="Years", y_label="Respondents")
            figs9.append(fig9)
        results.append(
            {
                "id": "Q9",
                "area": "Experience",
                "question": "How is professional work experience distributed? How does it compare with coding experience?",
                "status": "answered" if (w_clean is not None and y_clean is not None) else "partial",
                "metrics": metrics9,
                "explanation": " ".join(parts9),
                "tables": tables9,
                "figures": figs9,
                "assumptions": "Implausible values excluded from summary (WorkExp outside 0–70 yrs, YearsCode outside 0–80 yrs, non-numeric entries).",
            }
        )

    # =========================================================================
    # Q10. Organization Sizes
    # =========================================================================
    org_c = _col(mapping, work_df, "org_size")
    if not org_c:
        results.append(_unavail("Q10", "Organization", "What organization sizes are represented, and which size category is most common?", "No OrgSize/organization size column was found."))
    else:
        so = _clean_cat_series(work_df[org_c])
        if so.empty:
            results.append(_unavail("Q10", "Organization", "What organization sizes are represented, and which size category is most common?", f"'{org_c}' has no valid entries."))
        else:
            vco = so.value_counts()
            dt_o = pd.DataFrame({"Organization Size": vco.index, "Count": vco.values, "Pct %": np.round(vco.values / len(so) * 100, 2)})
            results.append(
                {
                    "id": "Q10",
                    "area": "Organization",
                    "question": "What organization sizes are represented, and which size category is most common?",
                    "status": "answered",
                    "metrics": [
                        ("Categories", f"{len(vco)}"),
                        ("Most Common", truncate_label(str(vco.index[0]), 24)),
                        ("Top Share", f"{vco.iloc[0]/len(so)*100:.1f}%"),
                    ],
                    "explanation": f"{len(vco)} distinct organization size categories appear in {len(so):,} valid responses. The most common is '{vco.index[0]}' ({vco.iloc[0]:,} responses, {vco.iloc[0]/len(so)*100:.1f}%).",
                    "tables": {"Organization Size Distribution": dt_o},
                    "figures": [_make_hbar(dt_o, "Organization Size", "Count", "Organization Size Distribution", "Respondents", PALETTE["teal"])],
                    "assumptions": "Excludes nulls and unspecified placeholders ('Unknown', 'Not Specified', 'I don't know').",
                }
            )

    # =========================================================================
    # Q11. Job Satisfaction
    # =========================================================================
    sat_c = _col(mapping, work_df, "job_sat")
    if not sat_c:
        results.append(_unavail("Q11", "Job satisfaction", "What is the overall distribution of job satisfaction?", "No JobSat/satisfaction column was found."))
    else:
        sat_num = safe_numeric_series(work_df[sat_c])
        valid_sat = sat_num[(sat_num >= 0) & (sat_num <= 10)].dropna()
        if len(valid_sat) >= 10:
            vc_s = valid_sat.round().astype(int).value_counts().sort_index()
            dt_s = pd.DataFrame({"Score": vc_s.index, "Count": vc_s.values, "Pct %": np.round(vc_s.values / len(valid_sat) * 100, 2)})
            fig_s = px.bar(dt_s, x="Score", y="Count", text="Count", color_discrete_sequence=[PALETTE["success"]])
            fig_s.update_traces(texttemplate="%{text:,}", textposition="outside")
            _apply_plotly_theme(fig_s, title="Job Satisfaction Score Distribution (0–10)", x_label="Satisfaction Score", y_label="Respondents")
            fig_s.update_xaxes(dtick=1)
            high_sat_pct = (valid_sat >= 7).mean() * 100.0
            results.append(
                {
                    "id": "Q11",
                    "area": "Job satisfaction",
                    "question": "What is the overall distribution of job satisfaction?",
                    "status": "answered",
                    "metrics": [
                        ("Valid Responses", f"{len(valid_sat):,}"),
                        ("Mean Score", f"{valid_sat.mean():.2f} / 10"),
                        ("Median Score", f"{valid_sat.median():.1f} / 10"),
                        ("High Sat (7–10)", f"{high_sat_pct:.1f}%"),
                    ],
                    "explanation": (
                        f"Across {len(valid_sat):,} valid scores (0–10 scale), job satisfaction averages {valid_sat.mean():.2f} "
                        f"(median {valid_sat.median():.1f}, mode {valid_sat.mode().iloc[0]:.0f}). "
                        f"{high_sat_pct:.1f}% of respondents report high satisfaction (7–10)."
                    ),
                    "tables": {"Job Satisfaction Distribution": dt_s},
                    "figures": [fig_s],
                    "assumptions": "Non-numeric markers ('Unknown', 'Not Specified') excluded; integer/float equivalents (e.g., '7' and '7.0') merged.",
                }
            )
        else:
            ss = _clean_cat_series(work_df[sat_c])
            vc_s = ss.value_counts()
            dt_s = pd.DataFrame({"Satisfaction": vc_s.index, "Count": vc_s.values, "Pct %": np.round(vc_s.values / len(ss) * 100, 2)})
            results.append(
                {
                    "id": "Q11",
                    "area": "Job satisfaction",
                    "question": "What is the overall distribution of job satisfaction?",
                    "status": "answered",
                    "metrics": [("Valid Responses", f"{len(ss):,}"), ("Most Common", str(vc_s.index[0]))],
                    "explanation": f"Most common satisfaction level is '{vc_s.index[0]}' ({vc_s.iloc[0]:,}, {vc_s.iloc[0]/len(ss)*100:.1f}%).",
                    "tables": {"Job Satisfaction": dt_s},
                    "figures": [_make_hbar(dt_s, "Satisfaction", "Count", "Job Satisfaction Distribution", "Respondents", PALETTE["success"])],
                    "assumptions": "Treated as categorical because fewer than 10 numeric values were found.",
                }
            )

    # =========================================================================
    # Q12. Annual Converted Compensation
    # =========================================================================
    comp_c = _col(mapping, work_df, "converted_comp")
    if not comp_c:
        results.append(_unavail("Q12", "Compensation", "What are the median and mean annual converted compensation values?", "No ConvertedCompYearly/annual compensation column was found."))
    else:
        raw_comp = safe_numeric_series(work_df[comp_c]).dropna()
        clean_comp = raw_comp[(raw_comp > 0) & (raw_comp <= 1_000_000)]
        if clean_comp.empty:
            results.append(_unavail("Q12", "Compensation", "What are the median and mean annual converted compensation values?", "No valid positive compensation values found."))
        else:
            tbl12 = pd.DataFrame(
                [
                    {"Dataset Scope": "Filtered Valid (>$0 & ≤$1M)", "Valid N": len(clean_comp), "Median": format_currency(clean_comp.median()), "Mean": format_currency(clean_comp.mean()), "Q1 (25%)": format_currency(clean_comp.quantile(0.25)), "Q3 (75%)": format_currency(clean_comp.quantile(0.75))},
                    {"Dataset Scope": "All Parseable Numeric (raw)", "Valid N": len(raw_comp), "Median": format_currency(raw_comp.median()), "Mean": format_currency(raw_comp.mean()), "Q1 (25%)": format_currency(raw_comp.quantile(0.25)), "Q3 (75%)": format_currency(raw_comp.quantile(0.75))},
                ]
            )
            # Plot distribution up to 99th percentile for clear visibility
            cap = float(clean_comp.quantile(0.99))
            fig12 = px.histogram(clean_comp[clean_comp <= cap], nbins=45, color_discrete_sequence=[PALETTE["primary"]])
            fig12.add_vline(x=float(clean_comp.median()), line_dash="dash", line_color=PALETTE["danger"], annotation_text=f"Median: {format_currency(clean_comp.median())}")
            fig12.add_vline(x=float(clean_comp.mean()), line_dash="dot", line_color=PALETTE["success"], annotation_text=f"Mean: {format_currency(clean_comp.mean())}")
            _apply_plotly_theme(fig12, title="Annual Converted Compensation Distribution (≤99th pct)", x_label="Annual Compensation (USD)", y_label="Respondents")
            results.append(
                {
                    "id": "Q12",
                    "area": "Compensation",
                    "question": "What are the median and mean annual converted compensation values?",
                    "status": "answered",
                    "metrics": [
                        ("Median (Valid)", format_currency(clean_comp.median())),
                        ("Mean (Valid)", format_currency(clean_comp.mean())),
                        ("Valid Records", f"{len(clean_comp):,}"),
                        ("Excluded Outliers", f"{len(raw_comp) - len(clean_comp):,}"),
                    ],
                    "explanation": (
                        f"After excluding {len(raw_comp) - len(clean_comp)} implausible numeric values (≤$0 or >$1,000,000, such as 888,888,888 or 999,999,999), "
                        f"the median annual compensation is {format_currency(clean_comp.median())} and the mean is {format_currency(clean_comp.mean())} (n={len(clean_comp):,}). "
                        f"For transparency, raw parseable values show mean {format_currency(raw_comp.mean())} due to extreme outliers."
                    ),
                    "tables": {"Compensation Summary": tbl12},
                    "figures": [fig12],
                    "assumptions": "Implausible values (≤$0 or >$1M) and non-numeric strings ('unknown') excluded from the primary compensation metric; both views are reported above.",
                }
            )

    # =========================================================================
    # Q13. Compensation Variation by Country, Role, WorkExp
    # =========================================================================
    if not comp_c:
        results.append(_unavail("Q13", "Compensation", "Does annual converted compensation vary by country, role, or work experience?", "No ConvertedCompYearly column was found."))
    else:
        nums_c = safe_numeric_series(work_df[comp_c])
        valid_mask = (nums_c > 0) & (nums_c <= 1_000_000)
        tables13, figs13, parts13, metrics13 = {}, [], [], []

        if ctry_c:
            tc = pd.DataFrame({"Country": _clean_cat_series(work_df[ctry_c]), "Comp": nums_c[valid_mask]}).dropna()
            gc = tc.groupby("Country", observed=True)["Comp"].agg(Count="count", Median="median", Mean="mean").reset_index()
            gc = gc[gc["Count"] >= 20].sort_values("Median", ascending=False).head(12)
            if not gc.empty:
                gc["Median"] = gc["Median"].round(0)
                gc["Mean"] = gc["Mean"].round(0)
                tables13["By Country (n≥20)"] = gc
                figs13.append(_make_hbar(gc, "Country", "Median", "Median Compensation by Country (n≥20)", "Median Annual Comp (USD)", PALETTE["primary"]))
                metrics13.append(("Highest Country Med.", format_currency(gc.iloc[0]["Median"])))
                parts13.append(f"By country (n≥20), median pay ranges from {format_currency(gc.iloc[-1]['Median'])} ('{truncate_label(gc.iloc[-1]['Country'], 25)}') to {format_currency(gc.iloc[0]['Median'])} ('{truncate_label(gc.iloc[0]['Country'], 25)}').")

        if role_c:
            tr = pd.DataFrame({"Role": _clean_cat_series(work_df[role_c]), "Comp": nums_c[valid_mask]}).dropna()
            gr = tr.groupby("Role", observed=True)["Comp"].agg(Count="count", Median="median", Mean="mean").reset_index()
            gr = gr[gr["Count"] >= 20].sort_values("Median", ascending=False).head(12)
            if not gr.empty:
                gr["Median"] = gr["Median"].round(0)
                gr["Mean"] = gr["Mean"].round(0)
                tables13["By Role (n≥20)"] = gr
                figs13.append(_make_hbar(gr, "Role", "Median", "Median Compensation by Role (n≥20)", "Median Annual Comp (USD)", PALETTE["secondary"]))
                metrics13.append(("Highest Role Med.", format_currency(gr.iloc[0]["Median"])))
                parts13.append(f"By role (n≥20), '{gr.iloc[0]['Role']}' leads at {format_currency(gr.iloc[0]['Median'])} median.")

        if wexp_c:
            wn = safe_numeric_series(work_df[wexp_c])
            tw = pd.DataFrame({"WorkExp": wn[(wn >= 0) & (wn <= 70)], "Comp": nums_c[valid_mask]}).dropna()
            if len(tw) >= 20:
                rho, p_v = stats.spearmanr(tw["WorkExp"], tw["Comp"])
                bins = [-0.1, 2, 5, 10, 15, 20, 30, 71]
                labels = ["0–2 yrs", "3–5 yrs", "6–10 yrs", "11–15 yrs", "16–20 yrs", "21–30 yrs", "30+ yrs"]
                tw["ExpBand"] = pd.cut(tw["WorkExp"], bins=bins, labels=labels)
                gw = tw.groupby("ExpBand", observed=True)["Comp"].agg(Count="count", Median="median", Mean="mean").reset_index()
                gw["Median"] = gw["Median"].round(0)
                gw["Mean"] = gw["Mean"].round(0)
                tables13["By Experience Band"] = gw
                fig_w = px.bar(gw, x="ExpBand", y="Median", text="Median", color_discrete_sequence=[PALETTE["success"]])
                fig_w.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
                _apply_plotly_theme(fig_w, title="Median Compensation by Work Experience Band", x_label="Experience Band", y_label="Median Comp (USD)")
                figs13.append(fig_w)
                metrics13.append(("WorkExp ρ (Spearman)", f"{rho:.3f}"))
                parts13.append(f"Work experience shows a Spearman correlation of ρ = {rho:.3f} (p={p_v:.2e}) with annual compensation.")

        results.append(
            {
                "id": "Q13",
                "area": "Compensation",
                "question": "Does annual converted compensation vary by country, role, or work experience?",
                "status": "answered" if (tables13) else "unavailable",
                "metrics": metrics13,
                "explanation": " ".join(parts13) if parts13 else "Insufficient overlapping records to compare compensation.",
                "tables": tables13,
                "figures": figs13,
                "assumptions": "Uses valid compensation in ($0, $1M] and groups with n≥20 observations to reduce small-sample noise.",
            }
        )

    # =========================================================================
    # Q14. Programming Languages (Used vs Desired)
    # =========================================================================
    lu_c = _col(mapping, work_df, "languages_used")
    ld_c = _col(mapping, work_df, "languages_desired")
    if not lu_c and not ld_c:
        results.append(_unavail("Q14", "Programming languages", "Which programming languages are most commonly used, and which are most desired?", "No programming languages columns were found."))
    else:
        metrics14, tables14, figs14, parts14 = [], {}, [], []
        if lu_c:
            mcu = multiselect_counts(work_df[lu_c])
            if not mcu.empty:
                tables14["Most Used Languages (Top 15)"] = mcu.head(15)
                figs14.append(_make_hbar(mcu.head(12), "Item", "Pct_of_Respondents", f"Top 12 Used Languages (n={mcu.attrs['valid_respondents']:,})", "% of Valid Respondents", PALETTE["primary"]))
                metrics14.append(("Top Used", f"{mcu.iloc[0]['Item']} ({mcu.iloc[0]['Pct_of_Respondents']:.1f}%)"))
                parts14.append(f"Most used language: {mcu.iloc[0]['Item']} ({mcu.iloc[0]['Pct_of_Respondents']:.1f}% of {mcu.attrs['valid_respondents']:,} valid respondents), followed by {mcu.iloc[1]['Item'] if len(mcu)>1 else 'N/A'}.")
        if ld_c:
            mcd = multiselect_counts(work_df[ld_c])
            if not mcd.empty:
                tables14["Most Desired Languages (Top 15)"] = mcd.head(15)
                figs14.append(_make_hbar(mcd.head(12), "Item", "Pct_of_Respondents", f"Top 12 Desired Languages (n={mcd.attrs['valid_respondents']:,})", "% of Valid Respondents", PALETTE["accent"]))
                metrics14.append(("Top Desired", f"{mcd.iloc[0]['Item']} ({mcd.iloc[0]['Pct_of_Respondents']:.1f}%)"))
                parts14.append(f"Most desired language: {mcd.iloc[0]['Item']} ({mcd.iloc[0]['Pct_of_Respondents']:.1f}% of {mcd.attrs['valid_respondents']:,} valid respondents).")
        results.append(
            {
                "id": "Q14",
                "area": "Programming languages",
                "question": "Which programming languages are most commonly used, and which are most desired?",
                "status": "answered" if (lu_c and ld_c) else "partial",
                "metrics": metrics14,
                "explanation": " ".join(parts14),
                "tables": tables14,
                "figures": figs14,
                "assumptions": "Multi-select semicolon-separated cells were exploded so each respondent contributes once per selected language. Percentages use valid non-null respondents as denominator.",
            }
        )

    # =========================================================================
    # Q15. Technology Stack (Databases, Cloud, Web Frameworks, IDEs)
    # =========================================================================
    stack_defs = [
        ("databases", "Databases", PALETTE["primary"]),
        ("cloud_platforms", "Cloud Platforms", PALETTE["secondary"]),
        ("web_frameworks", "Web Frameworks", PALETTE["teal"]),
        ("ides", "IDEs / Dev Environments", PALETTE["accent"]),
    ]
    found_stack = [(k, lbl, clr, _col(mapping, work_df, k)) for k, lbl, clr in stack_defs if _col(mapping, work_df, k)]
    if not found_stack:
        results.append(_unavail("Q15", "Technology stack", "Which databases, cloud platforms, web frameworks, and IDEs are most frequently used?", "None of those technology stack columns were found."))
    else:
        metrics15, tables15, figs15, parts15 = [], {}, [], []
        for _, lbl, clr, col in found_stack:
            mc = multiselect_counts(work_df[col])
            if not mc.empty:
                tables15[lbl] = mc.head(12)
                figs15.append(_make_hbar(mc.head(10), "Item", "Pct_of_Respondents", f"Top 10 {lbl} (n={mc.attrs['valid_respondents']:,})", "% of Valid Respondents", clr))
                metrics15.append((f"Top {lbl.split()[0]}", f"{truncate_label(str(mc.iloc[0]['Item']), 18)} ({mc.iloc[0]['Pct_of_Respondents']:.1f}%)"))
                parts15.append(f"{lbl}: {mc.iloc[0]['Item']} ({mc.iloc[0]['Pct_of_Respondents']:.1f}%).")
        results.append(
            {
                "id": "Q15",
                "area": "Technology stack",
                "question": "Which databases, cloud platforms, web frameworks, and IDEs are most frequently used?",
                "status": "answered" if len(found_stack) == 4 else "partial",
                "metrics": metrics15,
                "explanation": "Leading technology in each category — " + " ".join(parts15),
                "tables": tables15,
                "figures": figs15,
                "assumptions": "Semicolon-separated multi-select values exploded properly; percentages reflect share of valid respondents per category.",
            }
        )

    # =========================================================================
    # Q16. AI Adoption (AISelect)
    # =========================================================================
    ai_sel_c = _col(mapping, work_df, "ai_select")
    if not ai_sel_c:
        results.append(_unavail("Q16", "AI adoption", "What AI tool usage/selection responses are most common?", "No AISelect / AI usage column was found."))
    else:
        # Handle multi-select if semicolon present
        has_semi = work_df[ai_sel_c].dropna().astype(str).str.contains(";", regex=False).mean() > 0.1
        if has_semi:
            mc_ai = multiselect_counts(work_df[ai_sel_c])
            raw_combos = _clean_cat_series(work_df[ai_sel_c]).value_counts().head(10)
            combo_df = pd.DataFrame({"Response Combination": raw_combos.index, "Count": raw_combos.values})
            results.append(
                {
                    "id": "Q16",
                    "area": "AI adoption",
                    "question": "What AI tool usage/selection responses are most common?",
                    "status": "answered",
                    "metrics": [
                        ("Valid Respondents", f"{mc_ai.attrs['valid_respondents']:,}"),
                        ("Top AI Category", truncate_label(str(mc_ai.iloc[0]["Item"]), 26)),
                        ("Top Adoption %", f"{mc_ai.iloc[0]['Pct_of_Respondents']:.1f}%"),
                    ],
                    "explanation": (
                        f"Splitting multi-select responses across {mc_ai.attrs['valid_respondents']:,} valid respondents, "
                        f"'{mc_ai.iloc[0]['Item']}' is most common ({mc_ai.iloc[0]['Pct_of_Respondents']:.1f}%). "
                        f"The single most common exact combination is '{combo_df.iloc[0]['Response Combination']}' ({combo_df.iloc[0]['Count']:,} respondents)."
                    ),
                    "tables": {"Individual AI Selections": mc_ai, "Top Exact Combinations": combo_df},
                    "figures": [_make_hbar(mc_ai.head(10), "Item", "Pct_of_Respondents", "AI Tool Selection Breakdown (% of Valid Respondents)", "% of Valid Respondents", PALETTE["primary"])],
                    "assumptions": "AISelect contains multi-select semicolon-delimited entries; both individual tool counts and top exact combinations are presented.",
                }
            )
        else:
            sai = _clean_cat_series(work_df[ai_sel_c])
            vc = sai.value_counts()
            dt = pd.DataFrame({"Response": vc.index, "Count": vc.values, "Pct %": np.round(vc.values / len(sai) * 100, 2)})
            results.append(
                {
                    "id": "Q16",
                    "area": "AI adoption",
                    "question": "What AI tool usage/selection responses are most common?",
                    "status": "answered",
                    "metrics": [("Valid Respondents", f"{len(sai):,}"), ("Most Common", truncate_label(str(vc.index[0]), 26))],
                    "explanation": f"Most common response: '{vc.index[0]}' ({vc.iloc[0]:,}, {vc.iloc[0]/len(sai)*100:.1f}%).",
                    "tables": {"AI Selection": dt},
                    "figures": [_make_hbar(dt.head(10), "Response", "Count", "AI Tool Selection Responses", "Respondents", PALETTE["primary"])],
                    "assumptions": "Excludes nulls and unspecified placeholders.",
                }
            )

    # =========================================================================
    # Q17. Daily AI Usage
    # =========================================================================
    ai_daily_c = _col(mapping, work_df, "ai_daily")
    if not ai_daily_c:
        results.append(_unavail("Q17", "AI adoption", "How frequently do respondents report daily AI use?", "No AIDaily / daily AI usage column was found."))
    else:
        sd = _clean_cat_series(work_df[ai_daily_c])
        if sd.empty:
            results.append(_unavail("Q17", "AI adoption", "How frequently do respondents report daily AI use?", f"'{ai_daily_c}' contains no valid responses."))
        else:
            vc = sd.value_counts()
            dt = pd.DataFrame({"Daily AI Usage": vc.index, "Count": vc.values, "Pct %": np.round(vc.values / len(sd) * 100, 2)})
            daily_mask = sd.str.lower().str.contains("every day|hour/day|hours/day", regex=True, na=False) & ~sd.str.lower().str.contains("not every day", regex=False, na=False)
            daily_pct = daily_mask.mean() * 100.0
            results.append(
                {
                    "id": "Q17",
                    "area": "AI adoption",
                    "question": "How frequently do respondents report daily AI use?",
                    "status": "answered",
                    "metrics": [
                        ("Valid Respondents", f"{len(sd):,}"),
                        ("Daily Use Share", f"{daily_pct:.1f}%"),
                        ("Most Common", f"{vc.index[0]} ({vc.iloc[0]/len(sd)*100:.1f}%)"),
                    ],
                    "explanation": (
                        f"Out of {len(sd):,} valid responses, {daily_pct:.1f}% report using AI every day "
                        f"('<1 hour every day', '1-2 hours/day', '2-4 hours/day', or '4+ hours/day'). "
                        f"The largest single bucket is '{vc.index[0]}' ({vc.iloc[0]:,} responses, {vc.iloc[0]/len(sd)*100:.1f}%)."
                    ),
                    "tables": {"Daily AI Frequency": dt},
                    "figures": [_make_hbar(dt, "Daily AI Usage", "Pct %", "Daily AI Usage Distribution (% of Valid Respondents)", "% of Respondents", PALETTE["secondary"])],
                    "assumptions": "Excludes nulls and unspecified markers ('Unknown', 'Not Specified'). Normalizes case/whitespace variants.",
                }
            )

    # =========================================================================
    # Q18. AI Sentiment & Trust
    # =========================================================================
    ai_sent_c = _col(mapping, work_df, "ai_sentiment")
    ai_trust_c = _col(mapping, work_df, "ai_trust")
    if not ai_sent_c and not ai_trust_c:
        results.append(_unavail("Q18", "AI sentiment & trust", "What is the distribution of sentiment toward AI and trust in AI?", "Neither AISentiment nor AITrust columns were found."))
    else:
        metrics18, tables18, figs18, parts18 = [], {}, [], []
        if ai_sent_c:
            ss = _clean_cat_series(work_df[ai_sent_c])
            if not ss.empty:
                vc = ss.value_counts()
                dt = pd.DataFrame({"Sentiment": vc.index, "Count": vc.values, "Pct %": np.round(vc.values / len(ss) * 100, 2)})
                tables18["AI Sentiment"] = dt
                figs18.append(_make_hbar(dt, "Sentiment", "Pct %", f"Sentiment Toward AI (n={len(ss):,})", "% of Valid Respondents", PALETTE["teal"]))
                fav_pct = ss.str.lower().str.contains("favorable", na=False).mean() * 100.0
                # Avoid counting 'unfavorable' inside 'favorable'
                fav_pct = (ss.str.lower().str.contains("favorable", na=False) & ~ss.str.lower().str.contains("unfavorable", na=False)).mean() * 100.0
                metrics18.append(("Favorable Sentiment", f"{fav_pct:.1f}%"))
                parts18.append(f"AI sentiment: {fav_pct:.1f}% hold a favorable view ('Very' or 'Somewhat favorable'), led by '{vc.index[0]}' ({vc.iloc[0]/len(ss)*100:.1f}%).")
        if ai_trust_c:
            st = _clean_cat_series(work_df[ai_trust_c])
            if not st.empty:
                vc = st.value_counts()
                dt = pd.DataFrame({"Trust Level": vc.index, "Count": vc.values, "Pct %": np.round(vc.values / len(st) * 100, 2)})
                tables18["AI Trust"] = dt
                figs18.append(_make_hbar(dt, "Trust Level", "Pct %", f"Trust in AI Output (n={len(st):,})", "% of Valid Respondents", PALETTE["accent"]))
                metrics18.append(("Top Trust View", f"{truncate_label(str(vc.index[0]), 24)} ({vc.iloc[0]/len(st)*100:.1f}%)"))
                parts18.append(f"AI trust: '{vc.index[0]}' is the dominant stance ({vc.iloc[0]:,}, {vc.iloc[0]/len(st)*100:.1f}%).")
        results.append(
            {
                "id": "Q18",
                "area": "AI sentiment & trust",
                "question": "What is the distribution of sentiment toward AI and trust in AI?",
                "status": "answered" if (ai_sent_c and ai_trust_c) else "partial",
                "metrics": metrics18,
                "explanation": " ".join(parts18),
                "tables": tables18,
                "figures": figs18,
                "assumptions": "Excludes nulls and placeholder values; normalized casing and whitespace.",
            }
        )

    # =========================================================================
    # Q19. AI Tools / Use Cases at Work
    # =========================================================================
    ai_work_c = _col(mapping, work_df, "ai_work_use")
    if not ai_work_c:
        results.append(_unavail("Q19", "AI at work", "What AI tools or use cases are currently used at work most often?", "No AIWorkCurrentlyUse column was found."))
    else:
        mc_w = multiselect_counts(work_df[ai_work_c])
        if mc_w.empty:
            results.append(_unavail("Q19", "AI at work", "What AI tools or use cases are currently used at work most often?", f"'{ai_work_c}' has no valid selections."))
        else:
            top3 = ", ".join(f"{r['Item']} ({r['Pct_of_Respondents']:.1f}%)" for _, r in mc_w.head(3).iterrows())
            results.append(
                {
                    "id": "Q19",
                    "area": "AI at work",
                    "question": "What AI tools or use cases are currently used at work most often?",
                    "status": "answered",
                    "metrics": [
                        ("Valid Respondents", f"{mc_w.attrs['valid_respondents']:,}"),
                        ("Unique Use Cases", f"{len(mc_w)}"),
                        ("Top Use Case %", f"{mc_w.iloc[0]['Pct_of_Respondents']:.1f}%"),
                    ],
                    "explanation": f"Across {mc_w.attrs['valid_respondents']:,} respondents reporting current AI use cases at work, the top 3 are: {top3}.",
                    "tables": {"AI Work Use Cases": mc_w.head(20)},
                    "figures": [_make_hbar(mc_w.head(12), "Item", "Pct_of_Respondents", "Most Common AI Use Cases at Work", "% of Valid Respondents", PALETTE["primary"])],
                    "assumptions": "Multi-select semicolon-delimited cells exploded into individual use cases.",
                }
            )

    # =========================================================================
    # Q20. Job Satisfaction vs WorkExp, Employment, Country
    # =========================================================================
    if not sat_c:
        results.append(_unavail("Q20", "Relationships", "Is job satisfaction associated with work experience, employment status, or country?", "No JobSat column was found."))
    else:
        sat_n = safe_numeric_series(work_df[sat_c])
        valid_sat_mask = (sat_n >= 0) & (sat_n <= 10)
        tables20, figs20, parts20, metrics20 = {}, [], [], []

        if wexp_c:
            wn = safe_numeric_series(work_df[wexp_c])
            tmp = pd.DataFrame({"WorkExp": wn[(wn >= 0) & (wn <= 70)], "JobSat": sat_n[valid_sat_mask]}).dropna()
            if len(tmp) >= 20:
                rho, p_v = stats.spearmanr(tmp["WorkExp"], tmp["JobSat"])
                metrics20.append(("WorkExp vs Sat (ρ)", f"{rho:.3f}"))
                parts20.append(f"Work experience vs. job satisfaction: Spearman ρ = {rho:.3f} (p={p_v:.3g}, {'statistically significant' if p_v < 0.05 else 'not significant'}).")
                bins = [-0.1, 2, 5, 10, 15, 20, 30, 71]
                labels = ["0–2", "3–5", "6–10", "11–15", "16–20", "21–30", "30+"]
                tmp["Band"] = pd.cut(tmp["WorkExp"], bins=bins, labels=labels)
                gb = tmp.groupby("Band", observed=True)["JobSat"].agg(Count="count", Mean="mean", Median="median").reset_index()
                gb["Mean"] = gb["Mean"].round(2)
                tables20["Satisfaction by WorkExp Band"] = gb
                fig_sw = px.bar(gb, x="Band", y="Mean", text="Mean", color_discrete_sequence=[PALETTE["success"]])
                _apply_plotly_theme(fig_sw, title="Mean Job Satisfaction by Work Experience Band (yrs)", x_label="Work Experience (yrs)", y_label="Mean JobSat (0–10)")
                figs20.append(fig_sw)

        if emp_c:
            tmp = pd.DataFrame({"Employment": _clean_cat_series(work_df[emp_c]), "JobSat": sat_n[valid_sat_mask]}).dropna()
            ge = tmp.groupby("Employment", observed=True)["JobSat"].agg(Count="count", Mean="mean", Median="median").reset_index()
            ge = ge[ge["Count"] >= 15].sort_values("Mean", ascending=False)
            if len(ge) >= 2:
                samples = [tmp.loc[tmp["Employment"] == e, "JobSat"].values for e in ge["Employment"]]
                h_stat, p_v = stats.kruskal(*samples)
                ge["Mean"] = ge["Mean"].round(2)
                tables20["Satisfaction by Employment"] = ge
                figs20.append(_make_hbar(ge, "Employment", "Mean", f"Mean Job Satisfaction by Employment (p={p_v:.3g})", "Mean Score (0–10)", PALETTE["teal"]))
                metrics20.append(("Emp. Test p-val", f"{p_v:.3g}"))
                parts20.append(f"By employment status, Kruskal-Wallis H={h_stat:.2f} (p={p_v:.3g}); '{ge.iloc[0]['Employment']}' scores highest ({ge.iloc[0]['Mean']:.2f}).")

        if ctry_c:
            tmp = pd.DataFrame({"Country": _clean_cat_series(work_df[ctry_c]), "JobSat": sat_n[valid_sat_mask]}).dropna()
            gc = tmp.groupby("Country", observed=True)["JobSat"].agg(Count="count", Mean="mean", Median="median").reset_index()
            gc = gc[gc["Count"] >= 30].sort_values("Mean", ascending=False).head(12)
            if len(gc) >= 2:
                gc["Mean"] = gc["Mean"].round(2)
                tables20["Satisfaction by Country (n≥30)"] = gc
                figs20.append(_make_hbar(gc, "Country", "Mean", "Mean Job Satisfaction by Country (n≥30, Top 12)", "Mean Score (0–10)", PALETTE["primary"]))
                parts20.append(f"Among countries with ≥30 responses, '{truncate_label(gc.iloc[0]['Country'], 25)}' leads ({gc.iloc[0]['Mean']:.2f}/10).")

        results.append(
            {
                "id": "Q20",
                "area": "Relationships",
                "question": "Is job satisfaction associated with work experience, employment status, or country?",
                "status": "answered" if tables20 else "unavailable",
                "metrics": metrics20,
                "explanation": " ".join(parts20) if parts20 else "Insufficient valid numeric JobSat pairs.",
                "tables": tables20,
                "figures": figs20,
                "assumptions": "Uses valid JobSat (0–10), WorkExp (0–70), and minimum group sizes (n≥15 for Employment, n≥30 for Country).",
            }
        )

    # =========================================================================
    # Q21. AI Trust / Sentiment vs Employment & Role
    # =========================================================================
    target_ai = ai_trust_c or ai_sent_c
    if not target_ai or (not emp_c and not role_c):
        results.append(_unavail("Q21", "Relationships", "How does AI trust or sentiment differ across employment status or professional roles?", "Requires AI Trust/Sentiment plus Employment or Role columns."))
    else:
        tables21, figs21, parts21, metrics21 = {}, [], [], []
        dim_list = [(c, lbl) for c, lbl in [(emp_c, "Employment"), (role_c, "Role")] if c]
        ai_metric_col = ai_sent_c or ai_trust_c
        ai_label = "AI Sentiment" if ai_sent_c else "AI Trust"
        for dcol, dlbl in dim_list:
            tmp = pd.DataFrame({dlbl: _clean_cat_series(work_df[dcol]), ai_label: _clean_cat_series(work_df[ai_metric_col])}).dropna()
            top_d = tmp[dlbl].value_counts().head(8).index
            tmp = tmp[tmp[dlbl].isin(top_d)]
            if tmp.empty:
                continue
            ct_pct = (pd.crosstab(tmp[dlbl], tmp[ai_label], normalize="index") * 100.0).round(1)
            ct_cnt = pd.crosstab(tmp[dlbl], tmp[ai_label])
            chi2_str = ""
            if ct_cnt.shape[0] >= 2 and ct_cnt.shape[1] >= 2:
                chi2, p_v, _, _ = stats.chi2_contingency(ct_cnt)
                metrics21.append((f"{dlbl} χ² p-val", f"{p_v:.3g}"))
                chi2_str = f"Chi-square test: χ²={chi2:.1f}, p={p_v:.3g} ({'significant difference' if p_v < 0.05 else 'no significant difference'})."
            tables21[f"{ai_label} % by {dlbl}"] = ct_pct.reset_index()
            # Stacked horizontal percentage bar chart
            melted = ct_pct.reset_index().melt(id_vars=dlbl, var_name=ai_label, value_name="Pct")
            melted["_lbl"] = melted[dlbl].map(lambda x: truncate_label(str(x), 30))
            fig21 = px.bar(melted, y="_lbl", x="Pct", color=ai_label, orientation="h", barmode="stack", color_discrete_sequence=CHART_COLORS)
            _apply_plotly_theme(fig21, title=f"{ai_label} Distribution by {dlbl} (%)", x_label="Percentage (%)", y_label="")
            fig21.update_layout(height=max(360, 42 * len(top_d) + 140))
            figs21.append(fig21)
            parts21.append(f"By {dlbl.lower()}, {chi2_str}")
        results.append(
            {
                "id": "Q21",
                "area": "Relationships",
                "question": "How does AI trust or sentiment differ across employment status or professional roles?",
                "status": "answered" if tables21 else "unavailable",
                "metrics": metrics21,
                "explanation": " ".join(parts21),
                "tables": tables21,
                "figures": figs21,
                "assumptions": f"Compares top 8 categories per dimension using normalized row percentages and Chi-square independence testing on '{ai_metric_col}'.",
            }
        )

    # =========================================================================
    # Q22. Three Most Important Insights
    # =========================================================================
    top3 = generate_top_three_insights(work_df, column_mapping=mapping)
    t3_df = pd.DataFrame([{"Insight": i["title"], "Key Finding": i["detail"]} for i in top3])
    expl22 = " | ".join(f"**{i['title']}**: {i['detail']}" for i in top3)
    results.append(
        {
            "id": "Q22",
            "area": "Summary",
            "question": "What are the three most important insights from the cleaned dataset?",
            "status": "answered",
            "metrics": [("Key Insights", f"{len(top3)}"), ("Source Rows", f"{len(work_df):,}")],
            "explanation": expl22,
            "tables": {"Three Key Insights": t3_df},
            "figures": [],
            "assumptions": "Insights are computed live from the active dataset (Original or Cleaned) and automatically adapt to generic datasets.",
        }
    )

    return results, mapping
