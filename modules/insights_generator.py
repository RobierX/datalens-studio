"""Dynamic automated insights generator for any uploaded dataset."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from modules.data_quality import detect_duplicate_summary, detect_iqr_outliers_summary
from modules.eda import compute_correlation_matrix
from utils.column_detection import auto_map_semantic_columns, classify_columns
from utils.helpers import (
    STRONG_MISSING_MARKERS,
    format_currency,
    format_pct,
    multiselect_counts,
    safe_div,
    safe_numeric_series,
)


def generate_dynamic_insights(df: pd.DataFrame, max_insights: int = 8) -> List[Dict[str, str]]:
    """
    Automatically derive meaningful, data-backed analytical insights from any dataset
    without assuming hardcoded column names.
    """
    if df is None or df.empty:
        return [{"title": "Empty Dataset", "category": "System", "detail": "No rows available to analyze."}]

    insights: List[Dict[str, str]] = []
    prof = classify_columns(df)
    rows, cols = df.shape
    total_cells = max(rows * cols, 1)

    # 1. Missingness insight
    miss_series = df.isna().sum()
    total_miss = int(miss_series.sum())
    miss_pct = safe_div(total_miss, total_cells) * 100.0
    if total_miss > 0:
        worst_col = str(miss_series.idxmax())
        worst_pct = safe_div(int(miss_series.max()), rows) * 100.0
        insights.append(
            {
                "title": "Missing Data Concentration",
                "category": "Data Quality",
                "detail": (
                    f"{miss_pct:.1f}% of all cells are missing ({total_miss:,} cells across "
                    f"{int((miss_series > 0).sum())} columns). '{worst_col}' has the highest missing rate at {worst_pct:.1f}%."
                ),
            }
        )
    else:
        insights.append(
            {
                "title": "Complete Dataset",
                "category": "Data Quality",
                "detail": f"All {total_cells:,} cells across {rows:,} rows and {cols} columns are populated with zero missing values.",
            }
        )

    # 2. Duplicates insight
    dups = detect_duplicate_summary(df)
    if dups["exact_duplicates"] > 0 or dups["near_duplicates_excl_exact"] > 0:
        insights.append(
            {
                "title": "Duplicate Records Detected",
                "category": "Data Quality",
                "detail": (
                    f"Found {dups['exact_duplicates']:,} exact duplicate row(s) "
                    f"({dups['exact_duplicate_pct']:.2f}%)"
                    + (
                        f" and {dups['near_duplicates_excl_exact']:,} additional near-duplicate(s) excluding ID column(s)."
                        if dups["near_duplicates_excl_exact"] > 0
                        else "."
                    )
                ),
            }
        )

    # 3. Dominant category insights (non-ID, non-text)
    cat_cols = [c for c, i in prof.items() if i["group"] == "categorical" and 2 <= i["n_unique"] <= 100]
    for col in cat_cols[:2]:
        s = df[col].dropna().astype(str).str.strip()
        s = s[(s.str.len() > 0) & (~s.str.lower().isin(STRONG_MISSING_MARKERS))]
        if s.empty:
            continue
        vc = s.value_counts()
        top_val, top_cnt = str(vc.index[0]), int(vc.iloc[0])
        share = safe_div(top_cnt, len(s)) * 100.0
        insights.append(
            {
                "title": f"Leading {col}",
                "category": "Distribution",
                "detail": (
                    f"'{top_val}' is the most frequent value in '{col}', representing "
                    f"{top_cnt:,} of {len(s):,} valid records ({share:.1f}%)."
                ),
            }
        )

    # 4. Multi-select insight (if present)
    ms_cols = [c for c, i in prof.items() if i["is_multiselect"]]
    if ms_cols:
        col = ms_cols[0]
        mc = multiselect_counts(df[col])
        if not mc.empty:
            top3 = ", ".join(f"{r['Item']} ({r['Pct_of_Respondents']:.1f}%)" for _, r in mc.head(3).iterrows())
            insights.append(
                {
                    "title": f"Top Multi-Select Selections ({col})",
                    "category": "Tech / Multi-Select",
                    "detail": (
                        f"Across {mc.attrs.get('valid_respondents', 0):,} valid responses in '{col}', "
                        f"the leading items are: {top3}."
                    ),
                }
            )

    # 5. Correlation insight
    _, pairs, err = compute_correlation_matrix(df, method="spearman")
    if err is None and not pairs.empty:
        top_p = pairs.iloc[0]
        if top_p["Abs Corr"] >= 0.2:
            insights.append(
                {
                    "title": "Strongest Numeric Relationship",
                    "category": "Correlation",
                    "detail": (
                        f"'{top_p['Column A']}' and '{top_p['Column B']}' show a {top_p['Strength'].lower()} "
                        f"{top_p['Direction'].lower()} Spearman correlation (ρ = {top_p['Correlation']:.3f})."
                    ),
                }
            )

    # 6. Outlier / skew insight
    out_df = detect_iqr_outliers_summary(df)
    if not out_df.empty and (out_df["Total Outliers"] > 0).any():
        worst_out = out_df.sort_values("Outlier %", ascending=False).iloc[0]
        insights.append(
            {
                "title": f"Outliers in {worst_out['Column']}",
                "category": "Anomaly Detection",
                "detail": (
                    f"{int(worst_out['Total Outliers']):,} values ({worst_out['Outlier %']:.1f}%) in "
                    f"'{worst_out['Column']}' fall outside the 1.5×IQR bounds "
                    f"[{worst_out['Lower Bound']:,.2f}, {worst_out['Upper Bound']:,.2f}]."
                ),
            }
        )

    # 7. Type-conversion opportunity
    text_num = [c for c, i in prof.items() if i["convertible_to_numeric"]]
    if text_num:
        insights.append(
            {
                "title": "Numeric Columns Stored as Text",
                "category": "Schema Health",
                "detail": (
                    f"Column(s) {', '.join(text_num[:4])} are stored as text but appear mostly numeric "
                    "(likely due to stray spaces or markers like 'unknown'). Converting them unlocks full statistical modeling."
                ),
            }
        )

    return insights[:max_insights]


def generate_top_three_insights(df: pd.DataFrame, column_mapping: Optional[Dict[str, Optional[str]]] = None) -> List[Dict[str, str]]:
    """
    Generate the three most important executive insights from the dataset.
    Uses semantic survey signals when available; falls back seamlessly to generic
    dataset-driven insights for any other CSV/Excel file.
    """
    sem = column_mapping if column_mapping is not None else auto_map_semantic_columns(df)
    top_insights: List[Dict[str, str]] = []

    # Candidate A: Languages / Top Tech (if survey-like)
    lang_col = sem.get("languages_used")
    if lang_col and lang_col in df.columns:
        mc = multiselect_counts(df[lang_col])
        if not mc.empty:
            top3 = mc.head(3)
            names = ", ".join(f"{r['Item']} ({r['Pct_of_Respondents']:.1f}%)" for _, r in top3.iterrows())
            lang_want = sem.get("languages_desired")
            extra = ""
            if lang_want and lang_want in df.columns:
                mc_w = multiselect_counts(df[lang_want])
                if not mc_w.empty:
                    extra = f" Meanwhile, '{mc_w.iloc[0]['Item']}' leads desired languages ({mc_w.iloc[0]['Pct_of_Respondents']:.1f}% of valid respondents)."
            top_insights.append(
                {
                    "title": "1. Dominant Technology Ecosystem",
                    "detail": (
                        f"Across {mc.attrs.get('valid_respondents', 0):,} valid responses, the most widely used "
                        f"technologies in '{lang_col}' are {names}.{extra}"
                    ),
                }
            )

    # Candidate B: Compensation & Drivers (if survey-like)
    comp_col = sem.get("converted_comp")
    if comp_col and comp_col in df.columns:
        nums = safe_numeric_series(df[comp_col])
        valid = nums[(nums > 0) & (nums <= 1_000_000)].dropna()
        if len(valid) >= 10:
            med = float(valid.median())
            mean = float(valid.mean())
            country_col = sem.get("country")
            country_note = ""
            if country_col and country_col in df.columns:
                tmp = pd.DataFrame({"c": df[country_col].astype("string").str.strip(), "v": nums})
                tmp = tmp[(tmp["v"] > 0) & (tmp["v"] <= 1_000_000)].dropna()
                grp = tmp.groupby("c", observed=True)["v"].agg(["count", "median"])
                grp = grp[grp["count"] >= 30].sort_values("median", ascending=False)
                if not grp.empty:
                    country_note = (
                        f" Among countries with ≥30 valid responses, '{grp.index[0]}' shows the highest median "
                        f"compensation at {format_currency(grp.iloc[0]['median'])}."
                    )
            top_insights.append(
                {
                    "title": f"{len(top_insights) + 1}. Compensation Skew & Geographic Variation",
                    "detail": (
                        f"Filtering implausible entries (≤$0 or >$1M), median annual compensation is "
                        f"{format_currency(med)} compared to a mean of {format_currency(mean)} "
                        f"({len(valid):,} valid observations), highlighting strong upward skew.{country_note}"
                    ),
                }
            )

    # Candidate C: AI Adoption & Trust (if survey-like)
    ai_daily = sem.get("ai_daily")
    ai_trust = sem.get("ai_trust")
    if (ai_daily and ai_daily in df.columns) or (ai_trust and ai_trust in df.columns):
        parts = []
        if ai_daily and ai_daily in df.columns:
            s = df[ai_daily].dropna().astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
            s = s[(s.str.len() > 0) & (~s.str.lower().isin(STRONG_MISSING_MARKERS))]
            if not s.empty:
                daily_mask = s.str.lower().str.contains("every day|hour/day|hours/day", regex=True, na=False) & ~s.str.lower().str.contains("not every day", regex=False, na=False)
                # Collapse case variants to modal spelling for consistent counts
                tmp_d = pd.DataFrame({"val": s, "key": s.str.lower()})
                mode_d = tmp_d.groupby(["key", "val"], sort=False).size().reset_index(name="cnt").sort_values(["key", "cnt"], ascending=[True, False]).drop_duplicates("key").set_index("key")["val"].to_dict()
                vc = s.str.lower().map(mode_d).value_counts()
                parts.append(
                    f"{daily_mask.mean() * 100:.1f}% of {len(s):,} valid respondents report daily AI usage "
                    f"(top response: '{vc.index[0]}', {vc.iloc[0] / len(s) * 100:.1f}%)."
                )
        if ai_trust and ai_trust in df.columns:
            st = df[ai_trust].dropna().astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
            st = st[(st.str.len() > 0) & (~st.str.lower().isin(STRONG_MISSING_MARKERS))]
            if not st.empty:
                tmp_t = pd.DataFrame({"val": st, "key": st.str.lower()})
                mode_t = tmp_t.groupby(["key", "val"], sort=False).size().reset_index(name="cnt").sort_values(["key", "cnt"], ascending=[True, False]).drop_duplicates("key").set_index("key")["val"].to_dict()
                vct = st.str.lower().map(mode_t).value_counts()
                parts.append(
                    f"In AI trust, the modal view is '{vct.index[0]}' ({vct.iloc[0] / len(st) * 100:.1f}% of valid responses)."
                )
        if parts:
            top_insights.append(
                {
                    "title": f"{len(top_insights) + 1}. High AI Adoption Balanced by Verification",
                    "detail": " ".join(parts),
                }
            )

    # Fallback / fill up to 3 insights dynamically for generic datasets
    if len(top_insights) < 3:
        generic = generate_dynamic_insights(df, max_insights=6)
        existing_titles = {t["title"] for t in top_insights}
        for g in generic:
            if len(top_insights) >= 3:
                break
            title = f"{len(top_insights) + 1}. {g['title']}"
            if title not in existing_titles:
                top_insights.append({"title": title, "detail": g["detail"]})
                existing_titles.add(title)

    return top_insights[:3]
