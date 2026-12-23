"""Automatic Data Quality Report engine with transparent Data Quality Score."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from utils.column_detection import auto_map_semantic_columns, classify_columns
from utils.helpers import (
    STRONG_MISSING_MARKERS,
    is_string_like_series,
    normalize_col_key,
    safe_div,
    safe_numeric_series,
)


def detect_formatting_issues(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect string/categorical columns with leading/trailing spaces, multiple internal
    spaces, or case-only inconsistencies (e.g. 'Employed' vs 'EMPLOYED' vs ' employed ').
    """
    prof = classify_columns(df)
    rows = []
    for col in df.columns:
        if not is_string_like_series(df[col]) or prof[col]["is_id"] or prof[col]["is_multiselect"]:
            continue
        s = df[col].dropna().astype(str)
        if s.empty:
            continue
        has_edge_ws = int((s != s.str.strip()).sum())
        has_multi_ws = int(s.str.contains(r"  +", regex=True, na=False).sum())
        raw_unique = int(s.nunique())
        norm_unique = int(s.str.replace(r"\s+", " ", regex=True).str.strip().str.lower().nunique())
        case_variants = max(0, raw_unique - norm_unique)
        # Count rows whose value differs from its canonical most-frequent stripped version
        if has_edge_ws > 0 or has_multi_ws > 0 or case_variants > 0:
            rows.append(
                {
                    "Column": col,
                    "Edge Whitespace Rows": has_edge_ws,
                    "Multi-Space Rows": has_multi_ws,
                    "Raw Unique": raw_unique,
                    "Normalized Unique": norm_unique,
                    "Extra Variants": case_variants,
                    "Issue": "Whitespace & Case"
                    if (has_edge_ws > 0 and case_variants > 0)
                    else ("Whitespace" if (has_edge_ws > 0 or has_multi_ws > 0) else "Case Inconsistency"),
                }
            )
    return pd.DataFrame(rows)


def detect_unspecified_markers(df: pd.DataFrame) -> pd.DataFrame:
    """Detect non-null sentinel strings like 'Unknown', 'N/A', 'Not Specified'."""
    rows = []
    for col in df.columns:
        if not is_string_like_series(df[col]):
            continue
        s = df[col].dropna().astype(str).str.strip()
        mask = s.str.lower().isin(STRONG_MISSING_MARKERS - {""})
        cnt = int(mask.sum())
        if cnt > 0:
            examples = s[mask].value_counts().head(4).to_dict()
            rows.append(
                {
                    "Column": col,
                    "Marker Count": cnt,
                    "Pct of Valid": round(safe_div(cnt, len(s)) * 100.0, 2),
                    "Examples": ", ".join(f"'{k}' ({v})" for k, v in examples.items()),
                }
            )
    return pd.DataFrame(rows)


def detect_duplicate_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Check exact duplicate rows, near-duplicates excluding ID columns, and _DUP IDs."""
    prof = classify_columns(df)
    id_cols = [c for c, info in prof.items() if info["is_id"]]
    exact_dup_mask = df.duplicated(keep="first")
    exact_dup_count = int(exact_dup_mask.sum())

    non_id_cols = [c for c in df.columns if c not in id_cols]
    near_dup_count = 0
    near_dup_non_exact = 0
    dup_suffix_ids = 0
    if id_cols and non_id_cols:
        # Near duplicates = same content across all non-ID columns
        near_mask = df.duplicated(subset=non_id_cols, keep="first")
        near_dup_count = int(near_mask.sum())
        near_dup_non_exact = int((near_mask & ~exact_dup_mask).sum())
        for ic in id_cols:
            dup_suffix_ids += int(
                df[ic].astype(str).str.contains(r"_DUP\b|_dup\b", regex=True, na=False).sum()
            )

    return {
        "exact_duplicates": exact_dup_count,
        "exact_duplicate_pct": round(safe_div(exact_dup_count, len(df)) * 100.0, 2),
        "id_columns": id_cols,
        "near_duplicates_total": near_dup_count,
        "near_duplicates_excl_exact": near_dup_non_exact,
        "dup_suffix_ids": dup_suffix_ids,
        "sample_exact_duplicates": df.loc[df.duplicated(keep=False)].head(20)
        if exact_dup_count > 0
        else pd.DataFrame(),
    }


def detect_invalid_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect invalid or implausible values dynamically. Applies domain-aware rules
    for known survey columns (Age, WorkExp, YearsCode, ConvertedCompYearly, JobSat)
    and general sanity rules for other numeric-like columns.
    """
    prof = classify_columns(df)
    sem = auto_map_semantic_columns(df)
    rows: List[Dict[str, Any]] = []

    def _add_issue(col: str, rule: str, bad_series: pd.Series):
        cnt = int(len(bad_series))
        if cnt > 0:
            ex = bad_series.astype(str).value_counts().head(5).index.tolist()
            rows.append(
                {
                    "Column": col,
                    "Check": rule,
                    "Count": cnt,
                    "Pct of Non-Null": round(safe_div(cnt, int(df[col].notna().sum())) * 100.0, 2),
                    "Examples": ", ".join(ex),
                }
            )

    # 1. Domain-aware check for Age
    age_col = sem.get("age")
    if age_col and age_col in df.columns:
        s = df[age_col].dropna().astype(str)
        stripped = s.str.strip()
        num_age = pd.to_numeric(stripped, errors="coerce")
        if prof[age_col]["group"] == "numerical":
            _add_issue(age_col, "Age <= 0 or > 110", s[(num_age <= 0) | (num_age > 110)])
            _add_issue(age_col, "Age < 10 (implausible)", s[(num_age > 0) & (num_age < 10)])
            _add_issue(age_col, "Non-numeric text in Age", s[num_age.isna()])
        else:
            # Categorical age ranges (like Stack Overflow survey)
            valid_range_mask = stripped.str.contains(
                r"(?:years?\s*old|under\s*\d+|\d+\s*[-–]\s*\d+|older|prefer not)",
                case=False,
                regex=True,
                na=False,
            )
            bad_age = s[~valid_range_mask]
            _add_issue(age_col, "Unexpected / invalid age entries (numeric outliers or non-range text)", bad_age)
            # Also explicitly inspect numeric values disguised in categorical age
            bad_num = stripped[num_age.notna() & ((num_age < 10) | (num_age > 100))]
            if not bad_num.empty:
                _add_issue(age_col, "Implausible numeric Age (<10 or >100)", bad_num)

    # 2. Domain-aware checks for WorkExp & YearsCode
    for role, label, max_valid in [
        ("work_exp", "Work Experience (years)", 70),
        ("years_code", "Coding Experience (years)", 80),
    ]:
        col = sem.get(role)
        if col and col in df.columns:
            s = df[col].dropna().astype(str)
            stripped = s.str.strip()
            # Handle common survey strings gracefully
            normalized = stripped.str.lower().replace(
                {"less than 1 year": "0.5", "more than 50 years": "51"}
            )
            nums = pd.to_numeric(normalized, errors="coerce")
            _add_issue(col, f"Non-numeric values in {label}", s[nums.isna()])
            _add_issue(col, f"Negative values (< 0) in {label}", s[nums < 0])
            _add_issue(col, f"Implausible high values (> {max_valid}) in {label}", s[nums > max_valid])
            ws_num = s[(s != stripped) & nums.notna()]
            _add_issue(col, f"Whitespace-padded numeric text in {label}", ws_num)

    # 3. Domain-aware check for ConvertedCompYearly
    comp_col = sem.get("converted_comp")
    if comp_col and comp_col in df.columns:
        s = df[comp_col].dropna().astype(str)
        stripped = s.str.strip()
        nums = safe_numeric_series(stripped)
        _add_issue(comp_col, "Non-numeric values in Compensation", s[nums.isna()])
        _add_issue(comp_col, "Non-positive values (<= 0) in Compensation", s[nums <= 0])
        _add_issue(comp_col, "Extreme values (> $1,000,000) in Compensation", s[nums > 1_000_000])
        ws_num = s[(s != stripped) & nums.notna()]
        _add_issue(comp_col, "Whitespace-padded numeric text in Compensation", ws_num)

    # 4. Domain-aware check for JobSat (0-10 scale if numeric)
    sat_col = sem.get("job_sat")
    if sat_col and sat_col in df.columns and prof[sat_col]["group"] == "numerical":
        s = df[sat_col].dropna().astype(str)
        nums = safe_numeric_series(s)
        _add_issue(sat_col, "Non-numeric values in Job Satisfaction", s[nums.isna()])
        _add_issue(sat_col, "Out-of-range values (< 0 or > 10)", s[(nums < 0) | (nums > 10)])

    # 5. General checks for any other numeric-as-text or price/salary/count columns
    checked_cols = {c for c in [age_col, sem.get("work_exp"), sem.get("years_code"), comp_col, sat_col] if c}
    for col, info in prof.items():
        if col in checked_cols or info["is_id"]:
            continue
        if info["convertible_to_numeric"]:
            s = df[col].dropna().astype(str)
            nums = safe_numeric_series(s)
            _add_issue(col, "Non-numeric text inside numeric-like column", s[nums.isna()])
        if info["group"] == "numerical":
            norm = normalize_col_key(col)
            if any(k in norm for k in ("price", "cost", "revenue", "salary", "income", "amount", "qty", "quantity", "units", "count")):
                nums = safe_numeric_series(df[col])
                bad = df[col][nums < 0]
                _add_issue(col, "Negative value in non-negative metric", bad)

    return pd.DataFrame(rows)


def detect_iqr_outliers_summary(df: pd.DataFrame, multiplier: float = 1.5) -> pd.DataFrame:
    """Detect outliers across all numerical columns using the IQR method."""
    prof = classify_columns(df)
    rows = []
    for col, info in prof.items():
        if info["group"] != "numerical":
            continue
        s = safe_numeric_series(df[col]).dropna()
        if len(s) < 10:
            continue
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr
        out_low = int((s < lower).sum())
        out_high = int((s > upper).sum())
        total_out = out_low + out_high
        rows.append(
            {
                "Column": col,
                "Valid Values": int(len(s)),
                "Q1": round(q1, 2),
                "Q3": round(q3, 2),
                "IQR": round(iqr, 2),
                "Lower Bound": round(lower, 2),
                "Upper Bound": round(upper, 2),
                "Low Outliers": out_low,
                "High Outliers": out_high,
                "Total Outliers": total_out,
                "Outlier %": round(safe_div(total_out, len(s)) * 100.0, 2),
            }
        )
    return pd.DataFrame(rows)


def generate_quality_report(df: pd.DataFrame, iqr_multiplier: float = 1.5) -> Dict[str, Any]:
    """
    Produce a complete Automatic Data Quality Report and calculate a transparent
    weighted score from 0 to 100.
    """
    prof = classify_columns(df)
    total_rows, total_cols = df.shape
    total_cells = max(total_rows * total_cols, 1)

    # 1. Missing values table
    missing_rows = []
    for col in df.columns:
        cnt = int(df[col].isna().sum())
        pct = round(safe_div(cnt, total_rows) * 100.0, 2)
        if cnt > 0:
            severity = "Critical (>50%)" if pct > 50 else ("High (20-50%)" if pct > 20 else ("Moderate (5-20%)" if pct > 5 else "Low (<5%)"))
            missing_rows.append(
                {
                    "Column": col,
                    "Detected Type": prof[col]["detected_type"].replace("_", " ").title(),
                    "Missing Count": cnt,
                    "Missing %": pct,
                    "Severity": severity,
                }
            )
    missing_df = (
        pd.DataFrame(missing_rows).sort_values("Missing %", ascending=False).reset_index(drop=True)
        if missing_rows
        else pd.DataFrame(columns=["Column", "Detected Type", "Missing Count", "Missing %", "Severity"])
    )
    total_missing = int(df.isna().sum().sum())
    missing_pct_overall = safe_div(total_missing, total_cells) * 100.0

    # 2. Duplicates
    duplicates = detect_duplicate_summary(df)

    # 3. Type inconsistencies
    type_issues = []
    for col, info in prof.items():
        if info["convertible_to_numeric"]:
            type_issues.append(
                {
                    "Column": col,
                    "Current Dtype": info["pandas_dtype"],
                    "Issue": f"Stored as text but {info['numeric_parse_ratio']*100:.1f}% parseable as numeric",
                    "Recommendation": "Convert to numeric",
                }
            )
        elif info["convertible_to_datetime"]:
            type_issues.append(
                {
                    "Column": col,
                    "Current Dtype": info["pandas_dtype"],
                    "Issue": "Stored as text but represents date/time values",
                    "Recommendation": "Convert to datetime",
                }
            )
    type_issues_df = pd.DataFrame(type_issues)

    # 4. Formatting inconsistencies & unspecified markers
    formatting_df = detect_formatting_issues(df)
    markers_df = detect_unspecified_markers(df)

    # 5. Invalid values
    invalid_df = detect_invalid_values(df)

    # 6. Outliers
    outliers_df = detect_iqr_outliers_summary(df, multiplier=iqr_multiplier)

    # 7. High-cardinality & constant columns
    high_card_cols = [
        {"Column": c, "Unique": i["n_unique"], "Detected Type": i["detected_type"]}
        for c, i in prof.items()
        if i["high_cardinality"]
    ]
    constant_cols = [
        {"Column": c, "Unique": i["n_unique"], "Non-Null": i["non_null_count"]}
        for c, i in prof.items()
        if i["is_constant"]
    ]

    # --- Transparent Quality Score (0–100) ---
    # 1. Completeness (30 pts): 100% complete -> 30 pts
    completeness_score = max(0.0, 30.0 * (1.0 - missing_pct_overall / 100.0))

    # 2. Uniqueness (15 pts): exact duplicates + non-exact near duplicates penalty
    dup_rate = safe_div(duplicates["exact_duplicates"] + duplicates["near_duplicates_excl_exact"] * 0.5, total_rows)
    uniqueness_score = max(0.0, 15.0 * (1.0 - min(dup_rate * 5.0, 1.0)))

    # 3. Validity (20 pts): invalid values + unspecified markers penalty
    total_invalid = int(invalid_df["Count"].sum()) if not invalid_df.empty else 0
    invalid_rate = safe_div(total_invalid, total_cells)
    validity_score = max(0.0, 20.0 * (1.0 - min(invalid_rate * 50.0, 1.0)))

    # 4. Consistency (15 pts): whitespace/case issues & type mismatches
    fmt_cols = len(formatting_df)
    fmt_penalty = safe_div(fmt_cols, max(total_cols, 1)) * 8.0
    type_penalty = safe_div(len(type_issues), max(total_cols, 1)) * 7.0
    consistency_score = max(0.0, 15.0 - fmt_penalty - type_penalty)

    # 5. Structural Integrity (10 pts): constant columns & fully empty columns
    empty_cols = int((df.isna().sum() == total_rows).sum())
    struct_penalty = (len(constant_cols) + empty_cols * 2) * 2.0
    structural_score = max(0.0, 10.0 - min(struct_penalty, 10.0))

    # 6. Outlier Cleanliness (10 pts): average IQR outlier rate across numeric columns
    avg_out_pct = float(outliers_df["Outlier %"].mean()) if not outliers_df.empty else 0.0
    outlier_score = max(0.0, 10.0 * (1.0 - min(avg_out_pct / 25.0, 1.0)))

    total_score = round(
        completeness_score
        + uniqueness_score
        + validity_score
        + consistency_score
        + structural_score
        + outlier_score,
        1,
    )
    if total_score >= 90:
        grade = "A (Excellent)"
    elif total_score >= 80:
        grade = "B (Good)"
    elif total_score >= 70:
        grade = "C (Fair)"
    elif total_score >= 55:
        grade = "D (Needs Cleaning)"
    else:
        grade = "F (Poor Quality)"

    score_breakdown = pd.DataFrame(
        [
            {"Dimension": "Completeness", "Weight": 30, "Score": round(completeness_score, 1), "Basis": f"{100 - missing_pct_overall:.1f}% non-missing cells"},
            {"Dimension": "Uniqueness", "Weight": 15, "Score": round(uniqueness_score, 1), "Basis": f"{duplicates['exact_duplicates']} exact, {duplicates['near_duplicates_excl_exact']} near-dup"},
            {"Dimension": "Validity", "Weight": 20, "Score": round(validity_score, 1), "Basis": f"{total_invalid} invalid/implausible entries detected"},
            {"Dimension": "Consistency", "Weight": 15, "Score": round(consistency_score, 1), "Basis": f"{fmt_cols} formatting cols, {len(type_issues)} dtype mismatches"},
            {"Dimension": "Structural Integrity", "Weight": 10, "Score": round(structural_score, 1), "Basis": f"{len(constant_cols)} constant, {empty_cols} empty cols"},
            {"Dimension": "Outlier Cleanliness", "Weight": 10, "Score": round(outlier_score, 1), "Basis": f"{avg_out_pct:.1f}% avg IQR outlier rate"},
        ]
    )

    # Key textual issues summary
    issues_summary: List[str] = []
    if not missing_df.empty:
        worst = missing_df.iloc[0]
        issues_summary.append(
            f"{len(missing_df)} of {total_cols} columns have missing values (highest: {worst['Column']} at {worst['Missing %']:.1f}%)."
        )
    if duplicates["exact_duplicates"] > 0:
        issues_summary.append(
            f"{duplicates['exact_duplicates']} exact duplicate rows detected ({duplicates['exact_duplicate_pct']:.2f}% of dataset)."
        )
    if duplicates["near_duplicates_excl_exact"] > 0:
        issues_summary.append(
            f"{duplicates['near_duplicates_excl_exact']} additional near-duplicate rows detected when excluding ID column(s)."
        )
    if not formatting_df.empty:
        issues_summary.append(
            f"{len(formatting_df)} columns have inconsistent text casing or extra whitespace."
        )
    if not type_issues_df.empty:
        issues_summary.append(
            f"{len(type_issues_df)} columns appear stored as text despite containing numeric or datetime data."
        )
    if not invalid_df.empty:
        issues_summary.append(
            f"{len(invalid_df)} validation checks flagged {total_invalid:,} invalid or implausible entries."
        )
    if not markers_df.empty:
        issues_summary.append(
            f"{len(markers_df)} columns contain unspecified placeholder strings (e.g., 'Unknown', 'Not Specified')."
        )
    if not outliers_df.empty:
        high_out = outliers_df[outliers_df["Total Outliers"] > 0]
        if not high_out.empty:
            issues_summary.append(
                f"{len(high_out)} numerical columns contain IQR outliers (using {iqr_multiplier}×IQR)."
            )
    if constant_cols:
        issues_summary.append(f"{len(constant_cols)} constant column(s) carry no variance.")
    if not issues_summary:
        issues_summary.append("No major data quality issues were detected.")

    return {
        "score": total_score,
        "grade": grade,
        "score_breakdown": score_breakdown,
        "missing_df": missing_df,
        "total_missing": total_missing,
        "missing_pct_overall": round(missing_pct_overall, 2),
        "duplicates": duplicates,
        "type_issues_df": type_issues_df,
        "formatting_df": formatting_df,
        "markers_df": markers_df,
        "invalid_df": invalid_df,
        "outliers_df": outliers_df,
        "high_cardinality_df": pd.DataFrame(high_card_cols),
        "constant_df": pd.DataFrame(constant_cols),
        "issues_summary": issues_summary,
    }
