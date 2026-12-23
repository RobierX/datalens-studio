"""Dynamic dataset inspection, metadata summaries, descriptive stats, and filtering."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils.column_detection import classify_columns, get_columns_by_group
from utils.helpers import format_bytes, is_string_like_series, multiselect_counts, safe_div, safe_numeric_series


def get_dataset_overview(
    df: pd.DataFrame,
    profile: Optional[Dict[str, dict]] = None,
) -> Dict[str, Any]:
    """Compute core KPI summary metrics for the dashboard and reports."""
    prof = profile if profile is not None else classify_columns(df)
    groups = get_columns_by_group(df, prof)
    total_rows, total_cols = df.shape
    total_cells = total_rows * total_cols
    missing_cells = int(df.isna().sum().sum())
    missing_pct = safe_div(missing_cells, total_cells) * 100.0
    duplicate_rows = int(df.duplicated().sum())
    duplicate_pct = safe_div(duplicate_rows, total_rows) * 100.0
    memory_bytes = float(df.memory_usage(deep=True).sum())

    # Count categorical-like (categorical + boolean + multiselect + text) vs numerical
    num_count = len(groups["numerical"])
    cat_count = len(groups["categorical"]) + len(groups["boolean"]) + len(groups["multiselect"])
    id_count = len(groups["id"])
    dt_count = len(groups["datetime"])
    text_count = len(groups["text"])

    return {
        "rows": total_rows,
        "columns": total_cols,
        "total_cells": total_cells,
        "missing_cells": missing_cells,
        "missing_pct": round(missing_pct, 2),
        "complete_cells_pct": round(100.0 - missing_pct, 2),
        "duplicate_rows": duplicate_rows,
        "duplicate_pct": round(duplicate_pct, 2),
        "memory_bytes": memory_bytes,
        "memory_formatted": format_bytes(memory_bytes),
        "numerical_count": num_count,
        "categorical_count": cat_count,
        "datetime_count": dt_count,
        "boolean_count": len(groups["boolean"]),
        "multiselect_count": len(groups["multiselect"]),
        "text_count": text_count,
        "id_count": id_count,
        "cols_with_missing": int((df.isna().sum() > 0).sum()),
        "groups": groups,
    }


def get_column_metadata_table(
    df: pd.DataFrame,
    profile: Optional[Dict[str, dict]] = None,
) -> pd.DataFrame:
    """Build a readable summary table describing every column in the dataset."""
    prof = profile if profile is not None else classify_columns(df)
    rows = []
    for col, info in prof.items():
        sample_vals = df[col].dropna().astype(str).unique()[:3].tolist()
        sample_str = ", ".join(s[:28] + ("…" if len(s) > 28 else "") for s in sample_vals)
        flags = []
        if info["is_id"]:
            flags.append("ID")
        if info["is_constant"]:
            flags.append("Constant")
        if info["high_cardinality"]:
            flags.append("High Card.")
        if info["is_multiselect"]:
            flags.append("Multi-Select")
        if info["convertible_to_numeric"]:
            flags.append("→ Numeric")
        if info["convertible_to_datetime"]:
            flags.append("→ Datetime")
        rows.append(
            {
                "Column": col,
                "Pandas Dtype": info["pandas_dtype"],
                "Detected Type": info["detected_type"].replace("_", " ").title(),
                "Non-Null": info["non_null_count"],
                "Missing": info["missing_count"],
                "Missing %": info["missing_pct"],
                "Unique": info["n_unique"],
                "Flags": ", ".join(flags) if flags else "—",
                "Sample Values": sample_str or "—",
            }
        )
    return pd.DataFrame(rows)


def get_numerical_summary(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    include_text_numeric: bool = True,
) -> pd.DataFrame:
    """Compute comprehensive descriptive statistics for numerical columns."""
    prof = classify_columns(df)
    if columns is None:
        if include_text_numeric:
            columns = [c for c, i in prof.items() if i["group"] == "numerical"]
        else:
            columns = [
                c
                for c in df.columns
                if pd.api.types.is_numeric_dtype(df[c].dtype)
                and not pd.api.types.is_bool_dtype(df[c].dtype)
                and not prof[c]["is_id"]
            ]
    rows = []
    for col in columns:
        if col not in df.columns:
            continue
        s = safe_numeric_series(df[col]).dropna()
        if s.empty:
            continue
        mode_vals = s.mode()
        mode_val = float(mode_vals.iloc[0]) if not mode_vals.empty else np.nan
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        rows.append(
            {
                "Column": col,
                "Valid Count": int(s.count()),
                "Missing": int(df[col].isna().sum()),
                "Mean": round(float(s.mean()), 4),
                "Median": round(float(s.median()), 4),
                "Mode": round(mode_val, 4) if not pd.isna(mode_val) else np.nan,
                "Std Dev": round(float(s.std()), 4) if len(s) > 1 else 0.0,
                "Variance": round(float(s.var()), 4) if len(s) > 1 else 0.0,
                "Min": round(float(s.min()), 4),
                "Q1 (25%)": round(q1, 4),
                "Q3 (75%)": round(q3, 4),
                "Max": round(float(s.max()), 4),
                "IQR": round(q3 - q1, 4),
                "Skewness": round(float(s.skew()), 3) if len(s) > 2 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def get_categorical_summary(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Compute descriptive summary for categorical, boolean, and multi-select columns."""
    prof = classify_columns(df)
    if columns is None:
        columns = [
            c
            for c, i in prof.items()
            if i["group"] in ("categorical", "boolean", "multiselect")
        ]
    rows = []
    for col in columns:
        if col not in df.columns:
            continue
        s = df[col].dropna()
        n_valid = int(len(s))
        n_unique = int(s.nunique())
        if n_valid == 0:
            rows.append(
                {
                    "Column": col,
                    "Type": prof[col]["detected_type"].replace("_", " ").title(),
                    "Valid Count": 0,
                    "Missing": int(df[col].isna().sum()),
                    "Unique": 0,
                    "Most Frequent": "—",
                    "Top Count": 0,
                    "Top %": 0.0,
                }
            )
            continue
        if prof[col]["is_multiselect"]:
            mc = multiselect_counts(df[col])
            if not mc.empty:
                top_val = str(mc.iloc[0]["Item"])
                top_cnt = int(mc.iloc[0]["Count"])
                top_pct = float(mc.iloc[0]["Pct_of_Respondents"])
            else:
                top_val, top_cnt, top_pct = "—", 0, 0.0
        else:
            vc = s.astype(str).value_counts()
            top_val = str(vc.index[0])
            top_cnt = int(vc.iloc[0])
            top_pct = round(safe_div(top_cnt, n_valid) * 100.0, 2)
        rows.append(
            {
                "Column": col,
                "Type": prof[col]["detected_type"].replace("_", " ").title(),
                "Valid Count": n_valid,
                "Missing": int(df[col].isna().sum()),
                "Unique": n_unique,
                "Most Frequent": top_val[:50] + ("…" if len(top_val) > 50 else ""),
                "Top Count": top_cnt,
                "Top %": top_pct,
            }
        )
    return pd.DataFrame(rows)


def get_value_distribution(
    df: pd.DataFrame,
    column: str,
    top_n: int = 20,
    split_semi: bool = False,
) -> pd.DataFrame:
    """Return value distribution table (Count and %) for any column."""
    if column not in df.columns:
        return pd.DataFrame(columns=["Value", "Count", "Percentage"])
    if split_semi:
        mc = multiselect_counts(df[column])
        if mc.empty:
            return pd.DataFrame(columns=["Value", "Count", "Percentage"])
        out = mc.head(top_n).rename(columns={"Item": "Value", "Pct_of_Respondents": "Percentage"})
        return out[["Value", "Count", "Percentage"]].reset_index(drop=True)
    s = df[column].dropna().astype(str)
    if s.empty:
        return pd.DataFrame(columns=["Value", "Count", "Percentage"])
    vc = s.value_counts().head(top_n)
    total = len(s)
    return pd.DataFrame(
        {
            "Value": vc.index.astype(str),
            "Count": vc.values.astype(int),
            "Percentage": np.round(vc.values / total * 100.0, 2),
        }
    )


def apply_dynamic_filters(
    df: pd.DataFrame,
    numeric_filters: Optional[Dict[str, Tuple[float, float]]] = None,
    categorical_filters: Optional[Dict[str, List[str]]] = None,
    date_filters: Optional[Dict[str, Tuple[pd.Timestamp, pd.Timestamp]]] = None,
    search_query: str = "",
    search_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Apply combined interactive filters safely without mutating the source dataset."""
    out = df
    mask = pd.Series(True, index=out.index)

    if numeric_filters:
        for col, (low, high) in numeric_filters.items():
            if col in out.columns:
                num_s = safe_numeric_series(out[col])
                mask &= num_s.between(low, high, inclusive="both")

    if categorical_filters:
        for col, selected in categorical_filters.items():
            if col in out.columns and selected:
                selected_set = {str(v) for v in selected}
                col_str = out[col].astype("string").str.strip()
                mask &= col_str.isin(selected_set)

    if date_filters:
        for col, (start, end) in date_filters.items():
            if col in out.columns:
                dt_s = pd.to_datetime(out[col], errors="coerce", format="mixed")
                mask &= (dt_s >= start) & (dt_s <= end)

    if search_query and search_query.strip():
        q = search_query.strip().lower()
        target_cols = [c for c in (search_columns or list(out.columns)) if c in out.columns]
        if target_cols:
            row_hit = pd.Series(False, index=out.index)
            for col in target_cols:
                if is_string_like_series(out[col]) or True:
                    row_hit |= out[col].astype(str).str.lower().str.contains(q, regex=False, na=False)
            mask &= row_hit

    return out.loc[mask].copy()
