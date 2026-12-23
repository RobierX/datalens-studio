"""Shared helpers for formatting, styling, safe conversions, and dataframe utilities."""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

# Consistent executive color palette
PALETTE = {
    "primary": "#2563EB",
    "primary_dark": "#1E3A8A",
    "secondary": "#0EA5E9",
    "accent": "#7C3AED",
    "success": "#059669",
    "warning": "#D97706",
    "danger": "#DC2626",
    "teal": "#0D9488",
    "slate_dark": "#0F172A",
    "slate": "#475569",
    "slate_light": "#94A3B8",
    "border": "#E2E8F0",
    "surface": "#F8FAFC",
    "white": "#FFFFFF",
}

CHART_COLORS = [
    "#2563EB",
    "#0EA5E9",
    "#10B981",
    "#F59E0B",
    "#8B5CF6",
    "#EC4899",
    "#14B8A6",
    "#F97316",
    "#6366F1",
    "#EF4444",
    "#84CC16",
    "#06B6D4",
]

# Markers treated as missing/unspecified across survey and generic datasets
UNSPECIFIED_MARKERS = {
    "",
    "na",
    "n/a",
    "n.a.",
    "none",
    "null",
    "nil",
    "nan",
    "unknown",
    "not specified",
    "unspecified",
    "missing",
    "not available",
    "prefer not to say",
    "i prefer not to say",
    "don't know",
    "i don’t know",
    "i don't know",
    "-",
    "--",
    "?",
}

STRONG_MISSING_MARKERS = {
    "",
    "na",
    "n/a",
    "n.a.",
    "none",
    "null",
    "nil",
    "nan",
    "unknown",
    "not specified",
    "unspecified",
    "missing",
    "not available",
}


def is_string_like_series(series: pd.Series) -> bool:
    """Return True if a series has string or object dtype (Pandas 2.x & 3.x safe)."""
    return bool(
        pd.api.types.is_string_dtype(series.dtype)
        or pd.api.types.is_object_dtype(series.dtype)
    )


def normalize_col_key(name: str) -> str:
    """Normalize a column name for fuzzy/case-insensitive matching."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def format_bytes(num_bytes: float) -> str:
    """Format byte size into human-readable units."""
    if num_bytes < 1024:
        return f"{num_bytes:.0f} B"
    if num_bytes < 1024 ** 2:
        return f"{num_bytes / 1024:.1f} KB"
    if num_bytes < 1024 ** 3:
        return f"{num_bytes / (1024 ** 2):.2f} MB"
    return f"{num_bytes / (1024 ** 3):.2f} GB"


def format_number(value: Any, decimals: int = 2) -> str:
    """Safely format a number with thousands separators."""
    try:
        if value is None or pd.isna(value):
            return "N/A"
        fval = float(value)
        if np.isinf(fval):
            return "Inf"
        if abs(fval - round(fval)) < 1e-9 and decimals == 0:
            return f"{int(round(fval)):,}"
        if abs(fval) >= 1000 and abs(fval - round(fval)) < 1e-6:
            return f"{int(round(fval)):,}"
        return f"{fval:,.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def format_currency(value: Any) -> str:
    """Safely format a monetary value in USD."""
    try:
        if value is None or pd.isna(value):
            return "N/A"
        return f"${float(value):,.0f}"
    except (TypeError, ValueError):
        return "N/A"


def format_pct(value: Any, decimals: int = 1) -> str:
    """Safely format a percentage."""
    try:
        if value is None or pd.isna(value):
            return "N/A"
        return f"{float(value):.{decimals}f}%"
    except (TypeError, ValueError):
        return "N/A"


def safe_numeric_series(series: pd.Series) -> pd.Series:
    """Convert a series to numeric safely, stripping whitespace and commas."""
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.astype("float64")
    if pd.api.types.is_numeric_dtype(series.dtype):
        return pd.to_numeric(series, errors="coerce")
    cleaned = (
        series.astype("string")
        .str.strip()
        .str.replace(",", "", regex=False)
        .str.replace("$", "", regex=False)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def clean_text_series(series: pd.Series, case_mode: str = "strip") -> pd.Series:
    """Standardize whitespace and optional casing on a text series while keeping nulls."""
    mask = series.isna()
    out = series.astype("string").str.replace(r"\s+", " ", regex=True).str.strip()
    if case_mode == "lower":
        out = out.str.lower()
    elif case_mode == "upper":
        out = out.str.upper()
    elif case_mode == "title":
        out = out.str.title()
    return out.where(~mask, pd.NA)


def canonicalize_categorical(series: pd.Series) -> pd.Series:
    """
    Collapse case/whitespace variants of categorical values to the most frequent
    original casing form (after stripping). Keeps nulls untouched.
    """
    mask = series.isna()
    stripped = series.astype("string").str.replace(r"\s+", " ", regex=True).str.strip()
    stripped = stripped.where(~mask, pd.NA)
    non_null = stripped.dropna()
    if non_null.empty:
        return stripped
    # Map lowercase key -> most frequent stripped form
    tmp = pd.DataFrame({"val": non_null, "key": non_null.str.lower()})
    mode_map = (
        tmp.groupby(["key", "val"], sort=False)
        .size()
        .reset_index(name="cnt")
        .sort_values(["key", "cnt"], ascending=[True, False])
        .drop_duplicates(subset=["key"])
        .set_index("key")["val"]
        .to_dict()
    )
    keys = stripped.str.lower()
    mapped = keys.map(mode_map)
    return mapped.where(~mask, pd.NA)


def split_multiselect(
    series: pd.Series,
    delimiter: str = ";",
    exclude_markers: Optional[Iterable[str]] = None,
) -> pd.Series:
    """
    Explode a semicolon-separated multi-select column into individual cleaned tokens.
    Returns a Series of individual responses (index maps back to original rows).
    """
    excluded = {m.lower() for m in (exclude_markers or STRONG_MISSING_MARKERS)}
    non_null = series.dropna().astype(str)
    if non_null.empty:
        return pd.Series(dtype="string")
    split = non_null.str.split(delimiter).explode().str.strip()
    split = split[split.str.len() > 0]
    if excluded:
        split = split[~split.str.lower().isin(excluded)]
    return split.astype("string")


def multiselect_counts(
    series: pd.Series,
    delimiter: str = ";",
    exclude_markers: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """Compute counts and % of valid respondents for a multi-select column."""
    excluded = {m.lower() for m in (exclude_markers or STRONG_MISSING_MARKERS)}
    raw = series.dropna().astype(str).str.strip()
    valid_mask = (raw.str.len() > 0) & (~raw.str.lower().isin(excluded))
    valid_rows = int(valid_mask.sum())
    tokens = split_multiselect(raw[valid_mask], delimiter=delimiter, exclude_markers=excluded)
    if tokens.empty or valid_rows == 0:
        return pd.DataFrame(columns=["Item", "Count", "Pct_of_Respondents", "Pct_of_Selections"])
    vc = tokens.value_counts()
    total_sel = int(vc.sum())
    out = pd.DataFrame(
        {
            "Item": vc.index.astype(str),
            "Count": vc.values.astype(int),
            "Pct_of_Respondents": np.round(vc.values / valid_rows * 100, 2),
            "Pct_of_Selections": np.round(vc.values / total_sel * 100, 2),
        }
    )
    out.attrs["valid_respondents"] = valid_rows
    out.attrs["total_selections"] = total_sel
    return out


def safe_df_for_display(df: pd.DataFrame, max_rows: Optional[int] = None) -> pd.DataFrame:
    """
    Prepare a DataFrame for safe Streamlit/PyArrow display by resolving mixed-type
    object columns without mutating the source frame.
    """
    out = df.head(max_rows).copy() if max_rows is not None else df.copy()
    for col in out.columns:
        dtype = out[col].dtype
        if pd.api.types.is_object_dtype(dtype):
            # Convert mixed object columns cleanly to string while preserving None/NaN
            out[col] = out[col].map(lambda x: None if pd.isna(x) else str(x))
        elif pd.api.types.is_extension_array_dtype(dtype) and "string" in str(dtype).lower():
            out[col] = out[col].astype("object").map(lambda x: None if pd.isna(x) else str(x))
    return out


def safe_div(num: float, den: float, default: float = 0.0) -> float:
    """Safe division preventing ZeroDivisionError."""
    if den is None or den == 0 or pd.isna(den):
        return default
    return float(num) / float(den)


def truncate_label(text: str, max_len: int = 42) -> str:
    """Truncate long category labels cleanly for charts/tables."""
    s = str(text)
    return s if len(s) <= max_len else s[: max_len - 1] + "…"
