"""Non-destructive data cleaning operations with preview metrics and audit logging."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils.column_detection import classify_columns
from utils.helpers import (
    STRONG_MISSING_MARKERS,
    canonicalize_categorical,
    clean_text_series,
    is_string_like_series,
    safe_numeric_series,
)


def _log_entry(operation: str, columns: List[str], details: str, rows_before: int, rows_after: int, affected: int) -> Dict[str, Any]:
    return {
        "operation": operation,
        "columns": ", ".join(columns) if columns else "All",
        "details": details,
        "rows_before": rows_before,
        "rows_after": rows_after,
        "values_or_rows_affected": int(affected),
    }


def replace_unspecified_with_nan(
    df: pd.DataFrame,
    columns: List[str],
    custom_markers: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Replace sentinel strings ('Unknown', 'N/A', 'Not Specified', etc.) with NaN."""
    out = df.copy()
    markers = {m.strip().lower() for m in (custom_markers if custom_markers is not None else STRONG_MISSING_MARKERS) if m is not None}
    markers.add("")
    total_replaced = 0
    for col in columns:
        if col not in out.columns or not is_string_like_series(out[col]):
            continue
        s = out[col].astype("string").str.strip().str.lower()
        mask = s.isin(markers) & out[col].notna()
        total_replaced += int(mask.sum())
        out.loc[mask, col] = pd.NA
    return out, _log_entry(
        "Normalize Missing Markers",
        columns,
        f"Converted {total_replaced:,} placeholder values (e.g., Unknown, N/A, Not Specified) to NaN",
        len(df),
        len(out),
        total_replaced,
    )


def handle_missing_values(
    df: pd.DataFrame,
    columns: List[str],
    strategy: str,
    constant_value: Any = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Apply a missing-value strategy to selected columns without mutating input.
    Strategies: 'mean', 'median', 'mode', 'constant', 'drop_rows', 'drop_columns'.
    """
    valid_cols = [c for c in columns if c in df.columns]
    if not valid_cols:
        return df.copy(), _log_entry("Missing Values", [], "No valid columns selected.", len(df), len(df), 0)

    out = df.copy()
    affected = 0
    notes: List[str] = []

    if strategy == "drop_columns":
        out = out.drop(columns=valid_cols)
        affected = len(valid_cols)
        notes.append(f"Dropped {len(valid_cols)} column(s)")
    elif strategy == "drop_rows":
        before = len(out)
        out = out.dropna(subset=valid_cols).reset_index(drop=True)
        affected = before - len(out)
        notes.append(f"Dropped {affected:,} rows containing nulls in selected column(s)")
    else:
        for col in valid_cols:
            miss_count = int(out[col].isna().sum())
            if miss_count == 0:
                continue
            if strategy in ("mean", "median"):
                num_s = safe_numeric_series(out[col])
                if num_s.notna().sum() == 0:
                    notes.append(f"Skipped '{col}' (no numeric values for {strategy})")
                    continue
                fill_val = float(num_s.mean()) if strategy == "mean" else float(num_s.median())
                # If column is strictly numeric dtype, fill directly (cast nullable Int64 to float64 if needed)
                if pd.api.types.is_numeric_dtype(out[col].dtype):
                    target_s = out[col].astype("float64") if pd.api.types.is_integer_dtype(out[col].dtype) else out[col]
                    out[col] = target_s.fillna(round(fill_val, 4))
                else:
                    out[col] = num_s.astype("float64").fillna(round(fill_val, 4))
                affected += miss_count
                notes.append(f"{col}: filled {miss_count:,} with {strategy} ({fill_val:,.2f})")
            elif strategy == "mode":
                mode_vals = out[col].dropna().mode()
                if mode_vals.empty:
                    notes.append(f"Skipped '{col}' (all missing)")
                    continue
                fill_val = mode_vals.iloc[0]
                out[col] = out[col].fillna(fill_val)
                affected += miss_count
                notes.append(f"{col}: filled {miss_count:,} with mode ('{str(fill_val)[:30]}')")
            elif strategy == "constant":
                val = "Missing" if constant_value is None or str(constant_value) == "" else constant_value
                if pd.api.types.is_numeric_dtype(out[col].dtype):
                    try:
                        val = float(val)
                    except (TypeError, ValueError):
                        notes.append(f"Skipped '{col}' (constant '{val}' not numeric)")
                        continue
                out[col] = out[col].fillna(val)
                affected += miss_count
                notes.append(f"{col}: filled {miss_count:,} with '{val}'")

    return out, _log_entry(
        f"Handle Missing ({strategy})",
        valid_cols,
        "; ".join(notes) if notes else "No missing values required updating.",
        len(df),
        len(out),
        affected,
    )


def remove_duplicates(
    df: pd.DataFrame,
    subset: Optional[List[str]] = None,
    keep: str = "first",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Remove exact or subset-based duplicate rows safely."""
    valid_subset = [c for c in (subset or []) if c in df.columns] or None
    before = len(df)
    out = df.drop_duplicates(subset=valid_subset, keep=keep).reset_index(drop=True)
    removed = before - len(out)
    scope = f"subset={valid_subset}" if valid_subset else "all columns (exact)"
    return out, _log_entry(
        "Remove Duplicates",
        valid_subset or [],
        f"Removed {removed:,} duplicate row(s) using {scope}, keeping '{keep}'",
        before,
        len(out),
        removed,
    )


def convert_column_type(
    df: pd.DataFrame,
    column: str,
    target_type: str,
) -> Tuple[pd.DataFrame, Dict[str, Any], Optional[str]]:
    """
    Convert a single column to 'numeric', 'integer', 'string', 'category', 'datetime', or 'boolean'.
    Returns (new_df, log_entry, error_msg).
    """
    if column not in df.columns:
        return df.copy(), _log_entry("Convert Type", [column], "Column not found", len(df), len(df), 0), f"Column '{column}' not found."

    out = df.copy()
    before_na = int(out[column].isna().sum())
    try:
        if target_type == "numeric":
            out[column] = safe_numeric_series(out[column])
        elif target_type == "integer":
            out[column] = safe_numeric_series(out[column]).round().astype("Int64")
        elif target_type == "string":
            out[column] = out[column].astype("string")
        elif target_type == "category":
            out[column] = out[column].astype("category")
        elif target_type == "datetime":
            out[column] = pd.to_datetime(out[column], errors="coerce", format="mixed")
        elif target_type == "boolean":
            truthy = {"true", "1", "yes", "y", "t"}
            falsy = {"false", "0", "no", "n", "f"}
            def _to_bool(v):
                if pd.isna(v):
                    return pd.NA
                s = str(v).strip().lower()
                if s in truthy:
                    return True
                if s in falsy:
                    return False
                return pd.NA
            out[column] = out[column].map(_to_bool).astype("boolean")
        else:
            return df.copy(), _log_entry("Convert Type", [column], "Unsupported type", len(df), len(df), 0), f"Unsupported target type: {target_type}"
    except Exception as exc:
        return df.copy(), _log_entry("Convert Type", [column], f"Failed: {exc}", len(df), len(df), 0), f"Conversion failed for '{column}': {exc}"

    after_na = int(out[column].isna().sum())
    coerced_na = max(0, after_na - before_na)
    affected = len(out) - after_na
    details = f"Converted '{column}' to {target_type}"
    if coerced_na > 0:
        details += f" ({coerced_na:,} unparseable values became NaN)"
    return out, _log_entry("Convert Type", [column], details, len(df), len(out), affected), None


def standardize_text_columns(
    df: pd.DataFrame,
    columns: List[str],
    mode: str = "canonical",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Standardize text columns.
    Modes: 'strip', 'lower', 'upper', 'title', 'canonical' (collapse case/ws variants to modal form).
    """
    out = df.copy()
    total_changed = 0
    valid_cols = [c for c in columns if c in out.columns and is_string_like_series(out[c])]
    for col in valid_cols:
        orig = out[col].astype("string")
        if mode == "canonical":
            new_s = canonicalize_categorical(out[col])
        else:
            new_s = clean_text_series(out[col], case_mode=mode)
        changed_mask = (orig.fillna("__NULL__") != new_s.astype("string").fillna("__NULL__"))
        total_changed += int(changed_mask.sum())
        out[col] = new_s
    return out, _log_entry(
        f"Text Standardization ({mode})",
        valid_cols,
        f"Updated {total_changed:,} value(s) across {len(valid_cols)} column(s)",
        len(df),
        len(out),
        total_changed,
    )


def inspect_iqr_outliers(
    df: pd.DataFrame,
    column: str,
    multiplier: float = 1.5,
) -> Dict[str, Any]:
    """Inspect IQR bounds and return outlier rows for user review before removal/capping."""
    if column not in df.columns:
        return {"error": f"Column '{column}' not found."}
    num_s = safe_numeric_series(df[column])
    valid = num_s.dropna()
    if len(valid) < 5:
        return {"error": f"Column '{column}' has fewer than 5 valid numerical values."}
    q1 = float(valid.quantile(0.25))
    q3 = float(valid.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    out_mask = num_s.notna() & ((num_s < lower) | (num_s > upper))
    low_count = int((num_s < lower).sum())
    high_count = int((num_s > upper).sum())
    return {
        "column": column,
        "multiplier": multiplier,
        "valid_count": int(len(valid)),
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower": lower,
        "upper": upper,
        "low_count": low_count,
        "high_count": high_count,
        "total_outliers": int(out_mask.sum()),
        "outlier_pct": round(float(out_mask.sum()) / max(len(valid), 1) * 100.0, 2),
        "outlier_rows": df.loc[out_mask].copy(),
        "mask": out_mask,
    }


def apply_outlier_treatment(
    df: pd.DataFrame,
    column: str,
    action: str,
    multiplier: float = 1.5,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Remove or cap (winsorize) IQR outliers for a column.
    Actions: 'remove', 'cap'.
    """
    info = inspect_iqr_outliers(df, column, multiplier=multiplier)
    if "error" in info:
        return df.copy(), _log_entry("Outlier Treatment", [column], info["error"], len(df), len(df), 0)

    out = df.copy()
    mask = info["mask"]
    affected = int(mask.sum())
    if affected == 0:
        return out, _log_entry("Outlier Treatment", [column], "No outliers found.", len(df), len(out), 0)

    if action == "remove":
        out = out.loc[~mask].reset_index(drop=True)
        details = (
            f"Removed {affected:,} outlier row(s) outside [{info['lower']:,.2f}, {info['upper']:,.2f}]"
        )
    else:
        num_s = safe_numeric_series(out[column]).astype("float64")
        capped = num_s.clip(lower=float(info["lower"]), upper=float(info["upper"]))
        out[column] = capped
        details = (
            f"Capped {affected:,} outlier value(s) to [{info['lower']:,.2f}, {info['upper']:,.2f}]"
        )
    return out, _log_entry(f"Outlier {action.title()} ({column})", [column], details, len(df), len(out), affected)


def drop_invalid_numeric_entries(
    df: pd.DataFrame,
    column: str,
    min_allowed: Optional[float] = None,
    max_allowed: Optional[float] = None,
    set_to_nan: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Set out-of-range or unparseable numeric values to NaN (or drop rows)."""
    if column not in df.columns:
        return df.copy(), _log_entry("Range Validation", [column], "Column not found.", len(df), len(df), 0)
    out = df.copy()
    num_s = safe_numeric_series(out[column])
    bad = out[column].notna() & num_s.isna()
    if min_allowed is not None:
        bad |= num_s.notna() & (num_s < min_allowed)
    if max_allowed is not None:
        bad |= num_s.notna() & (num_s > max_allowed)
    affected = int(bad.sum())
    if set_to_nan:
        out[column] = num_s.where(~bad, np.nan)
        details = f"Converted {affected:,} invalid/out-of-range value(s) to NaN"
    else:
        out = out.loc[~bad].reset_index(drop=True)
        details = f"Dropped {affected:,} invalid/out-of-range row(s)"
    return out, _log_entry("Range Validation", [column], details, len(df), len(out), affected)
