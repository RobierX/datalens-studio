"""Validation helpers for uploaded datasets, user selections, and edge cases."""

from __future__ import annotations

from typing import List, Optional, Tuple

import pandas as pd

SUPPORTED_EXTENSIONS = (".csv", ".xlsx", ".xls")
LARGE_DATASET_ROWS = 100_000
MAX_PREVIEW_ROWS = 5_000


def validate_file_extension(filename: str) -> Tuple[bool, str]:
    """Check whether an uploaded file has a supported extension."""
    if not filename:
        return False, "No file selected."
    lower = filename.lower()
    if not lower.endswith(SUPPORTED_EXTENSIONS):
        allowed = ", ".join(SUPPORTED_EXTENSIONS)
        return False, f"Unsupported file format for '{filename}'. Please upload a file ending in: {allowed}."
    return True, ""


def validate_dataframe(df: Optional[pd.DataFrame]) -> Tuple[bool, str]:
    """Validate that a DataFrame is non-null, non-empty, and has valid columns."""
    if df is None:
        return False, "No dataset loaded yet."
    if not isinstance(df, pd.DataFrame):
        return False, "Loaded object is not a valid tabular dataset."
    if df.shape[1] == 0:
        return False, "The uploaded dataset has 0 columns."
    if df.shape[0] == 0:
        return False, "The uploaded dataset has 0 rows (empty file)."
    return True, ""


def validate_columns_exist(df: pd.DataFrame, columns: List[str]) -> Tuple[bool, List[str]]:
    """Return whether all requested columns exist, plus list of missing ones."""
    missing = [c for c in columns if c not in df.columns]
    return len(missing) == 0, missing


def sanitize_column_names(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Ensure column names are unique, stripped strings; return notes of any renames."""
    notes: List[str] = []
    new_cols: List[str] = []
    seen = {}
    for idx, col in enumerate(df.columns):
        raw = str(col).strip()
        if not raw or raw.lower().startswith("unnamed:"):
            base = f"Column_{idx + 1}"
            notes.append(f"Renamed empty/unnamed column '{col}' → '{base}'")
        else:
            base = raw
        count = seen.get(base, 0)
        if count == 0:
            new_cols.append(base)
        else:
            renamed = f"{base}_{count}"
            new_cols.append(renamed)
            notes.append(f"Renamed duplicate column '{base}' → '{renamed}'")
        seen[base] = count + 1
    out = df.copy()
    out.columns = new_cols
    return out, notes


def check_large_dataset_warning(df: pd.DataFrame) -> Optional[str]:
    """Return a user-friendly warning message if dataset is large."""
    if len(df) >= LARGE_DATASET_ROWS:
        return (
            f"Large dataset detected ({len(df):,} rows × {df.shape[1]} columns). "
            "Some visualizations and previews may sample data for smooth performance."
        )
    return None
