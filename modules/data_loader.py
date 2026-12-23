"""Dynamic CSV and Excel dataset loader with encoding fallback and sheet detection."""

from __future__ import annotations

import io
import os
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

import pandas as pd

from utils.data_validation import (
    check_large_dataset_warning,
    sanitize_column_names,
    validate_dataframe,
    validate_file_extension,
)

FileSource = Union[str, BinaryIO, Any]


def get_excel_sheet_names(file_source: FileSource, filename: str) -> Tuple[List[str], Optional[str]]:
    """Inspect sheet names of an uploaded Excel workbook without loading all data."""
    try:
        lower = filename.lower()
        engine = "openpyxl" if lower.endswith(".xlsx") else "xlrd"
        if hasattr(file_source, "seek"):
            file_source.seek(0)
        xls = pd.ExcelFile(file_source, engine=engine)
        names = list(xls.sheet_names)
        if hasattr(file_source, "seek"):
            file_source.seek(0)
        return names, None
    except Exception as exc:
        return [], f"Could not inspect Excel sheets in '{filename}': {exc}"


def _read_csv_with_fallback(raw_bytes: bytes) -> Tuple[Optional[pd.DataFrame], str, Optional[str]]:
    """Attempt CSV parsing across common encodings and delimiter detection."""
    encodings = ["utf-8", "utf-8-sig", "cp1252", "latin-1"]
    last_err = ""
    for enc in encodings:
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding=enc, low_memory=False)
            if df.shape[1] == 1:
                # Retry with python engine automatic separator sniffing (e.g. semicolon/tab)
                try:
                    df_sniff = pd.read_csv(
                        io.BytesIO(raw_bytes),
                        encoding=enc,
                        sep=None,
                        engine="python",
                    )
                    if df_sniff.shape[1] > 1:
                        return df_sniff, enc, None
                except Exception:
                    pass
            return df, enc, None
        except UnicodeDecodeError:
            last_err = f"Encoding '{enc}' failed."
            continue
        except pd.errors.EmptyDataError:
            return None, enc, "The uploaded CSV file is empty (no columns or data found)."
        except Exception as exc:
            last_err = str(exc)
            continue
    return None, "", f"Failed to read CSV file. Details: {last_err}"


def load_dataset(
    file_source: FileSource,
    filename: str,
    sheet_name: Optional[str] = None,
) -> Tuple[Optional[pd.DataFrame], Dict[str, Any], Optional[str]]:
    """
    Load a CSV or Excel dataset safely and return (dataframe, metadata, error_message).
    """
    ok, err = validate_file_extension(filename)
    if not ok:
        return None, {}, err

    lower = filename.lower()
    metadata: Dict[str, Any] = {
        "filename": filename,
        "file_type": "CSV" if lower.endswith(".csv") else "Excel",
        "sheet_name": sheet_name,
        "encoding": None,
        "rename_notes": [],
        "warning": None,
        "file_size_bytes": 0,
    }

    try:
        if isinstance(file_source, str):
            if not os.path.exists(file_source):
                return None, metadata, f"File not found: '{file_source}'."
            with open(file_source, "rb") as f:
                raw_bytes = f.read()
        else:
            if hasattr(file_source, "seek"):
                file_source.seek(0)
            raw_bytes = file_source.read()
        metadata["file_size_bytes"] = len(raw_bytes)
        if len(raw_bytes) == 0:
            return None, metadata, f"The file '{filename}' is empty (0 bytes)."
    except Exception as exc:
        return None, metadata, f"Could not read file bytes from '{filename}': {exc}"

    df: Optional[pd.DataFrame] = None
    if lower.endswith(".csv"):
        df, enc, csv_err = _read_csv_with_fallback(raw_bytes)
        metadata["encoding"] = enc
        if csv_err:
            return None, metadata, csv_err
    else:
        engine = "openpyxl" if lower.endswith(".xlsx") else "xlrd"
        try:
            bio = io.BytesIO(raw_bytes)
            xls = pd.ExcelFile(bio, engine=engine)
            chosen_sheet = sheet_name if (sheet_name in xls.sheet_names) else xls.sheet_names[0]
            metadata["sheet_name"] = chosen_sheet
            metadata["available_sheets"] = list(xls.sheet_names)
            df = pd.read_excel(xls, sheet_name=chosen_sheet)
        except ImportError as exc:
            return (
                None,
                metadata,
                f"Excel support library missing ({exc}). Install 'openpyxl' for .xlsx or 'xlrd' for .xls.",
            )
        except Exception as exc:
            return None, metadata, f"Failed to parse Excel file '{filename}': {exc}"

    valid, val_err = validate_dataframe(df)
    if not valid or df is None:
        return None, metadata, val_err

    df, rename_notes = sanitize_column_names(df)
    metadata["rename_notes"] = rename_notes
    metadata["warning"] = check_large_dataset_warning(df)
    metadata["original_shape"] = df.shape
    return df, metadata, None


def find_local_sample_dataset(search_dir: str = ".") -> Optional[str]:
    """Locate the primary Stack Overflow sample CSV if present in the workspace."""
    try:
        candidates = []
        for entry in os.listdir(search_dir):
            lower = entry.lower()
            if lower.endswith(".csv") and "student dataset" in lower:
                return os.path.join(search_dir, entry)
            if lower.endswith(".csv") and "stackoverflow" in lower and "dictionary" not in lower and "questions" not in lower and "notes" not in lower:
                candidates.append(os.path.join(search_dir, entry))
        return candidates[0] if candidates else None
    except Exception:
        return None


def generate_demo_retail_dataset() -> pd.DataFrame:
    """
    Generate a completely different synthetic e-commerce dataset in memory so users
    can immediately verify dynamic dataset support without leaving the app.
    """
    import numpy as np

    rng = np.random.default_rng(42)
    n = 600
    regions = ["North America", "Europe", "Asia-Pacific", "Latin America"]
    categories = ["Electronics", "Home & Kitchen", "Apparel", "Sports", "Beauty"]
    segments = ["Consumer", "Corporate", "Small Business"]
    channels = ["Web", "Mobile App", "Retail Store", "Marketplace"]
    dates = pd.date_range("2025-01-01", "2026-06-30", periods=n)
    order_values = np.round(rng.lognormal(mean=4.8, sigma=0.75, size=n), 2)
    discounts = np.round(rng.choice([0, 0.05, 0.1, 0.15, 0.2, 0.25], size=n, p=[0.35, 0.15, 0.2, 0.15, 0.1, 0.05]), 2)
    quantities = rng.integers(1, 8, size=n)
    satisfaction = rng.integers(1, 6, size=n).astype(float)
    # Inject a few realistic missing values and outliers
    miss_idx = rng.choice(n, size=30, replace=False)
    satisfaction[miss_idx[:15]] = np.nan
    order_values[miss_idx[15:20]] = np.nan
    order_values[miss_idx[20:23]] = [15500.0, 18900.0, 12400.0]

    region_col = rng.choice(regions, size=n).astype(object)
    region_col[miss_idx[23:27]] = [" europe ", "NORTH AMERICA", "Europe", " asia-pacific "]

    df = pd.DataFrame(
        {
            "OrderID": [f"ORD-{10000 + i}" for i in range(n)],
            "OrderDate": dates.strftime("%Y-%m-%d"),
            "Region": region_col,
            "ProductCategory": rng.choice(categories, size=n),
            "CustomerSegment": rng.choice(segments, size=n),
            "SalesChannel": rng.choice(channels, size=n),
            "UnitsSold": quantities,
            "UnitPrice": np.round(order_values / np.maximum(quantities, 1), 2),
            "DiscountRate": discounts,
            "Revenue": np.round(order_values * (1 - discounts), 2),
            "Returned": rng.choice([True, False], size=n, p=[0.09, 0.91]),
            "CustomerRating": satisfaction,
        }
    )
    # Add 5 exact duplicate rows
    df = pd.concat([df, df.iloc[:5]], ignore_index=True)
    return df
