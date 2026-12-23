"""Configurable Scikit-learn preprocessing pipeline preserving the original dataset."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder, StandardScaler

from utils.column_detection import classify_columns
from utils.helpers import safe_numeric_series


def apply_preprocessing_pipeline(
    df: pd.DataFrame,
    missing_strategy: str = "none",
    missing_cols: Optional[List[str]] = None,
    missing_constant: str = "Missing",
    label_encode_cols: Optional[List[str]] = None,
    onehot_encode_cols: Optional[List[str]] = None,
    standard_scale_cols: Optional[List[str]] = None,
    minmax_scale_cols: Optional[List[str]] = None,
    max_onehot_categories: int = 25,
) -> Tuple[pd.DataFrame, List[Dict[str, str]], List[str], Dict[str, Any]]:
    """
    Execute user-configured preprocessing steps safely using Scikit-learn.
    Never mutates the input DataFrame.
    Returns (processed_df, explanations, warnings, metadata).
    """
    out = df.copy()
    prof = classify_columns(out)
    explanations: List[Dict[str, str]] = []
    warnings: List[str] = []
    label_mappings: Dict[str, Dict[str, int]] = {}
    before_shape = df.shape
    before_missing = int(df.isna().sum().sum())

    # 1. Missing Data Handling
    if missing_strategy != "none":
        target_missing = [c for c in (missing_cols or list(out.columns)) if c in out.columns]
        if missing_strategy == "drop_rows":
            before_n = len(out)
            out = out.dropna(subset=target_missing).reset_index(drop=True)
            dropped = before_n - len(out)
            explanations.append(
                {
                    "Column": ", ".join(target_missing[:5]) + ("…" if len(target_missing) > 5 else ""),
                    "Transformation": "Drop Rows with Missing Values",
                    "Explanation": f"Removed {dropped:,} row(s) containing NaN in selected column(s).",
                }
            )
        else:
            for col in target_missing:
                n_miss = int(out[col].isna().sum())
                if n_miss == 0:
                    continue
                if missing_strategy in ("mean", "median"):
                    if prof[col]["group"] == "numerical":
                        ns = safe_numeric_series(out[col])
                        if ns.notna().sum() == 0:
                            warnings.append(f"Skipped {missing_strategy} imputation on '{col}' (all missing).")
                            continue
                        fill_val = float(ns.mean() if missing_strategy == "mean" else ns.median())
                        out[col] = ns.fillna(fill_val)
                        explanations.append(
                            {
                                "Column": col,
                                "Transformation": f"{missing_strategy.title()} Imputation",
                                "Explanation": f"Replaced {n_miss:,} missing value(s) with column {missing_strategy} ({fill_val:,.4f}).",
                            }
                        )
                    else:
                        warnings.append(f"Skipped {missing_strategy} imputation on non-numeric column '{col}'.")
                elif missing_strategy == "mode":
                    modes = out[col].dropna().mode()
                    if modes.empty:
                        continue
                    fv = modes.iloc[0]
                    out[col] = out[col].fillna(fv)
                    explanations.append(
                        {
                            "Column": col,
                            "Transformation": "Mode Imputation",
                            "Explanation": f"Replaced {n_miss:,} missing value(s) with most frequent value ('{str(fv)[:30]}').",
                        }
                    )
                elif missing_strategy == "constant":
                    val: Any = missing_constant
                    if pd.api.types.is_numeric_dtype(out[col].dtype):
                        try:
                            val = float(missing_constant)
                        except (TypeError, ValueError):
                            warnings.append(f"Skipped constant imputation on numeric '{col}' ('{missing_constant}' is not numeric).")
                            continue
                    out[col] = out[col].fillna(val)
                    explanations.append(
                        {
                            "Column": col,
                            "Transformation": "Constant Imputation",
                            "Explanation": f"Replaced {n_miss:,} missing value(s) with '{val}'.",
                        }
                    )

    # 2. Label Encoding
    for col in (label_encode_cols or []):
        if col not in out.columns:
            continue
        if col in (onehot_encode_cols or []):
            warnings.append(f"'{col}' selected for both Label & One-Hot Encoding; applying Label Encoding only.")
        try:
            le = LabelEncoder()
            s = out[col].astype("string").fillna("Missing").str.strip()
            encoded = le.fit_transform(s)
            new_col = f"{col}_encoded"
            out[new_col] = encoded
            mapping = {str(cls): int(idx) for idx, cls in enumerate(le.classes_[:50])}
            label_mappings[col] = mapping
            explanations.append(
                {
                    "Column": f"{col} → {new_col}",
                    "Transformation": "LabelEncoder",
                    "Explanation": f"Mapped {len(le.classes_):,} unique categories to integer codes 0..{len(le.classes_)-1} (missing filled as 'Missing' for encoding).",
                }
            )
        except Exception as exc:
            warnings.append(f"Label Encoding failed on '{col}': {exc}")

    # 3. One-Hot Encoding
    ohe_targets = [
        c for c in (onehot_encode_cols or [])
        if c in out.columns and c not in (label_encode_cols or [])
    ]
    for col in ohe_targets:
        s = out[col].astype("string").fillna("Missing").str.strip()
        n_uniq = int(s.nunique())
        if n_uniq > max_onehot_categories:
            warnings.append(
                f"One-Hot Encoding on '{col}' capped to top {max_onehot_categories} categories (column has {n_uniq:,} unique values; others grouped as 'Other')."
            )
            top_vals = s.value_counts().head(max_onehot_categories).index
            s = s.where(s.isin(top_vals), "Other")
        try:
            ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            mat = ohe.fit_transform(s.to_frame(name=col))
            feat_names = [f"{col}__{cat}" for cat in ohe.categories_[0]]
            ohe_df = pd.DataFrame(mat.astype(int), columns=feat_names, index=out.index)
            out = pd.concat([out.drop(columns=[col]), ohe_df], axis=1)
            explanations.append(
                {
                    "Column": col,
                    "Transformation": "OneHotEncoder",
                    "Explanation": f"Expanded categorical column into {len(feat_names)} binary indicator columns (0/1) and dropped original '{col}'.",
                }
            )
        except Exception as exc:
            warnings.append(f"One-Hot Encoding failed on '{col}': {exc}")

    # 4. StandardScaler
    std_cols = [c for c in (standard_scale_cols or []) if c in out.columns]
    if std_cols:
        valid_std = []
        for col in std_cols:
            ns = safe_numeric_series(out[col])
            if ns.notna().sum() < 2 or ns.dropna().nunique() < 2:
                warnings.append(f"Skipped StandardScaler on '{col}' (needs ≥2 distinct numeric values).")
                continue
            if ns.isna().any():
                med = float(ns.median())
                ns = ns.fillna(med)
                warnings.append(f"Filled remaining NaN in '{col}' with median ({med:,.2f}) before StandardScaler.")
            out[col] = ns
            valid_std.append(col)
        if valid_std:
            try:
                scaler = StandardScaler()
                scaled = scaler.fit_transform(out[valid_std])
                for i, col in enumerate(valid_std):
                    out[f"{col}_std"] = np.round(scaled[:, i], 4)
                    explanations.append(
                        {
                            "Column": f"{col} → {col}_std",
                            "Transformation": "StandardScaler",
                            "Explanation": f"Standardized to zero mean and unit variance (μ={scaler.mean_[i]:,.2f}, σ={scaler.scale_[i]:,.2f}).",
                        }
                    )
            except Exception as exc:
                warnings.append(f"StandardScaler failed: {exc}")

    # 5. MinMaxScaler
    mm_cols = [c for c in (minmax_scale_cols or []) if c in out.columns]
    if mm_cols:
        valid_mm = []
        for col in mm_cols:
            ns = safe_numeric_series(out[col])
            if ns.notna().sum() < 2 or ns.dropna().nunique() < 2:
                warnings.append(f"Skipped MinMaxScaler on '{col}' (needs ≥2 distinct numeric values).")
                continue
            if ns.isna().any():
                med = float(ns.median())
                ns = ns.fillna(med)
                warnings.append(f"Filled remaining NaN in '{col}' with median ({med:,.2f}) before MinMaxScaler.")
            out[col] = ns
            valid_mm.append(col)
        if valid_mm:
            try:
                mm = MinMaxScaler(feature_range=(0, 1))
                scaled = mm.fit_transform(out[valid_mm])
                for i, col in enumerate(valid_mm):
                    out[f"{col}_minmax"] = np.round(scaled[:, i], 4)
                    explanations.append(
                        {
                            "Column": f"{col} → {col}_minmax",
                            "Transformation": "MinMaxScaler",
                            "Explanation": f"Rescaled values into [0, 1] range (min={mm.data_min_[i]:,.2f}, max={mm.data_max_[i]:,.2f}).",
                        }
                    )
            except Exception as exc:
                warnings.append(f"MinMaxScaler failed: {exc}")

    metadata = {
        "before_shape": before_shape,
        "after_shape": out.shape,
        "before_missing": before_missing,
        "after_missing": int(out.isna().sum().sum()),
        "columns_added": max(0, out.shape[1] - before_shape[1]),
        "label_mappings": label_mappings,
    }
    return out, explanations, warnings, metadata
