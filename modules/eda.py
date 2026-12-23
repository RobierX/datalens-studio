"""Dynamic Exploratory Data Analysis (EDA) engine."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from utils.column_detection import classify_columns
from utils.helpers import multiselect_counts, safe_div, safe_numeric_series


def numerical_column_stats(df: pd.DataFrame, column: str) -> Dict[str, Any]:
    """Return full descriptive statistics for a single numerical column."""
    if column not in df.columns:
        return {"error": f"Column '{column}' not found."}
    raw_num = safe_numeric_series(df[column])
    s = raw_num.dropna()
    if s.empty:
        return {"error": f"Column '{column}' contains no valid numerical values."}
    mode_vals = s.mode()
    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1
    return {
        "column": column,
        "valid_count": int(s.count()),
        "missing_count": int(df[column].isna().sum()),
        "unparseable_count": int(df[column].notna().sum() - s.count()),
        "mean": float(s.mean()),
        "median": float(s.median()),
        "mode": float(mode_vals.iloc[0]) if not mode_vals.empty else np.nan,
        "std": float(s.std()) if len(s) > 1 else 0.0,
        "variance": float(s.var()) if len(s) > 1 else 0.0,
        "min": float(s.min()),
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "max": float(s.max()),
        "range": float(s.max() - s.min()),
        "skewness": float(s.skew()) if len(s) > 2 else 0.0,
        "kurtosis": float(s.kurt()) if len(s) > 3 else 0.0,
        "series": s,
    }


def categorical_column_stats(
    df: pd.DataFrame,
    column: str,
    top_n: int = 20,
    split_multiselect: Optional[bool] = None,
) -> Dict[str, Any]:
    """Return frequency and percentage distributions for a categorical column."""
    if column not in df.columns:
        return {"error": f"Column '{column}' not found."}
    prof = classify_columns(df[[column]])[column]
    use_split = prof["is_multiselect"] if split_multiselect is None else split_multiselect

    if use_split:
        mc = multiselect_counts(df[column])
        valid_resp = mc.attrs.get("valid_respondents", 0)
        total_sel = mc.attrs.get("total_selections", 0)
        if mc.empty:
            return {"error": f"No valid tokens found in '{column}'."}
        top_row = mc.iloc[0]
        return {
            "column": column,
            "is_multiselect": True,
            "valid_count": int(valid_resp),
            "missing_count": int(df[column].isna().sum()),
            "unique_count": int(len(mc)),
            "total_selections": int(total_sel),
            "most_frequent": str(top_row["Item"]),
            "most_frequent_count": int(top_row["Count"]),
            "most_frequent_pct": float(top_row["Pct_of_Respondents"]),
            "table": mc.head(top_n).reset_index(drop=True),
            "full_table": mc.reset_index(drop=True),
        }

    s = df[column].dropna().astype(str).str.strip()
    s = s[s.str.len() > 0]
    if s.empty:
        return {"error": f"Column '{column}' contains no valid non-null values."}
    vc = s.value_counts()
    total = int(len(s))
    table = pd.DataFrame(
        {
            "Category": vc.index.astype(str),
            "Count": vc.values.astype(int),
            "Percentage": np.round(vc.values / total * 100.0, 2),
        }
    )
    return {
        "column": column,
        "is_multiselect": False,
        "valid_count": total,
        "missing_count": int(df[column].isna().sum()),
        "unique_count": int(len(vc)),
        "most_frequent": str(vc.index[0]),
        "most_frequent_count": int(vc.iloc[0]),
        "most_frequent_pct": round(safe_div(int(vc.iloc[0]), total) * 100.0, 2),
        "table": table.head(top_n).reset_index(drop=True),
        "full_table": table.reset_index(drop=True),
    }


def compute_groupby_analysis(
    df: pd.DataFrame,
    group_col: str,
    target_col: str,
    agg_funcs: Optional[List[str]] = None,
    top_n: int = 20,
    min_group_size: int = 1,
) -> Tuple[pd.DataFrame, Optional[str]]:
    """Compute dynamic GroupBy aggregation safely across selected columns."""
    if group_col not in df.columns or target_col not in df.columns:
        return pd.DataFrame(), "Selected column(s) do not exist in the dataset."
    if group_col == target_col:
        return pd.DataFrame(), "Please choose different columns for GroupBy and Target."

    funcs = [f.lower() for f in (agg_funcs or ["count", "mean", "median", "min", "max"])]
    num_target = safe_numeric_series(df[target_col])
    if num_target.notna().sum() == 0:
        return pd.DataFrame(), f"Target column '{target_col}' has no valid numeric values for aggregation."

    tmp = pd.DataFrame(
        {
            group_col: df[group_col].astype("string").str.strip(),
            target_col: num_target,
        }
    ).dropna(subset=[group_col, target_col])
    if tmp.empty:
        return pd.DataFrame(), "No valid overlapping records between the selected columns."

    valid_funcs = [f for f in funcs if f in ("mean", "median", "sum", "count", "min", "max", "std")]
    if not valid_funcs:
        valid_funcs = ["count", "mean", "median"]
    agg_df = tmp.groupby(group_col, observed=True)[target_col].agg(valid_funcs).reset_index()
    if "count" not in agg_df.columns:
        counts = tmp.groupby(group_col, observed=True)[target_col].size().reset_index(name="count")
        agg_df = agg_df.merge(counts, on=group_col, how="left")
    agg_df = agg_df[agg_df["count"] >= min_group_size]
    sort_col = "median" if "median" in agg_df.columns else ("mean" if "mean" in agg_df.columns else "count")
    agg_df = agg_df.sort_values(sort_col, ascending=False).head(top_n).reset_index(drop=True)
    # Round float columns
    for col in agg_df.columns:
        if col != group_col and pd.api.types.is_float_dtype(agg_df[col].dtype):
            agg_df[col] = agg_df[col].round(2)
    return agg_df, None


def compute_correlation_matrix(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    method: str = "pearson",
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[str]]:
    """
    Compute correlation matrix and ranked pairwise correlations across numerical columns
    (safely coercing numeric-as-text columns).
    """
    prof = classify_columns(df)
    if columns is None:
        columns = [c for c, info in prof.items() if info["group"] == "numerical"]
    else:
        columns = [c for c in columns if c in df.columns]

    if len(columns) < 2:
        return pd.DataFrame(), pd.DataFrame(), "At least 2 numerical columns are required for correlation analysis."

    num_df = pd.DataFrame({c: safe_numeric_series(df[c]) for c in columns})
    # Drop all-null or constant columns
    valid_cols = [c for c in num_df.columns if num_df[c].dropna().nunique() > 1]
    if len(valid_cols) < 2:
        return pd.DataFrame(), pd.DataFrame(), "Need at least 2 numerical columns with non-constant variance."

    corr_method = method.lower() if method.lower() in ("pearson", "spearman", "kendall") else "pearson"
    corr_mat = num_df[valid_cols].corr(method=corr_method).round(4)

    pairs = []
    cols = list(corr_mat.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr_mat.iloc[i, j]
            if pd.isna(val):
                continue
            abs_v = abs(float(val))
            strength = (
                "Strong" if abs_v >= 0.6 else ("Moderate" if abs_v >= 0.35 else ("Weak" if abs_v >= 0.15 else "Very Weak"))
            )
            direction = "Positive" if val > 0 else ("Negative" if val < 0 else "None")
            pairs.append(
                {
                    "Column A": cols[i],
                    "Column B": cols[j],
                    "Correlation": round(float(val), 4),
                    "Abs Corr": round(abs_v, 4),
                    "Strength": strength,
                    "Direction": direction,
                }
            )
    pairs_df = (
        pd.DataFrame(pairs).sort_values("Abs Corr", ascending=False).reset_index(drop=True)
        if pairs
        else pd.DataFrame(columns=["Column A", "Column B", "Correlation", "Abs Corr", "Strength", "Direction"])
    )
    return corr_mat, pairs_df, None


def analyze_num_vs_cat(
    df: pd.DataFrame,
    num_col: str,
    cat_col: str,
    top_n: int = 15,
    min_group_size: int = 5,
) -> Dict[str, Any]:
    """Compare a numerical distribution across categories with Kruskal-Wallis test."""
    if num_col not in df.columns or cat_col not in df.columns:
        return {"error": "Selected columns not found."}
    tmp = pd.DataFrame(
        {
            cat_col: df[cat_col].astype("string").str.strip(),
            num_col: safe_numeric_series(df[num_col]),
        }
    ).dropna()
    if tmp.empty:
        return {"error": "No valid overlapping values between selected columns."}

    grp = tmp.groupby(cat_col, observed=True)[num_col].agg(["count", "mean", "median", "std", "min", "max"]).reset_index()
    grp = grp[grp["count"] >= min_group_size].sort_values("median", ascending=False).head(top_n).reset_index(drop=True)
    for col in ("mean", "median", "std", "min", "max"):
        grp[col] = grp[col].round(2)

    # Non-parametric Kruskal-Wallis H-test across groups
    test_stat, p_val = np.nan, np.nan
    top_cats = grp[cat_col].tolist()
    samples = [tmp.loc[tmp[cat_col] == c, num_col].values for c in top_cats if (tmp[cat_col] == c).sum() >= min_group_size]
    if len(samples) >= 2:
        try:
            h_stat, p_v = stats.kruskal(*samples)
            test_stat = float(h_stat)
            p_val = float(p_v)
        except Exception:
            pass

    return {
        "summary": grp,
        "test_name": "Kruskal-Wallis H-test",
        "statistic": round(test_stat, 3) if not pd.isna(test_stat) else None,
        "p_value": float(p_val) if not pd.isna(p_val) else None,
        "significant": bool(p_val < 0.05) if not pd.isna(p_val) else None,
        "valid_rows": int(len(tmp)),
    }


def analyze_cat_vs_cat(
    df: pd.DataFrame,
    cat_a: str,
    cat_b: str,
    top_n_a: int = 12,
    top_n_b: int = 8,
) -> Dict[str, Any]:
    """Compute cross-tabulation, row percentages, Chi-square test, and Cramér's V."""
    if cat_a not in df.columns or cat_b not in df.columns:
        return {"error": "Selected columns not found."}
    if cat_a == cat_b:
        return {"error": "Please select two different categorical columns."}
    tmp = pd.DataFrame(
        {
            cat_a: df[cat_a].astype("string").str.strip(),
            cat_b: df[cat_b].astype("string").str.strip(),
        }
    ).dropna()
    if tmp.empty:
        return {"error": "No valid overlapping records between selected columns."}

    top_a = tmp[cat_a].value_counts().head(top_n_a).index
    top_b = tmp[cat_b].value_counts().head(top_n_b).index
    filtered = tmp[tmp[cat_a].isin(top_a) & tmp[cat_b].isin(top_b)]
    ct_counts = pd.crosstab(filtered[cat_a], filtered[cat_b])
    ct_pct = (pd.crosstab(filtered[cat_a], filtered[cat_b], normalize="index") * 100.0).round(1)

    chi2, p_val, cramers_v = None, None, None
    if ct_counts.shape[0] >= 2 and ct_counts.shape[1] >= 2:
        try:
            chi2_stat, p_v, _, _ = stats.chi2_contingency(ct_counts)
            n = ct_counts.to_numpy().sum()
            min_dim = min(ct_counts.shape) - 1
            v = np.sqrt(chi2_stat / (n * max(min_dim, 1))) if n > 0 else 0.0
            chi2 = round(float(chi2_stat), 3)
            p_val = float(p_v)
            cramers_v = round(float(v), 3)
        except Exception:
            pass

    return {
        "counts": ct_counts,
        "row_pct": ct_pct,
        "chi2": chi2,
        "p_value": p_val,
        "cramers_v": cramers_v,
        "significant": bool(p_val < 0.05) if p_val is not None else None,
        "valid_rows": int(len(filtered)),
    }
