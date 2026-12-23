"""Dynamic data type, ID column, high-cardinality, multi-select, and semantic column detection."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils.helpers import (
    STRONG_MISSING_MARKERS,
    is_string_like_series,
    normalize_col_key,
    safe_numeric_series,
)

# Column role types
TYPE_NUMERICAL = "numerical"
TYPE_NUMERICAL_TEXT = "numerical_as_text"
TYPE_CATEGORICAL = "categorical"
TYPE_BOOLEAN = "boolean"
TYPE_DATETIME = "datetime"
TYPE_DATETIME_TEXT = "datetime_as_text"
TYPE_TEXT = "text"
TYPE_MULTISELECT = "multiselect"
TYPE_ID = "identifier"

BOOL_TOKENS = {"true", "false", "yes", "no", "y", "n", "t", "f", "0", "1"}
ID_NAME_HINTS = ("id", "uuid", "guid", "key", "code", "index", "responseid", "recordid", "userid", "customerid", "orderid")

# Fuzzy synonym patterns for dynamic question-to-column mapping (works on SO & variations)
SEMANTIC_PATTERNS: Dict[str, List[str]] = {
    "id": ["responseid", "respondentid", "recordid", "userid", "surveyid", "id"],
    "age": ["age", "agegroup", "agerange", "respondentage"],
    "country": ["country", "nation", "location", "region", "countryname"],
    "education": ["education", "edlevel", "educationlevel", "degree", "formal_education"],
    "employment": ["employment", "employmentstatus", "empstatus", "jobstatus"],
    "role": ["role", "devtype", "jobtitle", "profession", "position", "professionalrole"],
    "work_exp": ["workexp", "workexperience", "professionalexperience", "yearsexp", "experienceyears", "yearsworkexp"],
    "years_code": ["yearscode", "codingexperience", "yearscoding", "yearscodepro"],
    "industry": ["industry", "sector", "vertical", "businessindustry"],
    "org_size": ["orgsize", "organizationsize", "companysize", "teams", "teamsize", "employees"],
    "job_sat": ["jobsat", "jobsatisfaction", "satisfaction", "job_satisfaction"],
    "compensation": ["compensation", "comp", "salary", "annualsalary", "pay"],
    "converted_comp": [
        "convertedcompyearly",
        "convertedcomp",
        "annualcompensation",
        "yearlycomp",
        "salaryusd",
        "compusd",
        "annualpay",
    ],
    "languages_used": [
        "languageshaveworkedwith",
        "languagehaveworkedwith",
        "languagesused",
        "programminglanguages",
        "languages",
    ],
    "languages_desired": [
        "languageswanttoworkwith",
        "languagewanttoworkwith",
        "languagesdesired",
        "desiredlanguages",
        "languageswant",
    ],
    "databases": [
        "databaseshaveworkedwith",
        "databasehaveworkedwith",
        "databasesused",
        "databases",
        "dbused",
    ],
    "cloud_platforms": [
        "cloudplathaveworkedwith",
        "platformhaveworkedwith",
        "cloudplatforms",
        "cloudused",
        "cloudplat",
    ],
    "web_frameworks": [
        "webframeworkhaveworkedwith",
        "webframehaveworkedwith",
        "webframeworks",
        "frameworksused",
        "webframework",
    ],
    "ides": [
        "devidehaveworkedwith",
        "newcollabtoolshaveworkedwith",
        "idehaveworkedwith",
        "idesused",
        "devides",
        "ide",
    ],
    "ai_select": ["aiselect", "aiusage", "aitoolselection", "aiadoption", "useai"],
    "ai_daily": ["aidaily", "dailyai", "aifrequency", "dailyaiuse"],
    "ai_sentiment": ["aisentiment", "aisent", "sentimentai", "attitudetowardai"],
    "ai_trust": ["aitrust", "trustai", "trustinai", "aiacc"],
    "ai_work_use": [
        "aiworkcurrentlyuse",
        "aiworkuse",
        "aiusecases",
        "aitoolswork",
        "aitoolcurrently",
        "aiwork",
    ],
}


def detect_boolean_series(series: pd.Series) -> bool:
    """Detect whether a series represents boolean values."""
    if pd.api.types.is_bool_dtype(series.dtype):
        return True
    non_null = series.dropna()
    if non_null.empty:
        return False
    uniq_str = {str(v).strip().lower() for v in non_null.unique()[:20]}
    if len(uniq_str) == 2 and uniq_str.issubset(BOOL_TOKENS):
        return True
    if len(uniq_str) == 1 and uniq_str.issubset({"true", "false", "yes", "no"}):
        return True
    return False


def detect_numeric_as_text(series: pd.Series, threshold: float = 0.80) -> Tuple[bool, float]:
    """Check if a string/object column is predominantly numeric (e.g. '12', ' 42 ', 'unknown')."""
    if not is_string_like_series(series):
        return False, 0.0
    non_null = series.dropna().astype(str).str.strip()
    non_null = non_null[(non_null.str.len() > 0) & (~non_null.str.lower().isin(STRONG_MISSING_MARKERS))]
    if len(non_null) < 5:
        return False, 0.0
    sample = non_null.iloc[: min(len(non_null), 2000)]
    parsed = safe_numeric_series(sample)
    ratio = float(parsed.notna().mean())
    return ratio >= threshold, ratio


def detect_datetime_as_text(series: pd.Series, threshold: float = 0.80) -> bool:
    """Check if a string/object column looks like dates/timestamps."""
    if not is_string_like_series(series):
        return False
    non_null = series.dropna().astype(str).str.strip()
    non_null = non_null[non_null.str.len() >= 6]
    if len(non_null) < 5:
        return False
    # Quick heuristic: must contain date separators or month names
    sample = non_null.iloc[: min(len(non_null), 250)]
    date_like_mask = sample.str.contains(
        r"(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b)",
        case=False,
        regex=True,
        na=False,
    )
    if float(date_like_mask.mean()) < 0.6:
        return False
    try:
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        return float(parsed.notna().mean()) >= threshold
    except (TypeError, ValueError):
        return False


def detect_multiselect_series(series: pd.Series, delimiter: str = ";") -> bool:
    """Detect semicolon-delimited multi-select survey columns."""
    if not is_string_like_series(series):
        return False
    non_null = series.dropna().astype(str)
    if len(non_null) < 5:
        return False
    sample = non_null.iloc[: min(len(non_null), 1000)]
    has_delim = sample.str.contains(re.escape(delimiter), regex=True, na=False)
    delim_ratio = float(has_delim.mean())
    if delim_ratio < 0.15:
        return False
    # Verify tokens are reasonably short (not full prose sentences with semicolons)
    tokens = sample[has_delim].str.split(delimiter).explode().str.strip()
    tokens = tokens[tokens.str.len() > 0]
    if tokens.empty:
        return False
    median_len = float(tokens.str.len().median())
    return median_len <= 80


def is_potential_id_column(col_name: str, series: pd.Series, total_rows: int) -> bool:
    """Determine whether a column is likely a unique identifier."""
    if total_rows < 5:
        return False
    norm = normalize_col_key(col_name)
    non_null = series.dropna()
    if non_null.empty:
        return False
    n_unique = int(non_null.nunique())
    unique_ratio = n_unique / max(len(non_null), 1)
    completeness = len(non_null) / max(total_rows, 1)

    has_id_name = any(
        norm == hint or norm.endswith(hint) or norm.startswith(hint)
        for hint in ID_NAME_HINTS
    )
    # Name matches ID hint and very high uniqueness
    if has_id_name and unique_ratio >= 0.90 and completeness >= 0.80:
        return True
    # Purely sequential integer ID or UUID-like strings with near-100% uniqueness
    if pd.api.types.is_integer_dtype(series.dtype) and unique_ratio == 1.0 and completeness == 1.0:
        s_sorted = non_null.sort_values().reset_index(drop=True)
        diffs = s_sorted.diff().dropna()
        if not diffs.empty and (diffs == 1).mean() >= 0.95 and has_id_name:
            return True
    if is_string_like_series(series) and unique_ratio >= 0.98 and completeness >= 0.95:
        sample = non_null.astype(str).iloc[: min(len(non_null), 200)]
        avg_len = float(sample.str.len().mean())
        no_spaces = float((~sample.str.contains(r"\s", regex=True)).mean())
        if no_spaces >= 0.95 and (avg_len >= 12 or has_id_name):
            return True
    return False


def classify_columns(df: pd.DataFrame) -> Dict[str, dict]:
    """
    Inspect every column of df and return rich metadata including detected semantic
    type, cardinality, missing count, multi-select flag, and conversion suggestions.
    """
    total_rows = len(df)
    profile: Dict[str, dict] = {}

    for col in df.columns:
        s = df[col]
        missing_count = int(s.isna().sum())
        missing_pct = (missing_count / total_rows * 100) if total_rows > 0 else 0.0
        non_null_count = total_rows - missing_count
        n_unique = int(s.nunique(dropna=True))
        unique_ratio = (n_unique / non_null_count) if non_null_count > 0 else 0.0

        is_id = is_potential_id_column(col, s, total_rows)
        is_constant = n_unique <= 1 and non_null_count > 0
        is_multi = detect_multiselect_series(s, ";") if not is_id else False
        num_as_text, num_ratio = (
            detect_numeric_as_text(s) if (not is_id and not is_multi) else (False, 0.0)
        )
        dt_as_text = (
            detect_datetime_as_text(s)
            if (not is_id and not is_multi and not num_as_text)
            else False
        )

        # Primary classification
        if is_id:
            detected = TYPE_ID
        elif pd.api.types.is_bool_dtype(s.dtype) or (
            detect_boolean_series(s) and not pd.api.types.is_float_dtype(s.dtype)
        ):
            detected = TYPE_BOOLEAN
        elif pd.api.types.is_datetime64_any_dtype(s.dtype):
            detected = TYPE_DATETIME
        elif dt_as_text:
            detected = TYPE_DATETIME_TEXT
        elif pd.api.types.is_numeric_dtype(s.dtype):
            detected = TYPE_NUMERICAL
        elif num_as_text:
            detected = TYPE_NUMERICAL_TEXT
        elif is_multi:
            detected = TYPE_MULTISELECT
        else:
            avg_len = 0.0
            if non_null_count > 0 and is_string_like_series(s):
                sample = s.dropna().astype(str).iloc[: min(non_null_count, 500)]
                avg_len = float(sample.str.len().mean())
            if n_unique > 50 and avg_len > 60:
                detected = TYPE_TEXT
            else:
                detected = TYPE_CATEGORICAL

        high_cardinality = (
            detected in (TYPE_CATEGORICAL, TYPE_TEXT, TYPE_MULTISELECT)
            and n_unique > 50
            and not is_id
        )

        # Analysis-friendly group
        if detected in (TYPE_NUMERICAL, TYPE_NUMERICAL_TEXT):
            group = "numerical"
        elif detected in (TYPE_DATETIME, TYPE_DATETIME_TEXT):
            group = "datetime"
        elif detected == TYPE_BOOLEAN:
            group = "boolean"
        elif detected == TYPE_ID:
            group = "id"
        elif detected == TYPE_MULTISELECT:
            group = "multiselect"
        elif detected == TYPE_TEXT:
            group = "text"
        else:
            group = "categorical"

        profile[col] = {
            "name": col,
            "pandas_dtype": str(s.dtype),
            "detected_type": detected,
            "group": group,
            "missing_count": missing_count,
            "missing_pct": round(missing_pct, 2),
            "non_null_count": non_null_count,
            "n_unique": n_unique,
            "unique_ratio": round(unique_ratio, 4),
            "is_id": is_id,
            "is_constant": is_constant,
            "is_multiselect": is_multi,
            "high_cardinality": high_cardinality,
            "numeric_parse_ratio": round(num_ratio, 3),
            "convertible_to_numeric": num_as_text,
            "convertible_to_datetime": dt_as_text,
        }

    return profile


def get_columns_by_group(df: pd.DataFrame, profile: Optional[Dict[str, dict]] = None) -> Dict[str, List[str]]:
    """Group DataFrame columns into semantic lists."""
    prof = profile if profile is not None else classify_columns(df)
    groups: Dict[str, List[str]] = {
        "numerical": [],
        "native_numerical": [],
        "categorical": [],
        "boolean": [],
        "datetime": [],
        "multiselect": [],
        "text": [],
        "id": [],
    }
    for col, info in prof.items():
        if pd.api.types.is_numeric_dtype(df[col].dtype) and not pd.api.types.is_bool_dtype(df[col].dtype) and not info["is_id"]:
            groups["native_numerical"].append(col)
        g = info["group"]
        if g in groups:
            groups[g].append(col)
    return groups


def auto_map_semantic_columns(
    df: pd.DataFrame,
    patterns: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Optional[str]]:
    """
    Dynamically match dataset columns to analytical semantic roles using exact
    normalized match first, then substring match. Returns None if not found.
    """
    pats = patterns or SEMANTIC_PATTERNS
    col_norm_map = {col: normalize_col_key(col) for col in df.columns}
    norm_to_col = {v: k for k, v in col_norm_map.items()}
    mapping: Dict[str, Optional[str]] = {}
    used_exact: Dict[str, str] = {}

    # Pass 1: exact normalized matches
    for role, candidates in pats.items():
        matched = None
        for cand in candidates:
            nc = normalize_col_key(cand)
            if nc in norm_to_col:
                matched = norm_to_col[nc]
                used_exact[role] = matched
                break
        mapping[role] = matched

    # Pass 2: fuzzy substring matches for unmatched roles (avoid stealing already matched exact columns)
    already_used = set(used_exact.values())
    for role, candidates in pats.items():
        if mapping[role] is not None:
            continue
        matched = None
        for cand in candidates:
            nc = normalize_col_key(cand)
            if len(nc) < 4:
                continue
            for col, cnorm in col_norm_map.items():
                if col in already_used:
                    continue
                if nc in cnorm or (len(cnorm) >= 5 and cnorm in nc):
                    # Guard against 'comp' matching 'convertedcompyearly' etc.
                    if role == "compensation" and "converted" in cnorm:
                        continue
                    matched = col
                    break
            if matched:
                break
        mapping[role] = matched
        if matched:
            already_used.add(matched)

    return mapping
