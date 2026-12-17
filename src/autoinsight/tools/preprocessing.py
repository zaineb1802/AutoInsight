"""Deterministic cleaning: value coercion, type inference and row/column removal.

Nothing here learns from the data (no imputation, no scaling). Learned steps live in
tools/features.py inside the model pipeline, so they are refitted per CV fold.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from autoinsight.schemas import CleaningPlan

MISSING_MARKERS = {"", "?", "-", "--", "na", "n/a", "nan", "null", "none", "missing"}
TRUE_VALUES = {"true", "yes", "y", "t", "1", "1.0"}
FALSE_VALUES = {"false", "no", "n", "f", "0", "0.0"}

_NUMBER_NOISE = re.compile(r"[,\s$€£¥%]")
_DATE_HINT = re.compile(
    r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|\d{1,2}:\d{2}"
    r"|\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b.*\d",
    re.I,
)


def is_textual(s: pd.Series) -> bool:
    """True for object, string and category columns (pandas 2 and 3 name these differently)."""
    return not (
        pd.api.types.is_numeric_dtype(s)
        or pd.api.types.is_bool_dtype(s)
        or pd.api.types.is_datetime64_any_dtype(s)
    )


def normalize_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Unique string column names, scalar cells, and one representation of 'missing'."""
    df = df.copy()
    names: list[str] = []
    for raw in df.columns:
        base = name = str(raw).strip() or "unnamed"
        n = 1
        while name in names:
            name = f"{base}.{n}"
            n += 1
        names.append(name)
    df.columns = names
    for col in df.columns:
        if is_textual(df[col]):
            df[col] = _normalize_text(df[col])
        elif pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)
    return df


def _scalar(value: object) -> object:
    if isinstance(value, (list, dict)):
        return json.dumps(value, default=str)
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    return np.nan if text.lower() in MISSING_MARKERS else text


def _normalize_text(s: pd.Series) -> pd.Series:
    return pd.Series([_scalar(v) for v in s.astype(object)], index=s.index, name=s.name, dtype=object)


def to_numeric(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    cleaned = [np.nan if pd.isna(v) else _NUMBER_NOISE.sub("", str(v)) for v in s.astype(object)]
    return pd.to_numeric(pd.Series(cleaned, index=s.index, name=s.name, dtype=object), errors="coerce").astype(float)


def _boolean(value: object) -> float:
    text = str(value).strip().lower()
    return 1.0 if text in TRUE_VALUES else 0.0 if text in FALSE_VALUES else np.nan


def to_boolean(s: pd.Series) -> pd.Series:
    """1.0 / 0.0 / NaN."""
    return s.astype(object).map(_boolean).astype(float)


def to_datetime(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce", format="mixed", utc=True).dt.tz_localize(None)


def looks_numeric(s: pd.Series) -> bool:
    sample = s.dropna().head(500)
    return len(sample) > 0 and to_numeric(sample).notna().mean() >= 0.9


def looks_boolean(s: pd.Series) -> bool:
    if pd.api.types.is_bool_dtype(s):
        return True
    values = {str(v).strip().lower() for v in s.dropna().unique()[:3]}
    return len(values) == 2 and len(values & TRUE_VALUES) == 1 and len(values & FALSE_VALUES) == 1


def looks_datetime(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if not is_textual(s):
        return False
    sample = s.dropna().astype(str).head(200)
    if sample.empty or sample.str.len().mean() > 40:
        return False
    if sample.map(lambda v: bool(_DATE_HINT.search(v))).mean() < 0.9:
        return False
    return to_datetime(sample).notna().mean() >= 0.9


def prepare_target(y: pd.Series, task_type: str) -> pd.Series:
    """Numeric target for regression; clean, homogeneous labels for classification."""
    if task_type == "regression":
        return to_numeric(y)
    if pd.api.types.is_bool_dtype(y):
        return y.astype(str).where(y.notna())
    if pd.api.types.is_numeric_dtype(y) and not (y.dropna() % 1 == 0).all():
        return y.astype(object)
    # 1.0 and 1 are the same class; a column with gaps is read as float.
    labels = [np.nan if pd.isna(v) else int(v) if isinstance(v, (int, float, np.number)) else str(v) for v in y]
    return pd.Series(labels, index=y.index, name=y.name, dtype=object)


def apply_cleaning(
    df: pd.DataFrame, plan: CleaningPlan, target: str, task_type: str
) -> tuple[pd.DataFrame, list[str]]:
    """Run the cleaning plan. Returns a new frame and a readable log of what changed."""
    log: list[str] = []
    df = df.copy()

    if plan.drop_duplicates and (n := int(df.duplicated().sum())):
        df = df.drop_duplicates()
        log.append(f"Dropped {n} duplicate rows.")

    if drops := [c for c in plan.drop_columns if c in df.columns and c != target]:
        df = df.drop(columns=drops)
        log.extend(f"Dropped column `{c}`: {plan.drop_columns[c]}." for c in drops)

    for col in plan.to_numeric:
        if col in df.columns and is_textual(df[col]):
            before = df[col].notna().sum()
            df[col] = to_numeric(df[col])
            lost = int(before - df[col].notna().sum())
            note = f" ({lost} unreadable values set to missing)" if lost else ""
            log.append(f"Converted `{col}` from text to numbers{note}.")

    df[target] = prepare_target(df[target], task_type)
    if n := int(df[target].isna().sum()):
        df = df[df[target].notna()]
        log.append(f"Dropped {n} rows with no target value.")

    if plan.min_class_count and task_type == "classification":
        counts = df[target].value_counts()
        rare = counts[counts < plan.min_class_count].index
        if len(rare):
            keep = ~df[target].isin(rare)
            log.append(
                f"Dropped {int((~keep).sum())} rows in {len(rare)} classes "
                f"with fewer than {plan.min_class_count} examples."
            )
            df = df[keep]

    return df.reset_index(drop=True), log
