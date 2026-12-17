"""Computes the DataProfile: everything the agents know about the data."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from autoinsight.schemas import ColumnProfile, DataProfile, TargetProfile
from autoinsight.tools.features import name_title_share
from autoinsight.tools.preprocessing import (
    is_textual,
    looks_boolean,
    looks_datetime,
    looks_numeric,
    prepare_target,
    to_datetime,
    to_numeric,
)

PROFILE_ROWS = 50_000
MAX_CLASSES_LISTED = 100
PURE_SHARE, MIN_PURE_ROWS = 0.97, 30
_ID_NAME = re.compile(r"(^|[^a-z])(id|uuid|guid|index|key)$|^unnamed", re.I)
_ID_CAMEL = re.compile(r"[a-z](Id|ID)$")


def profile_dataframe(
    df: pd.DataFrame, target: str, task_type: str, seed: int = 42, full: bool = False
) -> DataProfile:
    """Profile every column. Large data is sampled unless `full` is set."""
    sample = df if full or len(df) <= PROFILE_ROWS else df.sample(PROFILE_ROWS, random_state=seed).sort_index()
    y = prepare_target(sample[target], task_type)
    return DataProfile(
        n_rows=len(df),
        n_cols=df.shape[1],
        n_rows_profiled=len(sample),
        duplicate_rows=int(df.duplicated().sum()),
        memory_mb=round(float(df.memory_usage(deep=True).sum()) / 1e6, 2),
        columns=[_profile_column(sample[c], y, task_type) for c in sample.columns if c != target],
        target=profile_target(df[target]),
    )


def profile_target(s: pd.Series) -> TargetProfile:
    present = s.dropna()
    numeric = not is_textual(s) and not pd.api.types.is_bool_dtype(s) and not looks_datetime(s)
    if not numeric and is_textual(s) and looks_numeric(s):
        present, numeric = to_numeric(present).dropna(), True
    n_unique = int(present.nunique())
    fractional = bool(numeric and (present % 1 != 0).any())
    labels = present.astype(int) if numeric and not fractional else present
    return TargetProfile(
        name=str(s.name),
        missing_pct=_pct(s.isna().mean()),
        n_unique=n_unique,
        is_numeric=numeric,
        is_float=fractional,
        skew=_skew(present.astype(float)) if numeric else None,
        min=float(present.min()) if numeric and n_unique else None,
        max=float(present.max()) if numeric and n_unique else None,
        class_counts=(
            {str(k): int(v) for k, v in labels.value_counts().items()} if n_unique <= MAX_CLASSES_LISTED else {}
        ),
    )


def _profile_column(s: pd.Series, y: pd.Series, task_type: str) -> ColumnProfile:
    present = s.dropna()
    n_unique = int(present.nunique())
    ratio = n_unique / max(len(present), 1)
    info = ColumnProfile(
        name=str(s.name),
        type="categorical",
        dtype=str(s.dtype),
        missing_pct=_pct(s.isna().mean()),
        n_unique=n_unique,
        unique_ratio=round(ratio, 4),
        constant=n_unique <= 1,
    )
    if present.empty:
        return info

    if looks_boolean(s):
        info.type = "boolean"
        info.top_values = _top(present)
    elif looks_datetime(s):
        info.type = "datetime"
        dates = to_datetime(present).dropna()
        info.stats = {"min": str(dates.min()), "max": str(dates.max())}
        info.has_time = bool((dates.dt.hour != 0).any())
    elif not is_textual(s) or looks_numeric(s):
        info.type = "numeric"
        info.numeric_as_text = is_textual(s)
        values = to_numeric(present).dropna()
        _fill_numeric(info, values)
        # An ID is a near-unique whole number that is named like one or simply counts up.
        whole = bool((values % 1 == 0).all())
        named = bool(_ID_NAME.search(info.name) or _ID_CAMEL.search(info.name))
        counts_up = len(values) > 20 and bool((values.diff().dropna() == 1).mean() > 0.95)
        info.id_like = ratio > 0.98 and whole and (named or counts_up)
    else:
        words = present.head(1000).astype(str).str.split().str.len().mean()
        if name_title_share(present) >= 0.7:
            info.type, info.name_title = "text", True
        elif words >= 3 and n_unique > 20 and ratio > 0.1:
            info.type = "text"
        else:
            info.id_like = ratio > 0.98 and len(present) > 20
            if n_unique <= 50 and not info.id_like:
                info.top_values = _top(present)

    if info.type != "text" and not info.id_like and not info.constant:
        info.target_association = _association(s, y, info.type, task_type)
    if task_type == "classification":
        info.filled_after_outcome = _filled_after_outcome(s, y)
    return info


def _filled_after_outcome(s: pd.Series, y: pd.Series) -> str | None:
    """Does being filled in, or being empty, go with a single class far more than chance allows?"""
    y = y.dropna().astype(str)
    filled = s.notna().loc[y.index]
    for state, mask in (("filled in", filled), ("empty", ~filled)):
        if mask.sum() < MIN_PURE_ROWS or (~mask).sum() < MIN_PURE_ROWS:
            return None
        inside, overall = y[mask].value_counts(normalize=True), y.value_counts(normalize=True)
        label = inside.index[0]
        if inside.iloc[0] >= PURE_SHARE and overall[label] <= PURE_SHARE - 0.1:
            return f"{inside.iloc[0]:.0%} of rows where it is {state} are '{label[:30]}', against {overall[label]:.0%} overall"
    return None


def _fill_numeric(info: ColumnProfile, v: pd.Series) -> None:
    q1, median, q3 = (float(v.quantile(q)) for q in (0.25, 0.5, 0.75))
    stats = {"mean": v.mean(), "std": v.std(), "min": v.min(), "q1": q1, "median": median, "q3": q3, "max": v.max()}
    info.stats = {k: float(f"{x:.5g}") for k, x in stats.items() if pd.notna(x)}
    info.skew = _skew(v)
    if (iqr := q3 - q1) > 0:
        info.outlier_pct = _pct(((v < q1 - 3 * iqr) | (v > q3 + 3 * iqr)).mean())


def _pct(share: float) -> float:
    return round(float(share) * 100, 2)


def _top(s: pd.Series, n: int = 5) -> dict[str, float]:
    return {str(k)[:40]: round(float(v), 3) for k, v in s.value_counts(normalize=True).head(n).items()}


def _skew(v: pd.Series) -> float | None:
    value = v.skew() if len(v) > 2 else np.nan
    return round(float(value), 2) if pd.notna(value) else None


# ---------------------------------------------------------------------------
# Association with the target
# ---------------------------------------------------------------------------

def _association(x: pd.Series, y: pd.Series, kind: str, task_type: str) -> float | None:
    """Univariate strength in 0..1, corrected so wide categoricals do not look predictive."""
    numeric = kind in ("numeric", "datetime")
    if kind == "datetime":
        x = to_datetime(x)
        x = (x - x.min()).dt.total_seconds()
    elif numeric:
        x = to_numeric(x)
    mask = x.notna() & y.notna()
    x, y = x[mask], y[mask]
    if len(x) < 10 or x.nunique() < 2 or y.nunique() < 2:
        return None
    if numeric and task_type == "regression":
        value = max(abs(x.corr(y)), abs(x.rank().corr(y.rank())))
    elif numeric:
        value = _correlation_ratio(x, y)
    elif task_type == "regression":
        value = _correlation_ratio(y, x)
    else:
        value = _cramers_v(x, y)
    return round(float(value), 3) if np.isfinite(value) else None


def _correlation_ratio(values: pd.Series, groups: pd.Series) -> float:
    values = values.astype(float)
    grouped = values.groupby(groups.astype(str))
    total = float(((values - values.mean()) ** 2).sum())
    n, k = len(values), grouped.ngroups
    if total == 0 or n <= k:
        return 0.0
    within = float(((values - grouped.transform("mean")) ** 2).sum())
    return float(np.sqrt(max(0.0, 1 - (within / total) * (n - 1) / (n - k))))


def _cramers_v(a: pd.Series, b: pd.Series) -> float:
    table = pd.crosstab(a.astype(str), b.astype(str)).to_numpy(dtype=float)
    n = table.sum()
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / n
    phi2 = float((((table - expected) ** 2) / expected).sum() / n)
    r, c = table.shape
    phi2 = max(0.0, phi2 - (r - 1) * (c - 1) / (n - 1))
    r_adj, c_adj = r - (r - 1) ** 2 / (n - 1), c - (c - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2 / max(min(r_adj, c_adj) - 1, 1e-9)))
