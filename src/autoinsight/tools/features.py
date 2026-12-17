"""Feature construction and encoding as one sklearn pipeline.

`FeatureBuilder` turns raw columns into typed columns, row by row. The ColumnTransformer
after it holds every step that learns from data, so cross-validation refits it on each
training fold and the exported model accepts raw rows.
"""

from __future__ import annotations

import re
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    TargetEncoder,
)

from autoinsight.schemas import Strategy
from autoinsight.tools.preprocessing import normalize_frame, to_boolean, to_datetime, to_numeric

MISSING = "__missing__"

# "Surname, Title. First" names: the title carries signal, the rest identifies a person.
_TITLE_RE = re.compile(r",\s*([A-Za-z ]{1,15})\.")
_RARE = ("Dr", "Rev", "Col", "Major", "Capt", "Sir", "Lady", "the Countess", "Countess", "Jonkheer", "Don", "Dona")
_TITLES = {
    "Mr": "Mr", "Mrs": "Mrs", "Mme": "Mrs", "Miss": "Miss", "Ms": "Miss", "Mlle": "Miss", "Master": "Master",
    **dict.fromkeys(_RARE, "Rare"),
}

# Sibling/spouse and parent/child counts combine into a family size.
_SIBLING_NAMES = {"sibsp", "siblings", "sibling_spouse", "sib_sp", "num_siblings"}
_PARENT_NAMES = {"parch", "parents", "parent_child", "par_ch", "num_parents"}

DATE_PARTS = ("year", "month", "day", "day_of_week", "hour")
_EPOCH = pd.Timestamp("2000-01-01")


def _title(value: object) -> str:
    match = _TITLE_RE.search(str(value))
    return _TITLES.get(match.group(1).strip(), "Other") if match else "Other"


def name_title_share(s: pd.Series) -> float:
    """Share of sampled values that contain a known title."""
    sample = s.dropna().head(100)
    return float((sample.map(_title) != "Other").mean()) if len(sample) else 0.0


def _label(value: object) -> str:
    """Stable string label, so 3, 3.0 and "3" are the same category."""
    if pd.isna(value):
        return MISSING
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def _document(value: object) -> str:
    return "" if pd.isna(value) else str(value)


def _log1p(x):
    return np.log1p(np.clip(np.asarray(x, dtype=float), 0, None))


class FeatureBuilder(TransformerMixin, BaseEstimator):
    """Stateless: raw columns in, typed and derived columns out."""

    def __init__(self, numeric=(), boolean=(), datetime=(), categorical=(), text=(), name_title=(),
                 interactions=(), polynomials=()):
        self.numeric = numeric
        self.boolean = boolean
        self.datetime = datetime
        self.categorical = categorical
        self.text = text
        self.name_title = name_title
        self.interactions = interactions
        self.polynomials = polynomials

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def family_columns(self) -> tuple[str, str] | None:
        sibling = next((c for c in self.numeric if c.lower() in _SIBLING_NAMES), None)
        parent = next((c for c in self.numeric if c.lower() in _PARENT_NAMES), None)
        return (sibling, parent) if sibling and parent else None

    def derived_numeric(self) -> list[str]:
        names = [f"{a}_x_{b}" for a, b in combinations(self.interactions, 2)]
        names += [f"{c}_pow2" for c in self.polynomials]
        return names + (["family_size"] if self.family_columns() else [])

    def date_columns(self) -> list[str]:
        return [f"{c}_{part}" for c in self.datetime for part in (*DATE_PARTS, "elapsed_days")]

    def transform(self, X):
        wanted = [*self.numeric, *self.boolean, *self.datetime, *self.categorical, *self.text, *self.name_title]
        if absent := [c for c in wanted if c not in X.columns]:
            raise ValueError(f"Input is missing columns the model was trained on: {absent}")
        X = normalize_frame(X[wanted])
        out: dict[str, pd.Series] = {c: to_numeric(X[c]) for c in self.numeric}
        for a, b in combinations(self.interactions, 2):
            out[f"{a}_x_{b}"] = out[a] * out[b]
        for c in self.polynomials:
            out[f"{c}_pow2"] = out[c] ** 2
        if family := self.family_columns():
            out["family_size"] = out[family[0]] + out[family[1]] + 1
        for c in self.boolean:
            out[c] = to_boolean(X[c])
        for c in self.datetime:
            dates = to_datetime(X[c])
            for part in DATE_PARTS:
                out[f"{c}_{part}"] = getattr(dates.dt, part).astype(float)
            out[f"{c}_elapsed_days"] = (dates - _EPOCH).dt.total_seconds() / 86400
        for c in self.categorical:
            out[c] = X[c].astype(object).map(_label, na_action=None).astype(object)
        for c in self.name_title:
            out[f"{c}_title"] = X[c].astype(object).map(_title).astype(object)
        for c in self.text:
            out[f"{c}_text"] = X[c].astype(object).map(_document).astype(object)
        return pd.DataFrame(out, index=X.index)


class Winsorizer(TransformerMixin, BaseEstimator):
    """Clips each column to IQR fences learned on the training fold."""

    def __init__(self, factor: float = 3.0):
        self.factor = factor

    def fit(self, X, y=None):
        values = pd.DataFrame(X).astype(float)
        q1, q3 = values.quantile(0.25).to_numpy(), values.quantile(0.75).to_numpy()
        width = np.where(q3 > q1, self.factor * (q3 - q1), np.inf)
        self.low_, self.high_ = q1 - width, q3 + width
        self.n_features_in_ = values.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


class TrainingRange(Winsorizer):
    """Clips each column to the range seen in training, so linear models do not extrapolate
    from a value larger than any they learned from. Trees already behave this way."""

    def fit(self, X, y=None):
        values = pd.DataFrame(X).astype(float)
        self.low_, self.high_ = values.min().fillna(-np.inf).to_numpy(), values.max().fillna(np.inf).to_numpy()
        self.n_features_in_ = values.shape[1]
        return self


def build_preprocessor(strategy: Strategy, task_type: str, n_classes: int, seed: int) -> Pipeline:
    """Translate a Strategy into an unfitted preprocessing pipeline."""
    plan, cleaning = strategy.features, strategy.cleaning
    builder = FeatureBuilder(
        numeric=plan.numeric, boolean=plan.boolean, datetime=plan.datetime,
        categorical=list(plan.categorical), text=plan.text, name_title=plan.name_title,
        interactions=plan.interactions, polynomials=plan.polynomials,
    )
    branches: list[tuple] = []

    numeric = [*plan.numeric, *builder.derived_numeric()]
    for clip in (False, True):
        for log in (False, True):
            cols = [c for c in numeric if (c in cleaning.clip_outliers) == clip and (c in plan.log_transform) == log]
            if not cols:
                continue
            steps: list[tuple] = [("clip", Winsorizer() if clip else TrainingRange())]
            if log:
                steps.append(("log", FunctionTransformer(_log1p, feature_names_out="one-to-one")))
            steps.append(("impute", SimpleImputer(
                strategy=cleaning.impute_numeric, add_indicator=cleaning.missing_indicators, keep_empty_features=True)))
            steps.append(("scale", StandardScaler()))
            branches.append((f"num{'_clip' * clip}{'_log' * log}", Pipeline(steps), cols))

    if plan.datetime:
        branches.append(("date", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), builder.date_columns()))
    if plan.boolean:
        branches.append(("bool", SimpleImputer(strategy="most_frequent", keep_empty_features=True), list(plan.boolean)))

    by_encoding: dict[str, list[str]] = {}
    for col, encoding in plan.categorical.items():
        by_encoding.setdefault(encoding, []).append(col)
    if plan.name_title:
        by_encoding.setdefault("onehot", []).extend(f"{c}_title" for c in plan.name_title)
    if cols := by_encoding.get("onehot"):
        branches.append(("onehot", OneHotEncoder(
            handle_unknown="infrequent_if_exist", drop="if_binary",
            max_categories=plan.max_categories, sparse_output=False), cols))
    if cols := by_encoding.get("ordinal"):
        branches.append(("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cols))
    if cols := by_encoding.get("target"):
        kind = "continuous" if task_type == "regression" else "binary" if n_classes == 2 else "multiclass"
        folds = (KFold if task_type == "regression" else StratifiedKFold)(5, shuffle=True, random_state=seed)
        branches.append(("target", Pipeline([
            ("encode", TargetEncoder(target_type=kind, cv=folds)),
            ("scale", StandardScaler()),
        ]), cols))
    for col in plan.text:
        branches.append((f"text_{col}", TfidfVectorizer(
            max_features=plan.tfidf_max_features, min_df=2, stop_words="english",
            ngram_range=(1, 2), sublinear_tf=True), f"{col}_text"))

    return Pipeline([("build", builder), ("encode", ColumnTransformer(branches, sparse_threshold=0))])
