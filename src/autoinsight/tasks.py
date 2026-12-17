"""Task registry: metrics and candidate models per task type.

To add a supervised task, add a `Task`. An unsupervised one (clustering) also needs its own
scoring in tools/modeling.py, because everything there assumes a target column.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR

from autoinsight.schemas import ModelPlan

LARGE_ROWS = 10_000  # exact gradient boosting gets slow above this
KERNEL_ROWS = 3_000  # kernel SVMs scale worse than quadratically
WEAK_SKILL = 0.05  # below this a model is not clearly better than the baseline

# (plan, seed) -> unfitted estimator, with default settings
Factory = Callable[[ModelPlan, int], Any]


@dataclass(frozen=True)
class Metric:
    scorer: str
    higher_is_better: bool = True


METRICS: dict[str, Metric] = {
    "accuracy": Metric("accuracy"),
    "balanced_accuracy": Metric("balanced_accuracy"),
    "f1": Metric("f1_weighted"),
    "f1_macro": Metric("f1_macro"),
    "roc_auc": Metric("roc_auc_ovr_weighted"),
    "precision": Metric("precision_weighted"),
    "recall": Metric("recall_weighted"),
    "r2": Metric("r2"),
    "rmse": Metric("neg_root_mean_squared_error", False),
    "mae": Metric("neg_mean_absolute_error", False),
    "mape": Metric("neg_mean_absolute_percentage_error", False),
}


def skill(score: float, baseline: float, metric: str) -> float:
    """Share of the gap between the baseline and a perfect score that the model closes."""
    if METRICS[metric].higher_is_better:
        return (score - baseline) / max(1.0 - baseline, 1e-9)
    return (baseline - score) / max(baseline, 1e-9)


@dataclass(frozen=True)
class Task:
    name: str
    metrics: tuple[str, ...]
    default_metric: str
    report_metrics: tuple[str, ...]  # computed on the hold-out
    models: dict[str, Factory]
    default: tuple[str, ...]
    large: tuple[str, ...]
    extra: tuple[str, ...]  # added when a reviewer asks for more model families

    def default_candidates(self, n_rows: int) -> list[str]:
        if n_rows > LARGE_ROWS:
            return list(self.large)
        return [m for m in self.default if n_rows <= KERNEL_ROWS or m not in ("SVC", "SVR")]


def _weight(p: ModelPlan) -> str | None:
    return "balanced" if p.balance_classes else None


CLASSIFIERS: dict[str, Factory] = {
    "LogisticRegression": lambda p, s: LogisticRegression(
        max_iter=2000, alpha=10.0 if p.regularized else 1.0, class_weight=_weight(p), random_state=s),
    "RandomForestClassifier": lambda p, s: RandomForestClassifier(
        n_estimators=200, max_depth=6 if p.regularized else None,
        min_samples_leaf=5 if p.regularized else 1, class_weight=_weight(p), random_state=s, n_jobs=-1),
    "GradientBoostingClassifier": lambda p, s: GradientBoostingClassifier(
        n_estimators=100, max_depth=2 if p.regularized else 3,
        subsample=0.7 if p.regularized else 1.0, random_state=s),
    "HistGradientBoostingClassifier": lambda p, s: HistGradientBoostingClassifier(
        max_depth=3 if p.regularized else None, l2_regularization=1.0 if p.regularized else 0.0,
        learning_rate=0.05 if p.regularized else 0.1, class_weight=_weight(p), random_state=s),
    "LGBMClassifier": lambda p, s: LGBMClassifier(
        n_estimators=200, learning_rate=0.05, num_leaves=7 if p.regularized else 31,
        min_child_samples=40 if p.regularized else 20, class_weight=_weight(p), random_state=s, verbose=-1),
    "SVC": lambda p, s: CalibratedClassifierCV(
        SVC(C=0.3 if p.regularized else 1.0, class_weight=_weight(p), random_state=s), ensemble=False),
    "ExtraTreesClassifier": lambda p, s: ExtraTreesClassifier(
        n_estimators=300, max_depth=8 if p.regularized else None,
        min_samples_leaf=3 if p.regularized else 1, class_weight=_weight(p), random_state=s, n_jobs=-1),
    "KNeighborsClassifier": lambda p, s: KNeighborsClassifier(n_neighbors=25 if p.regularized else 10),
}

REGRESSORS: dict[str, Factory] = {
    "LinearRegression": lambda p, s: LinearRegression(),
    "Ridge": lambda p, s: Ridge(alpha=20.0 if p.regularized else 1.0, random_state=s),
    "RandomForestRegressor": lambda p, s: RandomForestRegressor(
        n_estimators=200, max_depth=8 if p.regularized else None,
        min_samples_leaf=5 if p.regularized else 1, random_state=s, n_jobs=-1),
    "GradientBoostingRegressor": lambda p, s: GradientBoostingRegressor(
        n_estimators=100, max_depth=2 if p.regularized else 3,
        subsample=0.7 if p.regularized else 1.0, random_state=s),
    "HistGradientBoostingRegressor": lambda p, s: HistGradientBoostingRegressor(
        max_depth=3 if p.regularized else None, l2_regularization=1.0 if p.regularized else 0.0,
        learning_rate=0.05 if p.regularized else 0.1, random_state=s),
    "LGBMRegressor": lambda p, s: LGBMRegressor(
        n_estimators=200, learning_rate=0.05, num_leaves=7 if p.regularized else 31,
        min_child_samples=40 if p.regularized else 20, random_state=s, verbose=-1),
    "SVR": lambda p, s: SVR(C=0.3 if p.regularized else 1.0),
    "ExtraTreesRegressor": lambda p, s: ExtraTreesRegressor(
        n_estimators=300, max_depth=10 if p.regularized else None,
        min_samples_leaf=3 if p.regularized else 1, random_state=s, n_jobs=-1),
    "KNeighborsRegressor": lambda p, s: KNeighborsRegressor(n_neighbors=25 if p.regularized else 10),
}


def _boosting(t: Any) -> dict[str, Any]:
    return {
        "n_estimators": t.suggest_int("n_estimators", 100, 800, log=True),
        "learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "max_depth": t.suggest_int("max_depth", 2, 6),
        "subsample": t.suggest_float("subsample", 0.5, 1.0),
        "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 40, log=True),
    }


def _hist(t: Any) -> dict[str, Any]:
    return {
        "max_iter": t.suggest_int("max_iter", 50, 500, log=True),
        "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_leaf_nodes": t.suggest_int("max_leaf_nodes", 4, 63, log=True),
        "min_samples_leaf": t.suggest_int("min_samples_leaf", 5, 80, log=True),
        "l2_regularization": t.suggest_float("l2_regularization", 1e-3, 10, log=True),
    }


def _lightgbm(t: Any) -> dict[str, Any]:
    return {
        "n_estimators": t.suggest_int("n_estimators", 50, 800, log=True),
        "learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": t.suggest_int("num_leaves", 4, 63, log=True),
        "min_child_samples": t.suggest_int("min_child_samples", 5, 80, log=True),
        "subsample": t.suggest_float("subsample", 0.5, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": t.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True),
    }


def _forest(t: Any) -> dict[str, Any]:
    return {
        "max_depth": t.suggest_int("max_depth", 3, 30, log=True),
        "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 30, log=True),
        "max_features": t.suggest_float("max_features", 0.1, 1.0),
    }


# Model name -> (optuna trial) -> hyperparameters. A model without an entry is not tuned.
SEARCH: dict[str, Callable[[Any], dict[str, Any]]] = {
    "LogisticRegression": lambda t: {"alpha": t.suggest_float("alpha", 1e-3, 1e3, log=True)},
    "Ridge": lambda t: {"alpha": t.suggest_float("alpha", 1e-3, 1e4, log=True)},
    "SVC": lambda t: {"estimator__C": t.suggest_float("estimator__C", 1e-2, 1e2, log=True),
                      "estimator__gamma": t.suggest_float("estimator__gamma", 1e-4, 1, log=True)},
    "SVR": lambda t: {"C": t.suggest_float("C", 1e-2, 1e3, log=True),
                      "gamma": t.suggest_float("gamma", 1e-4, 1, log=True)},
    **{f"{name}{kind}": space for kind in ("Classifier", "Regressor") for name, space in {
        "GradientBoosting": _boosting, "HistGradientBoosting": _hist, "LGBM": _lightgbm,
        "RandomForest": _forest, "ExtraTrees": _forest,
        "KNeighbors": lambda t: {"n_neighbors": t.suggest_int("n_neighbors", 2, 60, log=True),
                                 "weights": t.suggest_categorical("weights", ["uniform", "distance"])},
    }.items()},
}

TASKS: dict[str, Task] = {
    "classification": Task(
        name="classification",
        metrics=("accuracy", "balanced_accuracy", "f1", "f1_macro", "roc_auc", "precision", "recall"),
        default_metric="accuracy",
        report_metrics=("accuracy", "balanced_accuracy", "f1", "f1_macro", "roc_auc"),
        models=CLASSIFIERS,
        default=("LogisticRegression", "RandomForestClassifier", "GradientBoostingClassifier", "LGBMClassifier", "SVC"),
        large=("LogisticRegression", "RandomForestClassifier", "LGBMClassifier"),
        extra=("ExtraTreesClassifier", "HistGradientBoostingClassifier", "KNeighborsClassifier"),
    ),
    "regression": Task(
        name="regression",
        metrics=("r2", "rmse", "mae", "mape"),
        default_metric="r2",
        report_metrics=("r2", "rmse", "mae"),
        models=REGRESSORS,
        default=("Ridge", "RandomForestRegressor", "GradientBoostingRegressor", "LGBMRegressor", "SVR"),
        large=("Ridge", "RandomForestRegressor", "LGBMRegressor"),
        extra=("ExtraTreesRegressor", "HistGradientBoostingRegressor", "KNeighborsRegressor"),
    ),
}
