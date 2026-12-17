"""Modeling and evaluation results."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from autoinsight.schemas.strategy import Strategy


class ModelScore(BaseModel):
    """Leaderboard row. Scores are cross-validation means in the metric's natural sign."""

    model_name: str
    score: float
    score_std: float = 0.0
    train_score: float
    r2_score: float | None = None
    r2_train_score: float | None = None
    fit_seconds: float = 0.0
    untuned_score: float | None = None  # set when tuned hyperparameters replaced the defaults


class EvaluationReport(BaseModel):
    """Diagnostics from the training split only. The hold-out is not touched here."""

    model_name: str
    metric: str
    cv_score: float
    cv_std: float
    train_score: float
    baseline_score: float
    skill: float  # 0 = no better than the baseline, 1 = perfect
    train_skill: float
    per_class_recall: dict[str, float] = {}
    importance: dict[str, float] = {}


class Attempt(BaseModel):
    """One pass through modeling, kept so the best valid one can be finalized."""

    id: int
    strategy: Strategy
    model_name: str
    cv_score: float
    skill: float
    baseline_score: float = 0.0
    leaderboard: list[ModelScore] = []
    note: str = ""
    valid: bool = True  # False once a reviewer attributes the score to leakage


class ThresholdPoint(BaseModel):
    """What one decision threshold would do, measured on out-of-fold training predictions."""

    threshold: float
    caught: int  # positives predicted as positive
    missed: int
    false_alarms: int


class FinalResult(BaseModel):
    model_name: str
    attempt_id: int
    cv_score: float
    holdout: dict[str, float]
    baseline_holdout: float | None = None
    confusion: dict[str, dict[str, int]] = {}
    positive: int | str | None = None  # the class a decision threshold applies to
    threshold: float | None = None
    threshold_curve: list[ThresholdPoint] = []
    # Average cost per hold-out row when the user priced a missed positive, in false alarms
    cost: float | None = None
    baseline_cost: float | None = None
    feature_importance: dict[str, float] = {}
    params: dict[str, Any] = {}
    n_train: int
    n_holdout: int
