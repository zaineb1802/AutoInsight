"""Cross-validated model selection, diagnostics and the final hold-out test.

Protocol: the leaderboard and every reviewer decision use cross-validation on the training
split only. The hold-out is scored once, after the review loops are over.
"""

from __future__ import annotations

import logging
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, get_scorer
from sklearn.model_selection import (
    FixedThresholdClassifier,
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_score,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from autoinsight.config import Settings
from autoinsight.schemas import EvaluationReport, FinalResult, ModelScore, SplitPlan, Strategy, ThresholdPoint
from autoinsight.tasks import METRICS, SEARCH, TASKS, skill
from autoinsight.tools.features import build_preprocessor
from autoinsight.tools.preprocessing import FALSE_VALUES, TRUE_VALUES, to_datetime

logger = logging.getLogger("autoinsight.tools.modeling")

IMPORTANCE_ROWS = 1_000
SPLIT_KEY = "__split__"  # helper column with each row's date or entity; never a feature

Fold = tuple[np.ndarray, np.ndarray]  # row positions to train on and to test on

# Metrics that a decision threshold can improve, on boolean arrays
THRESHOLD_METRICS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "f1": lambda a, p: f1_score(a, p, average="weighted"),
    "f1_macro": lambda a, p: f1_score(a, p, average="macro"),
    "balanced_accuracy": balanced_accuracy_score,
}

# Expected inside CV folds and already handled: unseen categories become the "infrequent"
# level, and a non-converged linear model simply ranks lower.
warnings.filterwarnings("ignore", message="Found unknown categories")
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message="X does not have valid feature names")


class WithinRange(RegressorMixin, BaseEstimator):
    """Keeps predictions inside the range of the training target."""

    def __init__(self, regressor: Any):
        self.regressor = regressor

    def fit(self, X, y, **fit_params):
        self.regressor_ = clone(self.regressor).fit(X, y, **fit_params)
        self.low_, self.high_ = float(np.min(y)), float(np.max(y))
        return self

    def predict(self, X):
        return np.clip(self.regressor_.predict(X), self.low_, self.high_)


def build_model(strategy: Strategy, task_type: str, model_name: str, seed: int) -> Any:
    plan = strategy.modeling
    model = TASKS[task_type].models[model_name](plan, seed)
    model.set_params(**plan.params.get(model_name, {}))
    if plan.log_target and task_type == "regression":
        model = TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)
    if task_type == "regression":
        model = WithinRange(model)
    if plan.threshold is not None and task_type == "classification":
        model = FixedThresholdClassifier(
            model, threshold=plan.threshold, pos_label=plan.positive, response_method="predict_proba")
    return model


def build_pipeline(strategy: Strategy, task_type: str, model_name: str, n_classes: int, seed: int) -> Pipeline:
    """Raw rows in, predictions out. This is also what gets exported."""
    steps = build_preprocessor(strategy, task_type, n_classes, seed).steps
    return Pipeline([*steps, ("model", build_model(strategy, task_type, model_name, seed))])


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------

def add_split_key(df: pd.DataFrame, plan: SplitPlan) -> pd.DataFrame:
    """Copy the date or entity of each row into a helper column that survives cleaning."""
    if plan.kind == "random":
        return df
    values = df[plan.column]
    if plan.kind == "group":
        # A row without an entity is its own entity.
        key = values.astype(object).where(values.notna(), [f"row {i}" for i in range(len(df))]).astype(str)
    else:
        key = values if pd.api.types.is_numeric_dtype(values) else to_datetime(values)
    return df.assign(**{SPLIT_KEY: key})


def can_stratify(y: pd.Series, n_parts: int = 2) -> bool:
    return y.value_counts().min() >= n_parts


def split(
    df: pd.DataFrame, target: str, task_type: str, plan: SplitPlan, settings: Settings
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training rows and hold-out: random, the most recent rows, or entities not seen in training."""
    if plan.kind == "time":
        ordered = df.sort_values(SPLIT_KEY, kind="stable", na_position="first")
        cut = int(len(ordered) * (1 - settings.test_size))
        keys = ordered[SPLIT_KEY]
        # Rows of one date stay together, unless a few dates cover most of the data.
        tidy = int((keys < keys.iloc[cut]).sum() + keys.isna().sum())
        cut = tidy if tidy > len(ordered) / 2 else cut
        train, holdout = ordered.iloc[:cut], ordered.iloc[cut:]
    elif plan.kind == "group":
        parts = min(round(1 / settings.test_size), df[SPLIT_KEY].nunique())
        kfold = StratifiedGroupKFold if task_type == "classification" else GroupKFold
        folds = kfold(max(parts, 2), shuffle=True, random_state=settings.seed).split(
            df, df[target].astype(str) if task_type == "classification" else df[target], df[SPLIT_KEY])
        train, holdout = (df.iloc[i] for i in next(folds))
    else:
        stratify = df[target] if task_type == "classification" and can_stratify(df[target]) else None
        train, holdout = train_test_split(
            df, test_size=settings.test_size, random_state=settings.seed, stratify=stratify)
    return train.reset_index(drop=True), holdout.reset_index(drop=True)


def subsample(df: pd.DataFrame, target: str, task_type: str, n: int, seed: int) -> pd.DataFrame:
    """At most n rows, in their original order."""
    if len(df) <= n:
        return df
    stratify = df[target] if task_type == "classification" and can_stratify(df[target]) else None
    part, _ = train_test_split(df, train_size=n, random_state=seed, stratify=stratify)
    return part.sort_index().reset_index(drop=True)


def features_and_target(df: pd.DataFrame, target: str, task_type: str) -> tuple[pd.DataFrame, pd.Series]:
    y = df[target]
    if task_type == "regression":
        y = y.astype(float)
    elif y.map(type).nunique() == 1 and isinstance(y.iloc[0], (int, np.integer)):
        y = y.astype(int)
    else:
        y = y.astype(str).astype(object)
    return df.drop(columns=[target, SPLIT_KEY], errors="ignore"), y


def make_folds(data: pd.DataFrame, y: pd.Series, task_type: str, plan: SplitPlan, n: int, seed: int) -> list[Fold]:
    """Cross-validation folds that respect the split plan."""
    classify = task_type == "classification"
    if plan.kind == "time":
        # Early folds train on the oldest rows only, which may miss a class; use fewer folds then.
        for k in range(min(n, len(y) // 10), 1, -1):
            folds = list(TimeSeriesSplit(k).split(data))
            if not classify or all(y.iloc[a].nunique() == y.nunique() for a, _ in folds):
                return folds
        logger.warning("Too few examples per class for time-ordered folds; using random ones")
    if classify:
        n_folds = min(n, int(y.value_counts().min()))
    else:
        n_folds = min(n, len(y))
    if plan.kind == "group":
        n_folds = min(n_folds, data[SPLIT_KEY].nunique())
        if n_folds >= 2:
            kfold = StratifiedGroupKFold if classify else GroupKFold
            return list(kfold(n_folds, shuffle=True, random_state=seed).split(data, y, data[SPLIT_KEY]))
    if classify and n_folds >= 2:
        return list(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(data, y))
    return list(KFold(min(n, len(y)), shuffle=True, random_state=seed).split(data))


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------

def _natural(raw: float, metric: str) -> float:
    """sklearn negates error metrics; undo that."""
    return float(raw) if METRICS[metric].higher_is_better else -float(raw)


def _dummy(task_type: str):
    return DummyRegressor() if task_type == "regression" else DummyClassifier(strategy="most_frequent")


@dataclass
class TrainingData:
    """The training split prepared for cross-validation. `folds` are the ones every score uses."""

    X: pd.DataFrame
    y: pd.Series
    folds: list[Fold]
    search_folds: list[Fold]  # different folds for searching, so a lucky choice does not confirm itself
    task_type: str
    metric: str
    seed: int

    @classmethod
    def prepare(cls, train: pd.DataFrame, target: str, task_type: str, metric: str, plan: SplitPlan,
                settings: Settings) -> TrainingData:
        data = subsample(train, target, task_type, settings.max_cv_rows, settings.seed)
        X, y = features_and_target(data, target, task_type)
        return cls(X, y, make_folds(data, y, task_type, plan, settings.cv_folds, settings.seed),
                   make_folds(data, y, task_type, plan, 3, settings.seed + 1), task_type, metric, settings.seed)

    def pipeline(self, strategy: Strategy, model_name: str) -> Pipeline:
        return build_pipeline(strategy, self.task_type, model_name, self.y.nunique(), self.seed)

    def better(self, a: float, b: float) -> bool:
        return a > b if METRICS[self.metric].higher_is_better else a < b

    def rank(self, rows: list[ModelScore]) -> list[ModelScore]:
        return sorted(rows, key=lambda r: r.score, reverse=METRICS[self.metric].higher_is_better)

    def score(self, strategy: Strategy, model_name: str) -> ModelScore:
        """Cross-validate one model under one plan."""
        started = time.perf_counter()
        scoring = {"main": METRICS[self.metric].scorer}
        if self.task_type == "regression":
            scoring["r2"] = "r2"
        result = cross_validate(self.pipeline(strategy, model_name), self.X, self.y, cv=self.folds,
                                scoring=scoring, return_train_score=True, error_score="raise")
        if not np.isfinite(result["test_main"]).all():
            raise ValueError(f"{self.metric} is undefined on at least one fold")
        row = ModelScore(
            model_name=model_name,
            score=round(_natural(result["test_main"].mean(), self.metric), 4),
            score_std=round(float(result["test_main"].std()), 4),
            train_score=round(_natural(result["train_main"].mean(), self.metric), 4),
            fit_seconds=round(time.perf_counter() - started, 1),
        )
        if self.task_type == "regression":
            row.r2_score = round(float(result["test_r2"].mean()), 4)
            row.r2_train_score = round(float(result["train_r2"].mean()), 4)
        return row

    def out_of_fold(self, strategy: Strategy, model_name: str, folds: list[Fold], method: str) -> tuple[pd.Series, list]:
        """Predictions for rows the model did not train on. Time-ordered folds leave out the oldest rows."""
        parts, classes = [], []
        for fit, test in folds:
            pipe = self.pipeline(strategy, model_name).fit(self.X.iloc[fit], self.y.iloc[fit])
            values = getattr(pipe, method)(self.X.iloc[test])
            classes = list(pipe.classes_)
            parts.append(pd.Series(list(values), index=self.y.index[test]))
        return pd.concat(parts).sort_index(), classes


def rank_models(data: TrainingData, strategy: Strategy) -> tuple[list[ModelScore], dict[str, str]]:
    """Cross-validate every candidate. Returns the leaderboard (best first) and failures."""
    board: list[ModelScore] = []
    failures: dict[str, str] = {}
    for name in strategy.modeling.candidates:
        try:
            row = data.score(strategy, name)
        except Exception as exc:
            failures[name] = str(exc).strip().split("\n")[0][:200]
            logger.warning("  %s failed: %s", name, failures[name])
            continue
        board.append(row)
        logger.info("  %s: %s %.4f ± %.4f (train %.4f)", name, data.metric, row.score, row.score_std, row.train_score)
    return data.rank(board), failures


# ---------------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------------

def tune(data: TrainingData, strategy: Strategy, default: ModelScore, settings: Settings) -> tuple[Strategy, ModelScore] | None:
    """Search hyperparameters on the search folds. Returns the tuned plan and score, or None when
    the result does not also beat the current settings on the leaderboard folds."""
    name = default.model_name
    if name not in SEARCH or settings.tune_trials < 1:
        return None
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    scorer = get_scorer(METRICS[data.metric].scorer)

    # The preprocessing does not change between trials, so run it once per fold.
    encoded = []
    for fit, test in data.search_folds:
        steps = build_preprocessor(strategy, data.task_type, data.y.nunique(), data.seed)
        X_fit = steps.fit_transform(data.X.iloc[fit], data.y.iloc[fit])
        encoded.append((X_fit, data.y.iloc[fit], steps.transform(data.X.iloc[test]), data.y.iloc[test]))

    def objective(trial: optuna.Trial) -> float:
        plan = strategy.model_copy(deep=True)
        plan.modeling.params[name] = SEARCH[name](trial)
        trial.set_user_attr("params", plan.modeling.params[name])
        model = build_model(plan, data.task_type, name, data.seed)
        return float(np.mean([scorer(clone(model).fit(a, b), c, d) for a, b, c, d in encoded]))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=data.seed))
    study.optimize(objective, n_trials=settings.tune_trials, timeout=settings.tune_seconds, catch=(ValueError,))
    if not any(t.state.name == "COMPLETE" for t in study.trials):
        return None

    tuned = strategy.model_copy(deep=True)
    tuned.modeling.params[name] = study.best_trial.user_attrs["params"]
    row = data.score(tuned, name)
    kept = data.better(row.score, default.score)
    logger.info("  %s: %d trials, %s %.4f -> %.4f (%s)", name, len(study.trials), data.metric, default.score, row.score,
                "kept" if kept else "no real gain, defaults kept")
    if not kept:
        return None
    row.untuned_score = default.score
    return tuned, row


# ---------------------------------------------------------------------------
# Decision threshold
# ---------------------------------------------------------------------------

def positive_class(y: pd.Series) -> Any:
    """The "yes" of a two-class target: the label that reads as true, otherwise the rarer one."""
    counts = y.value_counts()
    truthy = [c for c in counts.index if str(c).lower() in TRUE_VALUES]
    falsy = [c for c in counts.index if str(c).lower() in FALSE_VALUES]
    return truthy[0] if len(truthy) == len(falsy) == 1 else counts.index[-1]


def decision_cost(actual: np.ndarray, predicted: np.ndarray, miss_cost: float) -> float:
    """Average cost per row, where a false alarm costs 1. Both arrays are True for the positive class."""
    return float((miss_cost * (actual & ~predicted) + (~actual & predicted)).mean())


def choose_threshold(
    data: TrainingData, strategy: Strategy, best: ModelScore, miss_cost: float | None
) -> tuple[Strategy, ModelScore, list[ThresholdPoint]]:
    """Pick the probability from which the positive class is predicted.

    With a miss cost, the cheapest one. Otherwise the best one for the metric, if that also
    beats the usual 0.5 on the leaderboard folds.
    """
    if data.task_type != "classification" or data.y.nunique() != 2:
        return strategy, best, []
    name, positive = best.model_name, positive_class(data.y)

    def probabilities(folds: list[Fold]) -> tuple[np.ndarray, np.ndarray]:
        rows, classes = data.out_of_fold(strategy, name, folds, "predict_proba")
        chance = np.array([row[classes.index(positive)] for row in rows])
        return (data.y.loc[rows.index] == positive).to_numpy(), chance

    actual, chance = probabilities(data.search_folds)
    grid = np.round(np.arange(0.02, 0.99, 0.02), 2)
    chosen = strategy.model_copy(deep=True)
    if miss_cost is not None:
        threshold = min(grid, key=lambda t: (decision_cost(actual, chance >= t, miss_cost), abs(t - 0.5)))
    elif data.metric in THRESHOLD_METRICS:
        threshold = max(grid, key=lambda t: (round(THRESHOLD_METRICS[data.metric](actual, chance >= t), 4), -abs(t - 0.5)))
    else:
        threshold = 0.5
    chosen.modeling.threshold, chosen.modeling.positive = float(threshold), positive
    row = data.score(chosen, name) if threshold != 0.5 else best
    if miss_cost is None and not data.better(row.score, best.score):
        chosen.modeling.threshold = 0.5
        row = best
    else:
        row.untuned_score = best.untuned_score
        logger.info("  Decision threshold for '%s': %.2f (%s %.4f -> %.4f)", positive, threshold, data.metric, best.score, row.score)

    actual, chance = probabilities(data.folds)
    curve = [
        ThresholdPoint(threshold=float(t), caught=int((actual & (chance >= t)).sum()),
                       missed=int((actual & (chance < t)).sum()), false_alarms=int((~actual & (chance >= t)).sum()))
        for t in grid
    ]
    return chosen, row, curve


# ---------------------------------------------------------------------------
# Diagnostics and the final test
# ---------------------------------------------------------------------------

def importance(pipe: Any, X: pd.DataFrame, y: pd.Series, metric: str, seed: int) -> dict[str, float]:
    """Permutation importance per raw input column, as shares that sum to 1."""
    if len(X) > IMPORTANCE_ROWS:
        X = X.sample(IMPORTANCE_ROWS, random_state=seed)
        y = y.loc[X.index]
    used = pipe.named_steps["build"]
    columns = [*used.numeric, *used.boolean, *used.datetime, *used.categorical, *used.text, *used.name_title]
    X = X[columns]
    result = permutation_importance(pipe, X, y, scoring=METRICS[metric].scorer, n_repeats=5, random_state=seed)
    values = np.clip(result.importances_mean, 0, None)
    if values.sum() <= 0:
        return {}
    shares = sorted(zip(columns, values / values.sum(), strict=True), key=lambda kv: -kv[1])
    return {c: round(float(v), 4) for c, v in shares}


def diagnose(data: TrainingData, strategy: Strategy, best: ModelScore) -> EvaluationReport:
    """Everything the evaluation reviewer needs, computed on the training split."""
    X, y, metric = data.X, data.y, data.metric
    constant = np.zeros((len(y), 1))
    baseline = _natural(
        cross_val_score(_dummy(data.task_type), constant, y, cv=data.folds, scoring=METRICS[metric].scorer).mean(), metric)

    recalls: dict[str, float] = {}
    if data.task_type == "classification":
        predicted, _ = data.out_of_fold(strategy, best.model_name, data.folds, "predict")
        actual = y.loc[predicted.index]
        recalls = {str(k): round(float(v), 3) for k, v in (predicted == actual).groupby(actual).mean().items()}

    fit, test = data.folds[-1]
    pipe = data.pipeline(strategy, best.model_name).fit(X.iloc[fit], y.iloc[fit])

    return EvaluationReport(
        model_name=best.model_name,
        metric=metric,
        cv_score=best.score,
        cv_std=best.score_std,
        train_score=best.train_score,
        baseline_score=round(baseline, 4),
        skill=round(skill(best.score, baseline, metric), 4),
        train_skill=round(skill(best.train_score, baseline, metric), 4),
        per_class_recall=recalls,
        importance=importance(pipe, X.iloc[test], y.iloc[test], metric, data.seed),
    )


def finalize(
    train: pd.DataFrame, holdout: pd.DataFrame, target: str, task_type: str, metric: str,
    strategy: Strategy, model_name: str, attempt_id: int, cv_score: float, settings: Settings,
    miss_cost: float | None = None,
) -> tuple[Pipeline, FinalResult]:
    """Fit on the training split and score the hold-out. Called once per run."""
    data = subsample(train, target, task_type, settings.max_fit_rows, settings.seed)
    X, y = features_and_target(data, target, task_type)
    X_test, y_test = features_and_target(holdout, target, task_type)
    pipe = build_pipeline(strategy, task_type, model_name, y.nunique(), settings.seed)
    pipe.fit(X, y)

    scores: dict[str, float] = {}
    for name in dict.fromkeys((metric, *TASKS[task_type].report_metrics)):
        try:
            value = _natural(get_scorer(METRICS[name].scorer)(pipe, X_test, y_test), name)
        except ValueError as exc:  # e.g. ROC AUC when a rare class is absent from the hold-out
            logger.warning("Hold-out %s is undefined: %s", name, exc)
            continue
        if np.isfinite(value):
            scores[name] = round(value, 4)

    dummy = _dummy(task_type).fit(np.zeros((len(y), 1)), y)
    baseline = _natural(get_scorer(METRICS[metric].scorer)(dummy, np.zeros((len(y_test), 1)), y_test), metric)

    confusion: dict[str, dict[str, int]] = {}
    if task_type == "classification" and y.nunique() <= 10:
        labels = sorted(set(y) | set(y_test))
        matrix = confusion_matrix(y_test, pipe.predict(X_test), labels=labels)
        confusion = {
            str(a): {str(b): int(matrix[i, j]) for j, b in enumerate(labels)} for i, a in enumerate(labels)
        }

    plan = strategy.modeling
    cost = baseline_cost = None
    if miss_cost is not None and plan.threshold is not None:
        actual = (y_test == plan.positive).to_numpy()
        cost = decision_cost(actual, pipe.predict(X_test) == plan.positive, miss_cost)
        # Without a model the choice is to treat every row the same way.
        baseline_cost = min(decision_cost(actual, np.full(len(actual), v), miss_cost) for v in (True, False))

    return pipe, FinalResult(
        model_name=model_name,
        attempt_id=attempt_id,
        cv_score=cv_score,
        holdout=scores,
        baseline_holdout=round(baseline, 4),
        confusion=confusion,
        positive=plan.positive,
        threshold=plan.threshold,
        cost=None if cost is None else round(cost, 4),
        baseline_cost=None if baseline_cost is None else round(baseline_cost, 4),
        feature_importance=importance(pipe, X_test, y_test, metric, settings.seed),
        params=_params(pipe.named_steps["model"]),
        n_train=len(X),
        n_holdout=len(X_test),
    )


def _params(model: Any) -> dict[str, Any]:
    if isinstance(model, WithinRange):
        model = model.regressor
    if isinstance(model, FixedThresholdClassifier):
        model = model.estimator
    if isinstance(model, CalibratedClassifierCV):
        model = model.estimator
    elif isinstance(model, TransformedTargetRegressor):
        model = model.regressor
    return {k: v for k, v in model.get_params(deep=False).items() if isinstance(v, (int, float, str, bool, type(None)))}
