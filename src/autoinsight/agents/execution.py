"""Agents that execute the Strategy: cleaning, features, modeling, evaluation, finalize.

They make no choices of their own. Reviewer work items change the Strategy, and these
agents apply those changes and run the deterministic tools.
"""

from __future__ import annotations

import json
import logging
import pickle
import platform
from typing import Any

import numpy as np
import sklearn

from autoinsight import __version__
from autoinsight.agents.actions import apply_open_items, close_items
from autoinsight.schemas import Attempt, FinalResult, Strategy
from autoinsight.stages import LABELS
from autoinsight.state import AutoMLState
from autoinsight.tasks import METRICS, WEAK_SKILL, skill
from autoinsight.tools import modeling
from autoinsight.tools.features import build_preprocessor
from autoinsight.tools.inference import save_background
from autoinsight.tools.preprocessing import apply_cleaning
from autoinsight.tools.visualization import plot_features
from autoinsight.workspace import Workspace

TUNED_MODELS = 2  # how many of the best models get a hyperparameter search
HOLDOUT_DROP = 0.2  # loss of skill between cross-validation and hold-out worth a warning

logger = logging.getLogger("autoinsight.agents.execution")


def _patched(state: AutoMLState, stage: str) -> tuple[Strategy, dict[str, Any]]:
    strategy, notes = apply_open_items(state, stage)
    for note in notes:
        logger.info(note)
    return strategy, {"strategy": strategy, "strategy_history": notes, "work_items": close_items(state, stage)}


def prepare_data(ws: Workspace, state: AutoMLState, strategy: Strategy) -> list[str]:
    """Clean the raw data and split it. Deterministic for a given strategy and seed."""
    target, task_type = state["target_column"], state["task_type"]
    raw = modeling.add_split_key(ws.raw, strategy.split)
    ws.clean, log = apply_cleaning(raw, strategy.cleaning, target, task_type)
    ws.train, ws.holdout = modeling.split(ws.clean, target, task_type, strategy.split, ws.settings)
    return log


def training_data(ws: Workspace, state: AutoMLState, strategy: Strategy) -> modeling.TrainingData:
    return modeling.TrainingData.prepare(
        ws.train, state["target_column"], state["task_type"], state["metric"], strategy.split, ws.settings)


class CleaningAgent:
    def run(self, state: AutoMLState, ws: Workspace) -> dict[str, Any]:
        strategy, update = _patched(state, "cleaning")
        log = prepare_data(ws, state, strategy)
        for line in log:
            logger.info(line)
        logger.info("Clean data: %d rows × %d columns (%d train / %d hold-out)",
                    len(ws.clean), ws.clean.shape[1] - (modeling.SPLIT_KEY in ws.clean), len(ws.train), len(ws.holdout))
        if strategy.split.kind != "random":
            what = "the most recent rows" if strategy.split.kind == "time" else f"unseen values of '{strategy.split.column}'"
            logger.info("The hold-out has %s", what)
        return {**update, "decisions": log}


class FeatureAgent:
    SAMPLE = 5_000

    def run(self, state: AutoMLState, ws: Workspace) -> dict[str, Any]:
        strategy, update = _patched(state, "feature")
        target, task_type = state["target_column"], state["task_type"]
        data = modeling.subsample(ws.train, target, task_type, self.SAMPLE, ws.settings.seed)
        X, y = modeling.features_and_target(data, target, task_type)
        encoded = build_preprocessor(strategy, task_type, y.nunique(), ws.settings.seed).fit_transform(X, y)
        if not np.isfinite(encoded).all():
            raise ValueError("The encoded feature matrix contains non-finite values")
        logger.info("%d input columns -> %d model features", len(strategy.features.inputs()), encoded.shape[1])
        return {**update, "n_features": int(encoded.shape[1])}


class ModelingAgent:
    def run(self, state: AutoMLState, ws: Workspace) -> dict[str, Any]:
        strategy, update = _patched(state, "modeling")
        logger.info("Cross-validating %d candidates on %d rows", len(strategy.modeling.candidates), len(ws.train))
        data = training_data(ws, state, strategy)
        board, failures = modeling.rank_models(data, strategy)

        rival = self._rival(state, strategy)
        if rival:
            logger.info("Comparing with the %s plan", self.NAMES[rival.source])
            other, _ = modeling.rank_models(data, rival)
            if other and (not board or data.better(other[0].score, board[0].score)):
                strategy, rival, board, other = rival, strategy, other, board
            if other:
                note = (f"[modeling] Kept the {self.NAMES[strategy.source]} plan: {state['metric']} {board[0].score:.4f} "
                        f"against {other[0].score:.4f} for the {self.NAMES[rival.source]} one")
                logger.info(note)
                update["strategy_history"] = [*update["strategy_history"], note]
        return {**update, "strategy": strategy, "rival_strategy": rival, "leaderboard": board, "model_failures": failures}

    NAMES = {"rules": "rule-based", "llm": "LLM-edited"}
    # After one of these remedies the two plans are no longer comparable.
    _REMEDIES = {"enrich_features", "reduce_features", "expand_candidates", "regularize", "balance_classes"}

    def _rival(self, state: AutoMLState, strategy: Strategy) -> Strategy | None:
        """The other plan, brought up to date with what reviewers changed since it was written."""
        rival = state.get("rival_strategy")
        if rival is None or any(w.action in self._REMEDIES for w in state.get("work_items", [])):
            return None
        rival = rival.model_copy(deep=True)
        for column, reason in strategy.cleaning.drop_columns.items():
            rival.exclude(column, reason)
        rival.cleaning.drop_duplicates = strategy.cleaning.drop_duplicates
        rival.cleaning.min_class_count = strategy.cleaning.min_class_count
        return rival


class EvaluationAgent:
    def run(self, state: AutoMLState, ws: Workspace) -> dict[str, Any]:
        best = state["leaderboard"][0]
        report = modeling.diagnose(training_data(ws, state, state["strategy"]), state["strategy"], best)
        attempts = state.get("attempts", [])
        attempt = Attempt(
            id=len(attempts) + 1,
            strategy=state["strategy"].model_copy(deep=True),
            model_name=best.model_name,
            cv_score=best.score,
            skill=report.skill,
            baseline_score=report.baseline_score,
            leaderboard=state["leaderboard"],
        )
        logger.info("Attempt %d: %s %s %.4f vs baseline %.4f", attempt.id, best.model_name, report.metric,
                    report.cv_score, report.baseline_score)
        return {"evaluation": report, "attempts": [*attempts, attempt], "work_items": close_items(state, "evaluation")}


def check_holdout(final: FinalResult, metric: str, cv_skill: float) -> list[str]:
    """Compare the one hold-out score with what cross-validation promised.

    This only reports. Looping back here would tune the model on the hold-out.
    """
    if final.cost is not None:  # the threshold was set for cost, so the metric is not what to judge by
        if final.cost < final.baseline_cost:
            return []
        return [f"{LABELS['finalize']}: at the given cost of a miss, the model costs {final.cost:.3f} per row, "
                f"no better than treating every row the same ({final.baseline_cost:.3f})"]
    score = final.holdout.get(metric)
    if score is None:
        return [f"{LABELS['finalize']}: {metric} could not be computed on the hold-out"]
    achieved = skill(score, final.baseline_holdout, metric)
    if achieved < WEAK_SKILL:
        return [f"{LABELS['finalize']}: hold-out {metric} {score:.3f} does not clearly beat the baseline "
                f"({final.baseline_holdout:.3f}), so the model should not be used as it is"]
    if cv_skill - achieved > HOLDOUT_DROP:
        return [f"{LABELS['finalize']}: hold-out {metric} {score:.3f} is well below the {final.cv_score:.3f} "
                "seen in cross-validation"]
    return []


def best_attempt(state: AutoMLState) -> Attempt | None:
    """The best attempt by cross-validation, ignoring those rejected for leakage."""
    sign = 1 if METRICS[state["metric"]].higher_is_better else -1
    return max((a for a in state["attempts"] if a.valid), key=lambda a: (sign * a.cv_score, -a.id), default=None)


class TuningAgent:
    """Tunes the best attempt's leading models and its decision threshold.

    Each change is searched on one set of folds and kept only if it also wins on the
    leaderboard's folds. The hold-out is not used.
    """

    def run(self, state: AutoMLState, ws: Workspace) -> dict[str, Any]:
        attempt = best_attempt(state)
        if attempt is None:
            return {}
        if len(state["attempts"]) > 1:
            logger.info("Selected attempt %d of %d", attempt.id, len(state["attempts"]))
        prepare_data(ws, state, attempt.strategy)
        data = training_data(ws, state, attempt.strategy)

        strategy, best, rows = attempt.strategy, attempt.leaderboard[0], {m.model_name: m for m in attempt.leaderboard}
        for row in attempt.leaderboard[:TUNED_MODELS]:
            if not (result := modeling.tune(data, attempt.strategy, row, ws.settings)):
                continue
            tuned, rows[row.model_name] = result
            if data.better(rows[row.model_name].score, best.score):
                strategy, best = tuned, rows[row.model_name]
        strategy, best, curve = modeling.choose_threshold(data, strategy, best, state.get("miss_cost"))
        if state.get("miss_cost") is None:  # a threshold set for cost says nothing about the metric
            rows[best.model_name] = best

        metric = state["metric"]
        selected = attempt.model_copy(update={
            "strategy": strategy, "model_name": best.model_name, "cv_score": best.score,
            "skill": skill(best.score, attempt.baseline_score, metric), "leaderboard": data.rank(list(rows.values()))})
        return {"selected": selected, "threshold_curve": curve}


class FinalizeAgent:
    """Scores the hold-out once and exports the model."""

    def run(self, state: AutoMLState, ws: Workspace) -> dict[str, Any]:
        chosen = state.get("selected") or best_attempt(state)
        if chosen is None:
            raise RuntimeError("Every attempt was rejected for suspected leakage, so no model is exported")
        metric, target, task_type = state["metric"], state["target_column"], state["task_type"]

        prepare_data(ws, state, chosen.strategy)
        ws.model, final = modeling.finalize(
            ws.train, ws.holdout, target, task_type, metric, chosen.strategy,
            chosen.model_name, chosen.id, chosen.cv_score, ws.settings, state.get("miss_cost"))
        final.threshold_curve = state.get("threshold_curve", [])
        logger.info("Hold-out %s: %s", metric, final.holdout.get(metric, "undefined"))
        warnings = check_holdout(final, metric, chosen.skill)
        for warning in warnings:
            logger.warning(warning)

        with (ws.output_dir / "model.pkl").open("wb") as f:
            pickle.dump(ws.model, f)
        save_background(ws.output_dir, ws.train, chosen.strategy.features.inputs(), ws.settings.seed)
        (ws.output_dir / "run.json").write_text(json.dumps(self._record(state, ws, chosen, final), indent=2), encoding="utf-8")

        plots = plot_features(ws.train, [c for c, share in final.feature_importance.items() if share > 0][:6], target, task_type,
                              ws.output_dir / "plots", ws.settings.seed)
        return {"final": final, "strategy": chosen.strategy, "leaderboard": chosen.leaderboard, "plots": plots,
                "degradations": warnings}

    @staticmethod
    def _record(state: AutoMLState, ws: Workspace, chosen: Attempt, final) -> dict[str, Any]:
        """What is needed to understand or reproduce the run."""
        return {
            "autoinsight": __version__,
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "goal": state["goal"],
            "target": state["target_column"],
            "task_type": state["task_type"],
            "metric": state["metric"],
            "llm": ws.llm.name,
            "settings": {k: str(v) if k == "output_dir" else v for k, v in vars(ws.settings).items()},
            "strategy": chosen.strategy.model_dump(),
            "input_columns": chosen.strategy.features.inputs(),
            "result": final.model_dump(),
            "attempts": [a.model_dump(exclude={"strategy", "leaderboard"}) for a in state["attempts"]],
            "reviews": [r.model_dump() for r in state.get("reviews", [])],
        }
