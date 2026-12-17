"""Goal parser: plain English -> target column, task type and metric."""

from __future__ import annotations

import difflib
import logging
import re
from typing import Any

import pandas as pd

from autoinsight.agents.actions import close_items, open_items
from autoinsight.errors import InputValidationError
from autoinsight.schemas import SplitPlan, TargetProfile
from autoinsight.state import AutoMLState
from autoinsight.tasks import TASKS
from autoinsight.tools.profiling import profile_target
from autoinsight.workspace import Workspace

logger = logging.getLogger("autoinsight.agents.goal_parser")

SYSTEM_PROMPT = """You map a user's machine learning goal to a dataset.
The message lists the columns (name, dtype, number of distinct values) and the goal.
Return only JSON: {"target_column": "...", "task_type": "classification"|"regression", "metric": "..."}
target_column must be copied exactly from the list; use null if no column fits the goal.
Classification metrics: accuracy, balanced_accuracy, f1, f1_macro, roc_auc, precision, recall.
Regression metrics: r2, rmse, mae, mape.
Use the metric the user names. Otherwise use accuracy or r2."""

MAX_CLASSES = 20  # numeric targets with more distinct values are treated as continuous
_VERBS = re.compile(r"\b(predict|forecast|estimate|classify|detect|identify|model|determine)\w*", re.I)
_INPUTS_CLAUSE = re.compile(r"\b(based on|from|using|given|with|by)\b", re.I)
_METRIC_WORDS = {
    "balanced accuracy": "balanced_accuracy", "accuracy": "accuracy", "auc": "roc_auc", "macro f1": "f1_macro",
    "f1": "f1", "precision": "precision", "recall": "recall", "rmse": "rmse", "mae": "mae", "mape": "mape",
    "r2": "r2", "r²": "r2",
}


class GoalParserAgent:
    def run(self, state: AutoMLState, ws: Workspace) -> dict[str, Any]:
        if items := open_items(state, "goal_parser"):
            return self._revise(state, items)

        df, goal = ws.raw, state["goal"]
        answer = ws.llm.ask_json("goal_parser", SYSTEM_PROMPT, {
            "goal": goal,
            "columns": [f"{c} ({df[c].dtype}, {df[c].nunique()} distinct)" for c in df.columns[:200]],
        }) or {}

        notes: list[str] = []
        if requested := state.get("requested_target"):
            target = _resolve(requested, df)
            if not target:
                raise InputValidationError(_unknown_target(requested, df))
        else:
            target = _resolve(str(answer.get("target_column")), df) or guess_target(goal, df)
            if not target:
                target = df.columns[-1]
                notes.append(
                    f"No column clearly matches the goal, so the last column '{target}' was used as the target. "
                    "Set the target column explicitly if this is wrong.")
                logger.warning(notes[0])

        info = profile_target(df[target])
        self._validate(info, ws)
        task_type = answer.get("task_type")
        if task_type not in TASKS:
            task_type = infer_task(info)
        wanted = named_metric(goal)
        if info.is_numeric and wanted in TASKS["regression"].metrics:
            task_type = "regression"  # asking for r2 or an error in units says the target is a quantity
        metric = wanted or answer.get("metric")
        if metric not in TASKS[task_type].metrics:
            metric = TASKS[task_type].default_metric

        logger.info("Target: %s | task: %s | metric: %s", target, task_type, metric)
        return {"target_column": target, "task_type": task_type, "metric": metric,
                "split": state.get("requested_split") or SplitPlan(), "degradations": notes}

    def _revise(self, state: AutoMLState, items: list) -> dict[str, Any]:
        """The EDA reviewer knows the target's distribution, so its correction is applied as given."""
        update: dict[str, Any] = {"work_items": close_items(state, "goal_parser"), "strategy_history": []}
        for item in items:
            if item.action == "set_task":
                update["task_type"] = item.params["task_type"]
                update.setdefault("metric", TASKS[item.params["task_type"]].default_metric)
            elif item.action == "set_metric":
                update["metric"] = item.params["metric"]
            elif item.action == "set_split":
                update["split"] = SplitPlan(**item.params)
            update["strategy_history"].append(f"[goal_parser] {item.action}: {item.params}")
        logger.info("Revised goal: %s", {k: update[k] for k in ("task_type", "metric", "split") if k in update})
        return update

    def _validate(self, info: TargetProfile, ws: Workspace) -> None:
        limit = ws.settings.max_target_missing * 100
        if info.missing_pct > limit:
            raise InputValidationError(
                f"Target column '{info.name}' is {info.missing_pct:.0f}% missing (limit {limit:.0f}%).")
        if info.n_unique < 2:
            raise InputValidationError(f"Target column '{info.name}' has a single value, so there is nothing to predict.")
        labelled = len(ws.raw) * (1 - info.missing_pct / 100)
        if labelled < ws.settings.min_rows:
            raise InputValidationError(
                f"Only {labelled:.0f} rows have a value in '{info.name}'; at least {ws.settings.min_rows} are needed.")
        if not info.is_numeric and info.n_unique > 0.5 * labelled:
            raise InputValidationError(
                f"Target column '{info.name}' holds text with {info.n_unique} distinct values in {labelled:.0f} rows. "
                "It looks like an identifier or free text and cannot be predicted.")


def infer_task(info: TargetProfile) -> str:
    return "regression" if info.is_numeric and (info.is_float or info.n_unique > MAX_CLASSES) else "classification"


def named_metric(goal: str) -> str | None:
    """A metric the user asked for by name. Longer names win ("balanced accuracy")."""
    text = goal.lower()
    for words in sorted(_METRIC_WORDS, key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(words)}(?!\w)", text):
            return _METRIC_WORDS[words]
    return None


def _resolve(name: str, df: pd.DataFrame) -> str | None:
    if name in df.columns:
        return name
    return next((c for c in df.columns if c.lower() == name.strip().lower()), None)


def _unknown_target(name: str, df: pd.DataFrame) -> str:
    close = difflib.get_close_matches(name, df.columns, n=3, cutoff=0.5)
    hint = f"Did you mean {', '.join(close)}?" if close else f"Columns: {', '.join(df.columns[:30])}."
    return f"Target column '{name}' is not in the dataset. {hint}"


def words_of(text: str) -> list[str]:
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return [w for w in re.split(r"[^a-z0-9]+", text.lower()) if w]


def _same_word(a: str, b: str) -> bool:
    """Equal, or sharing a stem ("survival" / "survived", "prices" / "price")."""
    if a == b:
        return True
    shared = min(len(a), len(b), 6)
    return shared >= 4 and a[:shared] == b[:shared]


def guess_target(goal: str, df: pd.DataFrame) -> str | None:
    """Best column match for what the goal says to predict, then conventional names.

    Columns matched by their full name win, then exact words over shared stems ("count" over "hour"
    in "hourly count"), then the one mentioned first after the verb.
    """
    verb = _VERBS.search(goal)
    wanted = goal[verb.end():] if verb else goal
    words = words_of(_INPUTS_CLAUSE.split(wanted, maxsplit=1)[0])
    ranked: list[tuple[bool, bool, int, int, str]] = []
    for col in df.columns:
        parts = words_of(col)
        hits = [next((i for i, w in enumerate(words) if _same_word(w, p)), None) for p in parts]
        found = [h for h in hits if h is not None]
        if found and "id" not in parts and len(found) / len(parts) >= 0.5:
            ranked.append((len(found) < len(parts), not set(parts) & set(words), min(found), -len(found), col))
    if ranked:
        return min(ranked)[-1]
    return next((c for c in df.columns if c.lower() in ("target", "label", "class", "y", "outcome")), None)
