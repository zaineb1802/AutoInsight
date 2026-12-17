"""Strategy agent: writes the plan that cleaning, features and modeling execute.

A rule-based plan covers every column first. The LLM then proposes edits from a fixed
vocabulary, and anything outside that vocabulary is ignored.
"""

from __future__ import annotations

import logging
from typing import Any

from autoinsight.agents.actions import apply_open_items, balance, close_items, open_items
from autoinsight.schemas import DataProfile, SplitPlan, Strategy
from autoinsight.state import AutoMLState
from autoinsight.tasks import LARGE_ROWS, TASKS
from autoinsight.workspace import Workspace

logger = logging.getLogger("autoinsight.agents.strategy")

SYSTEM_PROMPT = """You are an ML engineer improving a data preparation plan for tabular data.
The message has the goal, a data profile and the current plan. Propose only edits that
should raise out-of-sample performance or prevent a methodological error.
Return only JSON. Every key is optional; omit a key to keep the current choice:
{"encodings": {"column": "onehot"|"ordinal"|"target"},
 "log_transform": ["numeric column with min >= 0"],
 "clip_outliers": ["numeric column"],
 "interactions": ["2 to 4 numeric columns to multiply pairwise"],
 "impute_numeric": "median"|"mean",
 "candidates": ["model names from available_models"],
 "log_target": true|false,
 "rationale": "one or two sentences"}
Use exact column names. A listed key replaces the current choice for all columns. Your plan
is cross-validated against the current one, and the better of the two is used."""

MOSTLY_MISSING_PCT = 95
HIGH_CARDINALITY = 20


class StrategyAgent:
    def run(self, state: AutoMLState, ws: Workspace) -> dict[str, Any]:
        items = open_items(state, "strategy")
        if "strategy" in state and items and all(i.action == "exclude_columns" for i in items):
            strategy, notes = apply_open_items(state, "strategy")
            rival = state.get("rival_strategy")
        else:
            strategy, rival, notes = self._plan(state, ws)
        logger.info("Plan: %d input columns, %d dropped, candidates: %s", len(strategy.features.inputs()),
                    len(strategy.cleaning.drop_columns), ", ".join(strategy.modeling.candidates))
        return {"strategy": strategy, "rival_strategy": rival, "strategy_history": notes, "work_items": close_items(state, "strategy")}

    def _plan(self, state: AutoMLState, ws: Workspace) -> tuple[Strategy, Strategy | None, list[str]]:
        profile, task_type = state["profile"], state["task_type"]
        strategy = baseline_strategy(profile, task_type, state["keep_columns"], state["split"])
        rules = strategy.model_copy(deep=True)
        notes = ["[strategy] Rule-based plan from the data profile"]

        answer = ws.llm.ask_json("strategy", SYSTEM_PROMPT, {
            "goal": state["goal"],
            "task": task_type,
            "metric": state["metric"],
            "profile": profile.for_llm(),
            "current_plan": strategy.model_dump(exclude_defaults=True),
            "available_models": list(TASKS[task_type].models),
        })
        if answer and (edits := apply_edits(strategy, answer, profile, task_type)):
            strategy.source = "llm"
            notes.append(f"[strategy] LLM edits: {'; '.join(edits)}")

        # A fresh plan must not bring back columns that a reviewer already excluded.
        for item in state.get("work_items", []):
            if item.action == "exclude_columns":
                for col in item.params["columns"]:
                    strategy.exclude(col, item.params.get("reason", item.code))
        return strategy, rules if strategy.source == "llm" else None, notes


def baseline_strategy(
    profile: DataProfile, task_type: str, keep: list[str], split: SplitPlan | None = None
) -> Strategy:
    """Deterministic plan: every column is either dropped with a reason or assigned a treatment."""
    strategy = Strategy(rationale="Rule-based plan derived from column types, missingness, skew and cardinality.",
                        split=split or SplitPlan())
    cleaning, features, modeling = strategy.cleaning, strategy.features, strategy.modeling

    for c in profile.columns:
        reason = _drop_reason(c, profile.n_rows) if c.name not in keep else None
        if strategy.split.kind == "group" and c.name == strategy.split.column and c.name not in keep:
            reason = "names the entity, and new data will have new ones"
        if reason:
            cleaning.drop_columns[c.name] = reason
            continue
        if c.type == "numeric":
            features.numeric.append(c.name)
            if c.numeric_as_text:
                cleaning.to_numeric.append(c.name)
            if (c.skew or 0) > 1 and c.stats.get("min", -1) >= 0:
                features.log_transform.append(c.name)
            elif c.outlier_pct > 0:
                cleaning.clip_outliers.append(c.name)
        elif c.type == "categorical":
            features.categorical[c.name] = "target" if c.n_unique > HIGH_CARDINALITY else "onehot"
        elif c.name_title:
            features.name_title.append(c.name)
        else:
            getattr(features, c.type).append(c.name)

    modeling.candidates = TASKS[task_type].default_candidates(profile.n_rows)
    if task_type == "classification" and max(_class_shares(profile), default=0) >= 0.8:
        balance(strategy)
    target = profile.target
    modeling.log_target = task_type == "regression" and (target.skew or 0) > 1 and (target.min or 0) >= 0
    return strategy


def _drop_reason(c, n_rows: int) -> str | None:
    if c.missing_pct == 100:
        return "empty"
    if c.constant:
        return "constant"
    if c.id_like:
        return "identifier"
    if c.missing_pct > MOSTLY_MISSING_PCT:
        return f"{c.missing_pct:g}% missing"
    if c.type == "categorical" and c.unique_ratio > 0.5 and n_rows >= 50:
        return "nearly every value is unique"
    return None


def _class_shares(profile: DataProfile) -> list[float]:
    total = sum(profile.target.class_counts.values())
    return [v / total for v in profile.target.class_counts.values()] if total else []


def apply_edits(
    strategy: Strategy, answer: dict[str, Any], profile: DataProfile, task_type: str
) -> list[str]:
    """Apply the LLM's edits that are valid; returns a description of each one applied."""
    features, cleaning, modeling = strategy.features, strategy.cleaning, strategy.modeling
    edits: list[str] = []

    encodings = answer.get("encodings")
    if isinstance(encodings, dict):
        for col, encoding in encodings.items():
            if features.categorical.get(col) not in (None, encoding) and encoding in ("onehot", "ordinal", "target"):
                features.categorical[col] = encoding
                edits.append(f"{encoding}-encode {col}")

    def numeric(key: str) -> list[str] | None:
        value = answer.get(key)
        if not isinstance(value, list):
            return None
        return [c for c in dict.fromkeys(value) if c in features.numeric]

    if (cols := numeric("log_transform")) is not None:
        features.log_transform = [c for c in cols if (profile.column(c).stats.get("min", -1)) >= 0]
        edits.append(f"log-transform {features.log_transform}")
    if (cols := numeric("clip_outliers")) is not None:
        cleaning.clip_outliers = cols
        edits.append(f"clip outliers in {cols}")
    if (cols := numeric("interactions")) and len(cols) >= 2 and profile.n_rows <= LARGE_ROWS * 10:
        features.interactions = cols[:4]
        edits.append(f"interactions of {cols[:4]}")
    if answer.get("impute_numeric") in ("median", "mean"):
        cleaning.impute_numeric = answer["impute_numeric"]

    if isinstance(answer.get("candidates"), list):
        # Kernel and neighbour models stay out on large data whatever the LLM says.
        allowed = set(TASKS[task_type].default_candidates(profile.n_rows))
        allowed |= {m for m in TASKS[task_type].models if m.startswith(("Extra", "Hist", "LGBM", "Ridge"))}
        chosen = [m for m in dict.fromkeys(answer["candidates"]) if m in allowed]
        if len(chosen) >= 2:
            modeling.candidates = chosen
            edits.append(f"candidates {chosen}")
            if modeling.balance_classes:
                balance(strategy)
    if isinstance(answer.get("log_target"), bool) and task_type == "regression":
        modeling.log_target = answer["log_target"] and (profile.target.min or 0) >= 0
    if isinstance(answer.get("rationale"), str) and answer["rationale"].strip():
        strategy.rationale = answer["rationale"].strip()[:600]
    return edits
