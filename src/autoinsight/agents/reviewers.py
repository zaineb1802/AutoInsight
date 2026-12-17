"""Reviewers: one per stage, each gating progress to the next.

A reviewer returns findings. `review` turns them into a verdict:
  pass      no blocking finding, continue
  retry     open work items and send control back to the responsible stage
  degraded  the retry budget or the remedies ran out; record the problem and move on

Checks are deterministic. The strategy reviewer also asks the LLM which columns would not
be known at prediction time, because that needs domain meaning no statistic carries.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import Any

from autoinsight.agents.goal_parser import MAX_CLASSES, named_metric, words_of
from autoinsight.schemas import DataProfile, Finding, Review, SplitPlan, WorkItem
from autoinsight.stages import LABELS, ORDER, next_stage
from autoinsight.state import AutoMLState
from autoinsight.tasks import KERNEL_ROWS, WEAK_SKILL
from autoinsight.workspace import Workspace

logger = logging.getLogger("autoinsight.agents.reviewers")

# Thresholds
LEAK_ASSOCIATION = 0.98
LOOKALIKE_ASSOCIATION = 0.8
LEAK_SKILL = 0.97
LEAK_IMPORTANCE = 0.7
OVERFIT_GAP = 0.3
IGNORED_RECALL = 0.1
MAX_DUPLICATE_LOSS = 0.3
MIN_ENTITIES = 20

_FORECAST = re.compile(
    r"\b(forecast\w*|future|tomorrow|upcoming|next\s+(\w+\s+)?(hour|day|week|month|quarter|year|season)s?)\b", re.I)
_ENTITY = re.compile(r"(^|[^a-z])(id|uuid|guid)$|[a-z](Id|ID)$")


# ---------------------------------------------------------------------------
# Stage checks
# ---------------------------------------------------------------------------

def review_eda(state: AutoMLState, ws: Workspace) -> list[Finding]:
    """Is the profile complete, and do task and metric fit what it shows?"""
    profile, task, metric = state["profile"], state["task_type"], state["metric"]
    target = profile.target
    findings: list[Finding] = []

    missing = set(ws.raw.columns) - {target.name} - set(profile.names())
    unseen = task == "classification" and profile.n_rows_profiled < profile.n_rows and target.minority_ratio < 0.01
    if missing or unseen:
        findings.append(Finding(
            code="shallow_profile", severity="error", route_to="eda", action="full_profile",
            message="The profile misses " + (f"columns {sorted(missing)}" if missing else "rare classes because it was sampled")))

    wrong_task = None
    if task == "classification" and target.is_numeric and (target.is_float or target.n_unique > MAX_CLASSES):
        wrong_task = "regression"
    elif task == "regression" and (not target.is_numeric or target.n_unique == 2):
        wrong_task = "classification"
    if wrong_task:
        findings.append(Finding(
            code="task_mismatch", severity="error", route_to="goal_parser", action="set_task",
            params={"task_type": wrong_task},
            message=f"`{target.name}` has {target.n_unique} distinct {'numeric' if target.is_numeric else 'text'} values, "
                    f"which fits {wrong_task}, not {task}"))
    elif task == "classification" and metric in ("accuracy", "f1", "precision", "recall") and target.class_counts:
        total = sum(target.class_counts.values())
        majority = max(target.class_counts.values()) / total
        if majority >= 0.8:
            requested = named_metric(state["goal"]) == metric
            findings.append(Finding(
                code="misleading_metric", severity="warning" if requested else "error",
                route_to="goal_parser", action="set_metric", params={"metric": "f1_macro"},
                message=f"{majority:.0%} of rows share one class, so {metric} would reward ignoring the others"
                        + (" (kept because the goal asks for it)" if requested else "")))

    if state["split"].kind == "random" and state.get("requested_split") is None:
        if better := _better_split(state["goal"], profile):
            plan, reason = better
            findings.append(Finding(
                code="optimistic_split", severity="error", route_to="goal_parser", action="set_split",
                params=plan.model_dump(), message=f"{reason}. Use the random split option if this is wrong"))

    if target.missing_pct > 5:
        findings.append(Finding(code="target_missing", severity="warning",
                                message=f"{target.missing_pct:g}% of rows have no target value and will be dropped"))
    if profile.n_rows < 200:
        findings.append(Finding(code="small_data", severity="warning",
                                message=f"Only {profile.n_rows} rows: scores will be noisy"))
    return findings


def _better_split(goal: str, profile: DataProfile) -> tuple[SplitPlan, str] | None:
    """A random split flatters the model when it will face later dates or new entities."""
    dates = [c for c in profile.columns if c.type == "datetime" and not c.constant]
    if dates and _FORECAST.search(goal):
        column = max(dates, key=lambda c: c.n_unique).name
        return SplitPlan(kind="time", column=column), (
            f"The goal is about the future, so the model must be tested on the latest rows by `{column}`, not on random ones")
    entities = [c for c in profile.columns
                if _ENTITY.search(c.name) and not c.id_like and c.n_unique >= MIN_ENTITIES and c.unique_ratio <= 0.5]
    if entities:
        entity = max(entities, key=lambda c: c.n_unique)
        return SplitPlan(kind="group", column=entity.name), (
            f"`{entity.name}` repeats about {1 / entity.unique_ratio:.0f} times per value, so random splits would "
            "test the model on entities it has already seen")
    return None


CRITIC_PROMPT = """You audit features for target leakage.
Given a goal, the target and the input columns, list only columns that are recorded after
the outcome happens or are derived from it, so they would not be known when predicting.
Being a strong predictor is not leakage, and neither is a value that merely changes over time.
Set "certain" to true only if the column cannot exist before the outcome, judging by its name.
Use false if it depends on how the data was collected.
Return only JSON: {"leaky_columns": {"column": {"reason": "at most 12 words", "certain": true|false}}}"""


def review_strategy(state: AutoMLState, ws: Workspace) -> list[Finding]:
    """Does the plan cover every column, avoid leakage and suit the data size?"""
    profile, strategy, keep = state["profile"], state["strategy"], state["keep_columns"]
    target = state["target_column"]
    inputs = strategy.features.inputs()
    findings: list[Finding] = []

    if not inputs:
        return [Finding(code="no_features", severity="critical", message="No usable input column is left")]
    problems = []
    if target in inputs:
        problems.append("the target is used as an input")
    if lost := [c for c in profile.names() if c not in inputs and c not in strategy.cleaning.drop_columns]:
        problems.append(f"no treatment for {lost}")
    if clash := [c for c in inputs if c in strategy.cleaning.drop_columns]:
        problems.append(f"{clash} are both used and dropped")
    if len(strategy.modeling.candidates) < 2:
        problems.append("fewer than two candidate models")
    if problems:
        findings.append(Finding(code="incomplete_plan", severity="error", route_to="strategy",
                                action="reset_strategy", message=f"Plan is inconsistent: {'; '.join(problems)}"))

    suspects = {
        c.name: f"suspected leakage (association {c.target_association:.2f} with the target)"
        for c in profile.columns
        if c.name in inputs and c.name not in keep and (c.target_association or 0) >= LEAK_ASSOCIATION
    }
    suspects |= {
        c.name: f"suspected leakage: {c.filled_after_outcome}"
        for c in profile.columns if c.name in inputs and c.name not in keep and c.filled_after_outcome
    }
    doubts: dict[str, str] = {}
    if state["executions"].get("strategy", 1) == 1:
        certain, doubts = _semantic_leaks(state, ws, inputs, keep)
        doubts = _lookalikes(profile, inputs, keep) | doubts
        suspects |= certain
        doubts = {c: r for c, r in doubts.items() if c not in suspects}
    if len(suspects) < len(inputs):
        findings.extend(_leakage(suspects, doubts, ws))
    else:
        findings.append(Finding(code="leakage_everywhere", severity="error",
                                message="Every input column looks like a copy of the target; scores cannot be trusted"))

    stem = re.sub(r"[^a-z0-9]", "", target.lower())
    if len(stem) >= 4 and (named := [c for c in inputs if stem in re.sub(r"[^a-z0-9]", "", c.lower()) and c not in suspects]):
        findings.append(Finding(code="target_in_name", severity="warning",
                                message=f"Column names mention the target, check they are known in advance: {named}"))
    if any(m in ("SVC", "SVR") for m in strategy.modeling.candidates) and profile.n_rows > KERNEL_ROWS * 2:
        findings.append(Finding(code="slow_models", severity="warning", message="Kernel SVM on a large dataset will be slow"))
    return findings


def _lookalikes(profile: DataProfile, inputs: list[str], keep: list[str]) -> dict[str, str]:
    """Columns that may be another reading of the target: a shared name word and a strong association."""
    def long_words(name: str) -> set[str]:
        return {w for w in words_of(name) if len(w) >= 4}

    return {
        c.name: f"suspected leakage: named like the target and closely tied to it ({c.target_association:.2f})"
        for c in profile.columns
        if c.name in inputs and c.name not in keep and (c.target_association or 0) >= LOOKALIKE_ASSOCIATION
        and long_words(c.name) & long_words(profile.target.name)
    }


def _semantic_leaks(
    state: AutoMLState, ws: Workspace, inputs: list[str], keep: list[str]
) -> tuple[dict[str, str], dict[str, str]]:
    """Columns the LLM is certain about, and columns it only doubts."""
    answer = ws.llm.ask_json("leakage_critic", CRITIC_PROMPT, {
        "goal": state["goal"], "target": state["target_column"], "input_columns": inputs[:200]})
    named = (answer or {}).get("leaky_columns")
    if not isinstance(named, dict):
        return {}, {}
    certain: dict[str, str] = {}
    doubts: dict[str, str] = {}
    for column, verdict in named.items():
        if column in inputs and column not in keep:
            verdict = verdict if isinstance(verdict, dict) else {"reason": verdict}
            group = certain if verdict.get("certain") is True else doubts
            group[column] = f"suspected leakage: {str(verdict.get('reason'))[:120].rstrip('. ')}"
    # An answer that condemns most of the table is more likely wrong than right.
    return (certain, doubts) if len(certain) <= len(inputs) / 2 else ({}, certain | doubts)


def _leakage(suspects: dict[str, str], doubts: dict[str, str], ws: Workspace) -> list[Finding]:
    """Findings for suspicious columns, after asking the user when someone is there to answer.

    Without an answer, suspects are dropped and doubts are only reported.
    """
    listed = suspects | doubts
    if not listed:
        return []
    answer = ws.ask(listed, list(suspects)) if ws.ask else None
    findings: list[Finding] = []
    if answer is not None:
        if kept := [c for c in listed if c in answer]:
            findings.append(Finding(code="kept_by_user", severity="info", params={"columns": kept},
                                    message=f"Kept on the user's word: {', '.join(f'`{c}`' for c in kept)}"))
        suspects = {c: r for c, r in listed.items() if c not in answer}
    elif doubts:
        findings.append(Finding(code="possible_leakage", severity="warning",
                                message="Check that these are known when predicting: "
                                        + "; ".join(f"`{c}` ({r.removeprefix('suspected leakage: ')})" for c, r in doubts.items())))
    if suspects:
        findings.append(_exclude(suspects))
    return findings


def _exclude(suspects: dict[str, str]) -> Finding:
    detail = "; ".join(f"`{c}`: {r}" for c, r in suspects.items())
    return Finding(
        code="leakage", severity="error", route_to="strategy", action="exclude_columns",
        params={"columns": list(suspects), "reason": next(iter(suspects.values())) if len(suspects) == 1 else "suspected leakage"},
        message=f"{detail}. Use the keep-columns option if this is wrong")


def review_cleaning(state: AutoMLState, ws: Workspace) -> list[Finding]:
    """Did cleaning keep enough data, and can the result be split and cross-validated?"""
    target, raw, clean = state["target_column"], ws.raw, ws.clean
    findings: list[Finding] = []

    duplicates = state["profile"].duplicate_rows
    if state["strategy"].cleaning.drop_duplicates and duplicates / len(raw) > MAX_DUPLICATE_LOSS:
        return [Finding(
            code="duplicate_loss", severity="error", route_to="cleaning", action="keep_duplicates",
            message=f"Removing duplicates would discard {duplicates / len(raw):.0%} of the rows, "
                    "so they are probably genuine repeated observations")]
    if len(clean) < ws.settings.min_rows:
        return [Finding(code="too_few_rows", severity="critical", message=f"Only {len(clean)} rows are left after cleaning")]
    if state["task_type"] == "classification":
        counts = clean[target].value_counts()
        # Enough for one row per fold after the hold-out split.
        needed = int(ws.settings.cv_folds / (1 - ws.settings.test_size)) + 1
        rare = counts[counts < needed]
        if len(rare) and len(counts) - len(rare) >= 2:
            findings.append(Finding(
                code="rare_classes", severity="error", route_to="cleaning", action="drop_rare_classes",
                params={"min_count": needed},
                message=f"Classes {[str(c) for c in rare.index[:5]]} have fewer than {needed} rows and cannot be cross-validated"))
        elif len(counts) < 2:
            return [Finding(code="single_class", severity="critical", message="Only one class is left after cleaning")]
        elif len(rare):
            findings.append(Finding(code="rare_classes", severity="warning",
                                    message=f"The smallest class has {counts.min()} rows; its scores are unreliable"))
    return findings


def review_feature(state: AutoMLState, ws: Workspace) -> list[Finding]:
    """Is the encoded matrix usable and a sensible width for the number of rows?"""
    width, rows = state["n_features"], len(ws.train)
    if width == 0:
        return [Finding(code="no_features", severity="critical", message="Encoding produced no features")]
    if width > 50 and width > rows / 2:
        return [Finding(code="too_wide", severity="error", route_to="feature", action="reduce_features",
                        message=f"{width} features for {rows} training rows invites overfitting")]
    if width > rows / 5:
        return [Finding(code="wide", severity="info", message=f"{width} features for {rows} training rows")]
    return []


def review_modeling(state: AutoMLState, ws: Workspace) -> list[Finding]:
    """Did the leaderboard produce a real comparison?"""
    board, failures = state["leaderboard"], state.get("model_failures", {})
    findings = [
        Finding(code="model_failed", severity="warning", message=f"{name} failed: {error}")
        for name, error in failures.items()
    ]
    if len(board) < 2:
        findings.append(Finding(
            code="no_comparison", severity="critical" if not board else "error", route_to="modeling",
            action="expand_candidates", message=f"{len(board)} candidate model(s) trained successfully"))
    return findings


def review_evaluation(state: AutoMLState, ws: Workspace) -> list[Finding]:
    """Is the score believable, better than guessing, stable, and fair to every class?"""
    report, plan = state["evaluation"], state["strategy"].modeling
    findings: list[Finding] = []

    top = next(iter(report.importance.items()), None)
    suspicious = report.skill >= LEAK_SKILL and top is not None and top[1] >= LEAK_IMPORTANCE
    if suspicious and top[0] not in state["keep_columns"] and len(report.importance) > 1:
        findings = _leakage({top[0]: f"near-perfect score ({report.metric} {report.cv_score:.3f}) that rests on this "
                                     f"column alone ({top[1]:.0%} of importance)"}, {}, ws)
        if any(f.blocking for f in findings):
            return findings

    if report.skill < WEAK_SKILL:
        ladder = [("feature", "enrich_features"), ("modeling", "expand_candidates")]
        if any(w.action == "reduce_features" for w in state.get("work_items", [])):
            ladder = ladder[1:]  # the matrix was already too wide
        findings.append(_escalate(state, "weak_signal", ladder,
                                  f"{report.metric} {report.cv_score:.3f} does not clearly beat the baseline ({report.baseline_score:.3f})"))
    elif report.train_skill - report.skill > OVERFIT_GAP:
        finding = _escalate(state, "overfitting", [("modeling", "regularize")],
                            f"Train {report.metric} {report.train_score:.3f} against {report.cv_score:.3f} in cross-validation")
        if finding.route_to is None:  # regularization was tried; the better attempt is kept either way
            finding.severity = "warning"
        findings.append(finding)

    ignored = {k: v for k, v in report.per_class_recall.items() if v < IGNORED_RECALL}
    if ignored and len(report.per_class_recall) <= MAX_CLASSES:
        ladder = [] if plan.balance_classes else [("modeling", "balance_classes")]
        findings.append(_escalate(state, "ignored_classes", ladder,
                                  f"The model almost never predicts {', '.join(f'{k} (recall {v:.0%})' for k, v in ignored.items())}"))
    if report.cv_std > 0.1 and report.metric not in ("rmse", "mae", "mape"):
        findings.append(Finding(code="unstable", severity="warning",
                                message=f"Scores vary by ±{report.cv_std:.2f} between folds"))
    return findings


def _escalate(state: AutoMLState, code: str, ladder: list[tuple[str, str]], message: str) -> Finding:
    """Next untried remedy for a recurring problem; no route once all have been tried."""
    tried = {w.action for w in state.get("work_items", []) if w.code == code}
    for stage, action in ladder:
        if action in tried:
            continue
        return Finding(code=code, severity="error", route_to=stage, action=action, message=message)
    return Finding(code=code, severity="error", message=message)


CHECKS: dict[str, Callable[[AutoMLState, Workspace], list[Finding]]] = {
    "eda": review_eda,
    "strategy": review_strategy,
    "cleaning": review_cleaning,
    "feature": review_feature,
    "modeling": review_modeling,
    "evaluation": review_evaluation,
}

# A stage that raised an exception is retried with something changed, not just repeated.
CRASH_REMEDY: dict[str, tuple[str, str]] = {
    "eda": ("eda", "full_profile"),
    "strategy": ("strategy", "reset_strategy"),
    "cleaning": ("strategy", "reset_strategy"),
    "feature": ("feature", "reduce_features"),
    "modeling": ("modeling", "expand_candidates"),
    "evaluation": ("modeling", "regularize"),
}


# ---------------------------------------------------------------------------
# Verdict and routing
# ---------------------------------------------------------------------------

def review(stage: str, state: AutoMLState, ws: Workspace) -> dict[str, Any]:
    """Run a stage's checks and decide where control goes next."""
    if error := state.get("stage_errors", {}).get(stage):
        route, action = CRASH_REMEDY[stage]
        findings = [Finding(code="stage_crashed", severity="critical", route_to=route, action=action,
                            message=f"{LABELS[stage]} failed: {error}")]
    else:
        findings = CHECKS[stage](state, ws) if ws.settings.review else []

    retries = dict(state.get("retries", {}))
    limit = ws.settings.max_retries
    items = _settle(state.get("work_items", []), stage, {f.code for f in findings if f.blocking})

    blocking = [f for f in findings if f.blocking]
    fixable = [f for f in blocking if f.route_to and retries.get(f.route_to, 0) < limit]
    update: dict[str, Any] = {}

    if fixable:
        verdict = "retry"
        # Going back to the earliest stage re-runs the later ones, which then pick up their own items.
        destination = min((f.route_to for f in fixable), key=ORDER.index)
        for f in fixable:
            items.append(WorkItem(id=len(items) + 1, code=f.code, raised_by=stage, stage=f.route_to,
                                  action=f.action, params=f.params, message=f.message))
        for route in {f.route_to for f in fixable}:
            retries[route] = retries.get(route, 0) + 1
    elif blocking:
        verdict = "degraded"
        destination = "report" if any(f.severity == "critical" for f in blocking) else next_stage(stage)
        update["degradations"] = [f"{LABELS[stage]}: {f.message}" for f in blocking]
        codes = {f.code for f in blocking}
        items = [w.model_copy(update={"status": "abandoned"}) if w.raised_by == stage and w.code in codes else w for w in items]
    else:
        verdict, destination = "pass", next_stage(stage)

    if stage == "evaluation" and any(f.code == "leakage" for f in findings):
        attempts = list(state["attempts"])
        attempts[-1] = attempts[-1].model_copy(update={"valid": False, "note": "rejected: suspected leakage"})
        update["attempts"] = attempts

    if kept := [c for f in findings if f.code == "kept_by_user" for c in f.params["columns"]]:
        update["keep_columns"] = [*state["keep_columns"], *kept]

    result = Review(stage=stage, attempt=state["executions"][stage], verdict=verdict, findings=findings, next_stage=destination)
    _announce(result, retries, limit, ws)
    return {**update, "reviews": [result], "work_items": items, "retries": retries, "next_stage": destination}


def _settle(items: list[WorkItem], stage: str, still_present: set[str]) -> list[WorkItem]:
    """Close this reviewer's applied work items: the problem is either gone or not."""
    return [
        w.model_copy(update={"status": "unresolved" if w.code in still_present else "resolved"})
        if w.raised_by == stage and w.status == "applied" else w
        for w in items
    ]


def _announce(result: Review, retries: dict[str, int], limit: int, ws: Workspace) -> None:
    label = LABELS[result.stage]
    logger.info("[REVIEW] %s: %s", label, result.verdict.upper())
    for f in result.findings:
        logger.log(logging.WARNING if f.severity != "info" else logging.INFO, "  %s (%s): %s", f.code, f.severity, f.message)
    ws.emit("review", **result.model_dump())
    if result.verdict == "retry":
        reasons = [f.message for f in result.findings if f.blocking]
        logger.warning("[RETRY] %s -> back to %s (%d of %d)", label, LABELS[result.next_stage], retries[result.next_stage], limit)
        ws.emit("loop", source=result.stage, target=result.next_stage, reason="; ".join(reasons),
                retry=retries[result.next_stage], max_retries=limit)
    elif result.verdict == "degraded":
        logger.error("[DEGRADED] %s: continuing with a known problem", label)

