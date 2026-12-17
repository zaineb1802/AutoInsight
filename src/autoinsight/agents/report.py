"""Report agent: renders the run as Markdown. The LLM writes only the summary and advice."""

from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Any

from autoinsight.stages import LABELS
from autoinsight.state import AutoMLState
from autoinsight.workspace import Workspace

logger = logging.getLogger("autoinsight.agents.report")

SYSTEM_PROMPT = """You write the summary of an automated machine learning run for its owner.
Use only facts in the message, and claim nothing that was not measured (calibration, for
example). Lead with whether the model is usable and how good it is on the hold-out against the
baseline, by the chosen metric only. Mention every unresolved problem and every warning; a
warning is a suspicion, not a fact. `already_done` lists what the run
tried, and `already_advised` what the report recommends anyway; repeat neither.
Return only JSON: {"executive_summary": "2 short paragraphs", "recommendations": ["0 to 2 further next steps,
specific to this goal and these columns"]}"""

MAX_ADVICE = 6


class ReportAgent:
    def run(self, state: AutoMLState, ws: Workspace) -> dict[str, Any]:
        answer = ws.llm.ask_json("report", SYSTEM_PROMPT, _facts(state)) or {}
        summary = answer.get("executive_summary")
        advice = answer.get("recommendations")
        if not isinstance(summary, str) or not summary.strip():
            summary = _summary(state)
        extra = [str(a) for a in advice[:2]] if isinstance(advice, list) else []
        advice = [*_recommendations(state), *extra][:MAX_ADVICE]

        ws.report_path.parent.mkdir(parents=True, exist_ok=True)
        ws.report_path.write_text(render(state, ws, summary, advice), encoding="utf-8")
        logger.info("Report written to %s", ws.report_path)
        return {"report_path": str(ws.report_path)}


def _facts(state: AutoMLState) -> dict[str, Any]:
    final, strategy = state.get("final"), state.get("strategy")
    return {
        "goal": state["goal"],
        "target": state["target_column"],
        "task": state["task_type"],
        "metric": state["metric"],
        "result": final.model_dump(exclude={"params", "confusion", "threshold_curve"}, exclude_none=True) if final else "no model was produced",
        "rows_held_out": _split(state),
        "leaderboard": [m.model_dump(include={"model_name", "score", "train_score", "untuned_score"}) for m in state.get("leaderboard", [])],
        "eda": state.get("insights", {}),
        "plan": strategy.model_dump(exclude_defaults=True) if strategy else {},
        "corrections": [f"{w.message} -> {w.action} ({w.status})" for w in state.get("work_items", [])],
        "unresolved_problems": _degradations(state),
        "warnings": _warnings(state),
        "already_done": _done(state),
        "already_advised": _recommendations(state),
    }


def _split(state: AutoMLState) -> str:
    plan = state["split"]
    if plan.kind == "time":
        return f"the most recent rows by `{plan.column}`"
    if plan.kind == "group":
        return f"rows whose `{plan.column}` is not in the training data"
    return "a random sample"


def _warnings(state: AutoMLState) -> list[str]:
    return list(dict.fromkeys(f"{LABELS[r.stage]}: {f.message}" for r in state.get("reviews", [])
                              for f in r.findings if f.severity == "warning"))


def _done(state: AutoMLState) -> list[str]:
    """Steps an LLM would otherwise recommend although the run took them."""
    done = ["hyperparameter search on the two best models, checked on separate folds",
            "cross-validation of every candidate model", "leakage checks", "median or mean imputation and scaling"]
    if final := state.get("final"):
        if final.threshold is not None:
            done.append(f"search for the best decision threshold (now {final.threshold:g})")
    if strategy := state.get("strategy"):
        for used, step in [(strategy.features.text, "TF-IDF features from text columns"),
                           (strategy.features.datetime, "calendar features from date columns"),
                           (strategy.cleaning.clip_outliers, "outlier clipping"),
                           (strategy.features.log_transform, "log transforms of skewed columns"),
                           (strategy.modeling.balance_classes, "class weights")]:
            if used:
                done.append(step)
    return done


def _degradations(state: AutoMLState) -> list[str]:
    return list(dict.fromkeys(state.get("degradations", [])))


def _summary(state: AutoMLState) -> str:
    final, metric = state.get("final"), state["metric"]
    if not final:
        return (f"The run could not produce a model for `{state['target_column']}`. "
                "The unresolved problems above explain where it stopped.")
    score = final.holdout.get(metric)
    sizes = f"{final.n_holdout} rows it had never seen (trained on {final.n_train})"
    text = (f"`{final.model_name}` predicts `{state['target_column']}` with {_name(metric)} **{_num(score)}** on {sizes}. "
            f"A trivial baseline scores {_num(final.baseline_holdout)}, and cross-validation estimated {_num(final.cv_score)}.")
    loops = sum(r.verdict == "retry" for r in state.get("reviews", []))
    if loops:
        text += f" Reviewers sent work back {loops} time{'s' if loops > 1 else ''} before this result."
    return text


def _recommendations(state: AutoMLState) -> list[str]:
    final, profile = state.get("final"), state.get("profile")
    advice: list[str] = []
    if any(w.action == "exclude_columns" for w in state.get("work_items", [])):
        advice.append("Confirm that the columns excluded for suspected leakage are really unknown at prediction time. "
                      "If one is legitimate, run again with it in the keep-columns option.")
    doubtful = [f.message.split(": ", 1)[-1] for r in state.get("reviews", []) for f in r.findings if f.code == "possible_leakage"]
    if doubtful:
        advice.append(f"Make sure these are known when you predict, and run again without any that are not: {doubtful[-1]}.")
    if not final:
        return [*advice, "Fix the unresolved problems above, then run again."]
    if _degradations(state):
        advice.append("Treat the score with care until the unresolved problems above are addressed.")
    if final.threshold_curve and state.get("miss_cost") is None:
        advice.append(f"Decide how many false alarms a missed '{final.positive}' is worth and set it as the cost of a miss; "
                      "the decision threshold then follows from it.")
    if profile and profile.n_rows < 1000:
        advice.append(f"Collect more data if you can: {profile.n_rows} rows leave a wide margin of error.")
    if profile and profile.names("datetime") and state["split"].kind == "random":
        advice.append("Rows were split at random. If you predict the future, run again with a time split.")
    advice.append("Monitor input drift after deployment and retrain on recent data.")
    return advice[:5]


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

_METRIC_NAMES = {"r2": "R²", "rmse": "RMSE", "mae": "MAE", "mape": "MAPE", "roc_auc": "ROC AUC",
                 "f1": "weighted F1", "f1_macro": "macro F1"}


def _name(metric: str) -> str:
    return _METRIC_NAMES.get(metric, metric.replace("_", " "))


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:,.4f}"


def _table(header: list[str], rows: list[list[Any]]) -> str:
    def line(cells: list[Any]) -> str:
        return "| " + " | ".join(str(c).replace("|", "\\|").replace("\n", " ") for c in cells) + " |"

    return "\n".join([line(header), "|" + "---|" * len(header), *map(line, rows)])


def _bullets(items: list[str], empty: str) -> str:
    return "\n".join(f"- {i}" for i in items) or f"_{empty}_"


def render(state: AutoMLState, ws: Workspace, summary: str, advice: list[str]) -> str:
    metric, final, profile = state["metric"], state.get("final"), state.get("profile")
    insights = state.get("insights", {})
    sections: list[str] = [
        "# AutoInsight Report",
        "\n".join([
            f"- **Goal:** {state['goal']}",
            f"- **Target:** `{state['target_column']}` ({state['task_type']})",
            f"- **Metric:** {_name(metric)}",
            f"- **Held out for testing:** {_split(state)}",
            f"- **LLM:** {ws.llm.name}",
            f"- **Generated:** {datetime.now():%Y-%m-%d %H:%M}",
        ]),
    ]
    if problems := _degradations(state):
        sections.append("## ⚠️ Unresolved problems\n\nThe run finished, but reviewers could not fix these:\n\n" + _bullets(problems, ""))
    sections.append(f"## Summary\n\n{summary}")
    if final:
        sections.append(_results(state, ws))
    sections.append(_corrections(state))

    if profile:
        rows = [["Rows", f"{profile.n_rows:,}"], ["Columns", profile.n_cols], ["Duplicate rows", f"{profile.duplicate_rows:,}"]]
        rows += [[f"{t.capitalize()} columns", len(names)] for t in ("numeric", "categorical", "boolean", "datetime", "text")
                 if (names := profile.names(t))]
        sections.append("## Data\n\n" + _table(["Property", "Value"], rows))
        sections.append("### Findings\n\n" + _bullets(insights.get("key_findings", []), "None."))
        sections.append("### Quality issues\n\n" + _bullets(insights.get("quality_issues", []), "None found."))
    if "strategy" in state:
        sections.append(_plan(state))
    sections.append("## Recommendations\n\n" + "\n".join(f"{i}. {a}" for i, a in enumerate(advice, 1)))
    if final:
        sections.append(_usage(state, ws))
    return "\n\n".join(sections) + "\n"


def _results(state: AutoMLState, ws: Workspace) -> str:
    final, metric = state["final"], state["metric"]
    parts = ["## Results", f"### Hold-out test: `{final.model_name}`"]
    parts.append(_table(["Metric", "Hold-out"], [[_name(k), _num(v)] for k, v in final.holdout.items()]))
    if final.confusion:
        labels = list(final.confusion)
        parts.append("Confusion matrix (rows are actual, columns are predicted):")
        parts.append(_table(["", *labels], [[f"**{a}**", *final.confusion[a].values()] for a in labels]))

    if final.threshold is not None and final.threshold_curve:
        why = "the cheapest choice at the given cost of a miss" if final.cost is not None else f"chosen for {_name(metric)}"
        parts.append(f"The model predicts `{final.positive}` when its probability is at least **{final.threshold:g}** ({why}). "
                     "Other thresholds would have done this on training rows the model had not seen:")
        shown = [p for p in final.threshold_curve if round(p.threshold * 100) % 10 == 0]
        parts.append(_table(["Threshold", "Caught", "Missed", "False alarms"],
                            [[f"{p.threshold:g}", p.caught, p.missed, p.false_alarms] for p in shown]))
    if final.cost is not None:
        parts.append(f"At {state['miss_cost']:g} false alarms per miss, the model costs **{final.cost:.3f}** per hold-out row. "
                     f"Treating every row the same would cost {final.baseline_cost:.3f}.")

    parts.append(f"### Model leaderboard\n\nMean {_name(metric)} in cross-validation on the training split.")
    regression = state["task_type"] == "regression" and metric != "r2"
    rows = []
    for m in state.get("leaderboard", []):
        name = m.model_name + (f" (tuned, was {_num(m.untuned_score)})" if m.untuned_score is not None else "")
        rows.append([name, f"{_num(m.score)} ± {m.score_std:,.4f}", _num(m.train_score)]
                    + ([_num(m.r2_score)] if regression else []))
    parts.append(_table(["Model", "Validation", "Train"] + (["R²"] if regression else []), rows))

    if final.feature_importance:
        top = list(final.feature_importance.items())[:10]
        parts.append("### Feature importance\n\nShare of the score lost when a column is shuffled (hold-out).")
        parts.append(_table(["Column", "Share"], [[f"`{k}`", f"{v:.1%}"] for k, v in top]))
    if plots := state.get("plots"):
        folder = os.path.relpath(ws.output_dir / "plots", ws.report_path.parent).replace(os.sep, "/")
        parts.append(f"Plots of the most important columns are in `{folder}/`: " + ", ".join(f"`{p}`" for p in plots) + ".")
    return "\n\n".join(parts)


def _corrections(state: AutoMLState) -> str:
    parts = ["## Review log"]
    if items := state.get("work_items"):
        parts.append("Problems the reviewers sent back, and what happened:")
        parts.append(_table(["#", "Raised after", "Problem", "Sent to", "Action", "Outcome"], [
            [w.id, LABELS[w.raised_by], w.message, LABELS[w.stage], w.action.replace("_", " "), w.status] for w in items]))
    else:
        parts.append("Every stage passed its review the first time.")
    attempts = state.get("attempts", [])
    if len(attempts) > 1:
        chosen = state["final"].attempt_id if state.get("final") else None
        parts.append(_table(["Attempt", "Model", f"Validation {_name(state['metric'])}", "Note"], [
            [a.id, a.model_name, _num(a.cv_score), "**selected**" if a.id == chosen else a.note or "not selected"] for a in attempts]))
    if warnings := _warnings(state):
        parts.append("Warnings:\n\n" + _bullets(warnings, ""))
    return "\n\n".join(parts)


def _plan(state: AutoMLState) -> str:
    strategy = state["strategy"]
    cleaning, features, modeling = strategy.cleaning, strategy.features, strategy.modeling

    def cols(names: list[str]) -> str:
        return ", ".join(f"`{n}`" for n in names)

    rows = [
        ["Numeric", cols(features.numeric), f"{cleaning.impute_numeric} imputation, scaling"],
        ["Log-transformed", cols(features.log_transform), "log(1 + x)"],
        ["Outliers clipped", cols(cleaning.clip_outliers), "3 × IQR fences"],
        ["Boolean", cols(features.boolean), "0 / 1"],
        ["Datetime", cols(features.datetime), "year, month, day, weekday, hour, elapsed days"],
        ["Text", cols(features.text), f"TF-IDF, up to {features.tfidf_max_features} terms each"],
        ["Names", cols(features.name_title), "title only (Mr, Mrs, ...)"],
        ["Interactions", cols(features.interactions), "pairwise products"],
        ["Squares", cols(features.polynomials), "x²"],
    ]
    rows += [["Categorical", cols([c for c, e in features.categorical.items() if e == kind]), f"{kind} encoding"]
             for kind in ("onehot", "ordinal", "target")]
    flags = [text for on, text in [
        (modeling.balance_classes, "class weights"), (modeling.regularized, "regularized settings"),
        (modeling.log_target, "log-transformed target")] if on]
    if tuned := modeling.params.get(state["final"].model_name if state.get("final") else ""):
        flags.append("tuned " + ", ".join(f"{k.removeprefix('estimator__')}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                          for k, v in tuned.items()))
    decisions = list(dict.fromkeys(state.get("decisions", [])))
    return "\n\n".join([
        "## Plan that was executed", strategy.rationale,
        _table(["Treatment", "Columns", "How"], [r for r in rows if r[1]]),
        f"Modeling options: {', '.join(flags) or 'defaults'}.",
        "### Cleaning log\n\n" + _bullets(decisions, "No changes were needed."),
        "### Plan changes\n\n" + _bullets(state.get("strategy_history", []), "None."),
    ])


def _usage(state: AutoMLState, ws: Workspace) -> str:
    path = (ws.output_dir / "model.pkl").as_posix()
    return f"""## Use the model

The exported pipeline takes raw rows with the original columns and includes all preprocessing.
Load it in an environment where `autoinsight` is installed.

```python
import pickle
import pandas as pd

with open({path!r}, "rb") as f:
    model = pickle.load(f)
predictions = model.predict(pd.read_csv("new_data.csv"))
```

Or from the command line, with probabilities:

```bash
python -m autoinsight predict --model {path} --data new_data.csv --output predictions.csv
```

Settings, package versions and every decision are recorded in `run.json` next to the model."""
