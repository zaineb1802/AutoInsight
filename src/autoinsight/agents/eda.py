"""EDA agent: computes the data profile and turns it into readable findings."""

from __future__ import annotations

import logging
from typing import Any

from autoinsight.agents.actions import close_items, open_items
from autoinsight.schemas import DataProfile
from autoinsight.state import AutoMLState
from autoinsight.tools.profiling import profile_dataframe
from autoinsight.workspace import Workspace

logger = logging.getLogger("autoinsight.agents.eda")

SYSTEM_PROMPT = """You are a senior data scientist reading a computed data profile.
Association values are 0..1 strengths of each feature's relationship with the target.
Return only JSON: {"key_findings": ["..."], "quality_issues": ["..."]}
At most 4 items each, one sentence each. State only what the numbers support, and skip
anything obvious from a single statistic."""


class EDAAgent:
    def run(self, state: AutoMLState, ws: Workspace) -> dict[str, Any]:
        full = any(i.action == "full_profile" for i in open_items(state, "eda"))
        profile = profile_dataframe(
            ws.raw, state["target_column"], state["task_type"], seed=ws.settings.seed, full=full)

        insights = describe(profile)
        answer = ws.llm.ask_json("eda", SYSTEM_PROMPT, {"goal": state["goal"], "profile": profile.for_llm()}) or {}
        for key, found in insights.items():
            extra = answer.get(key)
            if isinstance(extra, list):
                found.extend(str(x) for x in extra[:4])

        types = {t: len(profile.names(t)) for t in ("numeric", "categorical", "boolean", "datetime", "text")}
        logger.info("Profiled %d rows × %d columns: %s", profile.n_rows, profile.n_cols,
                    ", ".join(f"{n} {t}" for t, n in types.items() if n))
        return {"profile": profile, "insights": insights, "work_items": close_items(state, "eda")}


def describe(p: DataProfile) -> dict[str, list[str]]:
    """Findings that follow directly from the profile; available without an LLM."""
    findings: list[str] = []
    issues: list[str] = []

    ranked = sorted((c for c in p.columns if c.target_association), key=lambda c: -c.target_association)
    if ranked:
        top = ", ".join(f"`{c.name}` ({c.target_association:.2f})" for c in ranked[:4])
        findings.append(f"Strongest single-feature associations with `{p.target.name}`: {top}.")
    if len(p.target.class_counts) > 1 and p.target.n_unique <= 20:
        total = sum(p.target.class_counts.values())
        shares = ", ".join(f"{k}: {v / total:.1%}" for k, v in list(p.target.class_counts.items())[:5])
        findings.append(f"Class distribution of `{p.target.name}`: {shares}.")
    elif p.target.skew is not None:
        findings.append(f"`{p.target.name}` ranges from {p.target.min:g} to {p.target.max:g} with skew {p.target.skew:g}.")
    if skewed := [c.name for c in p.columns if abs(c.skew or 0) > 1 and not c.id_like]:
        findings.append(f"Skewed numeric columns: {_names(skewed)}.")

    if p.duplicate_rows:
        issues.append(f"{p.duplicate_rows} duplicate rows.")
    if missing := sorted((c for c in p.columns if c.missing_pct > 0), key=lambda c: -c.missing_pct):
        issues.append("Missing values: " + ", ".join(f"`{c.name}` {c.missing_pct:g}%" for c in missing[:6]) + ".")
    for label, names in {
        "Numbers stored as text": [c.name for c in p.columns if c.numeric_as_text],
        "Identifier-like columns": [c.name for c in p.columns if c.id_like],
        "Constant columns": [c.name for c in p.columns if c.constant],
        "Columns with more than 1% extreme outliers": [c.name for c in p.columns if c.outlier_pct > 1],
    }.items():
        if names:
            issues.append(f"{label}: {_names(names)}.")
    return {"key_findings": findings, "quality_issues": issues}


def _names(names: list[str], limit: int = 8) -> str:
    more = f" and {len(names) - limit} more" if len(names) > limit else ""
    return ", ".join(f"`{n}`" for n in names[:limit]) + more
